use super::*;
use serde_json::json;

mod research_learning;
mod research_rooms;

fn atom(row: Option<usize>, at: usize, channel: usize, v: Vector) -> Atom {
    Atom {
        row,
        at,
        slot: channel,
        channel,
        vector: v,
    }
}
const X: Vector = [1., 0., 0.];
const Y: Vector = [0., 1., 0.];
const Z: Vector = [0., 0., 1.];

#[test]
fn two_learned_blocks_predict_an_indirect_target_and_use_it_again() -> Result<()> {
    let mut d = DualDynamicAttn::new();
    d.m1.insert((1, 2), [Y, [0.; 3], [0.; 3]]);
    d.m2.insert((2, 3), [[0.; 3], Z, [0.; 3]]);
    let atoms = [
        atom(None, 0, 1, X),
        atom(Some(0), 0, 2, Y),
        atom(Some(1), 0, 3, Z),
    ];
    let mut q = ActiveDVec::default();
    q.push(1, X);
    let mut ss = vec![ActiveDVec::default(); 2];
    ss[0].push(2, Y);
    ss[1].push(3, Z);
    let mut report = propose(&d, &q, &atoms);
    assert_eq!(report.count(), 1);
    let p = &report.proposals[0];
    assert_eq!(p.direction, Z);
    assert_eq!(p.root.channel, 1);
    assert_eq!(p.via.channel, 2);
    assert_eq!(p.target.channel, 3);
    assert!(!d.m1.contains_key(&(1, 3)));
    let base = [0., 0.49];
    let before = d.forward_passage(&base, &q, &ss).3;
    let mut model = Model {
        ports: d.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };
    let (input, targets) = extend(&q, &ss, &report, 1.);
    assert_eq!(
        model.ports.forward_passage(&base, &input, &targets).3,
        before
    );
    for _ in 0..2 {
        model
            .ports
            .step_relations(&base, &input, &targets, &[false, true], 1.);
    }
    assert_eq!(model.ports.m1[&(2, 4)], d.m1[&(1, 2)]);
    assert_eq!(model.ports.m2[&(4, 6)], d.m2[&(2, 3)]);
    let full = model.consume(&base, &q, &ss, &before, &mut report, true)?;
    assert_eq!(full, vec![false, true]);
    let first = report.after[1];
    model.strength = 0.5;
    model.consume(&base, &q, &ss, &before, &mut report, true)?;
    assert!(before[1] < report.after[1] && report.after[1] < first);
    Ok(())
}

#[test]
fn no_join_across_middle_atoms_and_no_reversed_or_self_relay() {
    let mut d = DualDynamicAttn::new();
    d.m1.insert((1, 2), [Y, [0.; 3], [0.; 3]]);
    d.m2.insert((2, 3), [[0.; 3], Z, [0.; 3]]);
    let q = ActiveDVec::default();
    let root = atom(None, 1, 1, X);
    let start = atom(Some(1), 2, 2, Y);
    let end = atom(Some(2), 3, 3, Z);
    assert_eq!(propose(&d, &q, &[root, start, end]).count(), 1);
    for bad in [
        atom(Some(0), 3, 3, Z),
        atom(Some(1), 3, 3, Z),
        atom(Some(2), 3, 3, scale3(Z, -1.)),
    ] {
        assert_eq!(propose(&d, &q, &[root, start, bad]).count(), 0);
    }
    // Two independent roles in the same sentence cannot supply half an edge each.
    d.m2.insert((2, 3), [Z, [0.; 3], [0.; 3]]);
    assert_eq!(
        propose(&d, &q, &[root, start, atom(Some(1), 3, 2, X), end]).count(),
        0
    );
}

#[test]
#[ignore = "freeze paired runs before independent grading"]
fn frozen_inference_audit() -> Result<()> {
    let seed: u64 = std::env::var("HC_SEED")
        .unwrap_or_else(|_| "31".into())
        .parse()?;
    let (mut r, read, train, _) = bridge_probe::trained_reader(seed)?;
    let before = HippocampusPrefix::capture(&r.memory);
    let new_read = lessons("new_read")?;
    let life = lessons("life/check_read")?;
    let mut out = vec![];
    let mut model = Model::fit(&r)?;
    r.assemble = true;
    for (set, texts, qs) in [
        (
            "train",
            &read,
            train
                .iter()
                .map(|row| [row[0].clone(), row[1].clone()])
                .collect::<Table<2>>(),
        ),
        ("review", &read, load("review")?),
        ("transfer", &new_read, load("transfer")?),
        ("swap", &life, load("life/check")?),
    ] {
        let reference = answer_all(&r, texts, &qs)?;
        model.strength = 0.5;
        r.inference = Some(model);
        let half = answer_all(&r, texts, &qs)?;
        r.inference.as_mut().unwrap().strength = 1.;
        let trial = answer_all(&r, texts, &qs)?;
        model = r.inference.take().unwrap();
        for ((([title, q], old), weak), new) in qs.iter().zip(reference).zip(half).zip(trial) {
            let tr = new.route.unwrap();
            let info = tr.inference.as_ref().unwrap();
            let weak_route = weak.route.unwrap();
            let reduced = weak_route.inference.as_ref().unwrap();
            assert_eq!(reduced.before, info.before);
            assert_eq!(reduced.count(), info.count());
            if info.count() == 0 {
                assert_eq!(old.answer, new.answer);
                assert_eq!(info.before, info.after);
            }
            out.push(
                json!({"set":set,"title":title,"q":q,"sentences":texts[title],
                "old":old.answer,"half":weak.answer,"half_scores":reduced.after,
                "answer":new.answer,"control":new.control,"trace":tr}),
            );
        }
    }
    before.verify(&r.memory)?;
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../outputs/inference_audit");
    std::fs::create_dir_all(&folder)?;
    std::fs::write(
        folder.join(format!("{seed}.json")),
        serde_json::to_vec(&out)?,
    )?;
    Ok(())
}

#[test]
fn repeated_support_in_one_room_reinjects_once_without_losing_occurrences() {
    let mut d = DualDynamicAttn::new();
    d.m1.insert((1, 2), [Y, [0.; 3], [0.; 3]]);
    d.m2.insert((2, 3), [[0.; 3], Z, [0.; 3]]);
    let q = ActiveDVec::default();
    let first = atom(Some(1), 3, 3, Z);
    let second = atom(Some(1), 4, 3, Z);
    let other = Atom { slot: 91, ..second };
    let r = propose(
        &d,
        &q,
        &[
            atom(None, 1, 1, X),
            atom(Some(0), 2, 2, Y),
            first,
            second,
            other,
        ],
    );
    assert_eq!(r.count(), 3);
    assert_eq!(r.messages, vec![0, 2]);
    assert!(r.support(1, 1, 3) > 0. && r.support(1, 1, 4) > 0.);
    let (_, ss) = extend(&q, &[ActiveDVec::default(), ActiveDVec::default()], &r, 1.);
    assert_eq!(ss[1].channels[&7].len(), 2);
}

#[test]
fn review_and_inference_with_the_same_channel_keep_separate_operands() {
    let mut original = DualDynamicAttn::new();
    original.m1.insert((1, 2), [Y, [0.; 3], [0.; 3]]);
    original.m2.insert((2, 3), [[0.; 3], Z, [0.; 3]]);
    let mut split = original.with_relation_ports();
    let mut projected = split.clone();
    split.m1.insert((2, 7), [Y, [0.; 3], [0.; 3]]);
    projected.m1.insert((2, 7), [Z, [0.; 3], [0.; 3]]);
    let joint = combine(&split, &projected);
    let mut q = ActiveDVec::default();
    q.push(2, X);
    let mut ss = vec![ActiveDVec::default(); 2];
    ss[1].push(7, Y);
    let mut report = propose(
        &original,
        &q,
        &[
            atom(None, 1, 1, X),
            atom(Some(0), 2, 2, Y),
            atom(Some(1), 3, 3, Z),
        ],
    );
    report.strength = 1.;
    let before = split.forward_passage(&[0.; 2], &q, &ss).3;
    bind_review(&mut q, &mut ss, &mut report);
    assert_eq!(ss[1].channels[&13], [Y]);
    assert_eq!(ss[1].channels[&15], [scale3(Z, 0.5)]);
    assert_eq!(joint.m1[&(2, 13)], split.m1[&(2, 7)]);
    assert_eq!(joint.m1[&(2, 15)], projected.m1[&(2, 7)]);
    let after = joint.forward_passage(&[0.; 2], &q, &ss).3;
    assert!(after[1] > before[1] && before[1] > 0.);
}

#[test]
fn minimal_pre_pairing_exclusion_abcd() {
    // Minimal acceptance (MATRIX_REREAD_HANDOFF.md):
    // Round 1 has 4 passage relations: 甲(1), 乙(2), 丙(3), 丁(4) + root(0).
    // Round 1 verifies 甲 -> Round 2 enters ONLY [乙, 丙, 丁].
    // Round 2 forms independent path 乙 -> 丁 and verifies them -> Round 3 enters ONLY [丙].
    // Original atoms, DualDynamicAttn weights, and archived conclusions remain untouched.
    let mut d = DualDynamicAttn::new();
    d.m1.insert((1, 2), [X, [0.; 3], [0.; 3]]); // root -> 甲
    d.m1.insert((1, 3), [Y, [0.; 3], [0.; 3]]); // root -> 乙
    d.m1.insert((1, 4), [Z, [0.; 3], [0.; 3]]); // root -> 丙
    d.m2.insert((3, 5), [[0.; 3], X, [0.; 3]]); // 乙 -> 丁 (forward relay)
    let weights_before = (d.m1.clone(), d.m2.clone(), d.m2_bwd.clone());

    let atoms = [
        atom(None, 0, 1, X),    // 0: root
        atom(Some(0), 0, 2, X), // 1: 甲
        atom(Some(1), 0, 3, Y), // 2: 乙
        atom(Some(2), 0, 4, Z), // 3: 丙
        atom(Some(3), 0, 5, X), // 4: 丁
    ];
    let atoms_snapshot = atoms;
    let mut q = ActiveDVec::default();
    q.push(1, X);

    let mut archived_conclusions: Vec<Vec<usize>> = Vec::new();
    let mut eligible: BTreeSet<usize> = [1, 2, 3, 4].into_iter().collect();

    let no_excl = BTreeSet::new();
    // Round 1: all 4 relations enter.
    let r1 = explore::propose_round(&d, &q, &atoms, &eligible, &no_excl, &[]);
    assert_eq!(r1.entered_relation_ids, vec![1, 2, 3, 4]);
    assert_eq!(r1.first_checks, 4); // 1 root x 4 relations
    assert!(r1.direct_hits.iter().any(|h| h.relation_id == 1));
    // Verify 甲(1), archive it outside workbench, and exclude BEFORE Round 2 pairing.
    archived_conclusions.push(vec![1]);
    eligible.remove(&1);

    // Round 2: ONLY 乙(2), 丙(3), 丁(4) enter. 甲 has 0 slots & 0 pairings.
    let r2 = explore::propose_round(&d, &q, &atoms, &eligible, &no_excl, &[]);
    assert_eq!(r2.entered_relation_ids, vec![2, 3, 4]);
    assert_eq!(r2.first_checks, 3);
    assert!(r2.first_checks < r1.first_checks);
    assert!(r2.relay_checks < r1.relay_checks);
    assert_eq!(r2.proposals.len(), 1);
    assert_eq!((r2.proposals[0].via_id, r2.proposals[0].target_id), (2, 4));
    // Verify independent path 乙(2) -> 丁(4), archive outside, exclude BEFORE Round 3.
    archived_conclusions.push(vec![2, 4]);
    eligible.remove(&2);
    eligible.remove(&4);

    // Round 3: ONLY 丙(3) enters.
    let r3 = explore::propose_round(&d, &q, &atoms, &eligible, &no_excl, &[]);
    assert_eq!(r3.entered_relation_ids, vec![3]);
    assert_eq!(r3.first_checks, 1);
    assert_eq!(r3.relay_checks, 0);
    assert!(r3.proposals.is_empty());

    // Original atoms, learned weights, and archived conclusions are all intact.
    assert_eq!(
        atoms.map(|a| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits))),
        atoms_snapshot.map(|a| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits)))
    );
    assert_eq!((d.m1, d.m2, d.m2_bwd), weights_before);
    assert_eq!(archived_conclusions, vec![vec![1], vec![2, 4]]);
}

#[test]
fn matrix_driven_reread_isolation_probe() -> Result<()> {
    // Isolation probe (MATRIX_REREAD_HANDOFF.md):
    // Fix the passage, tokens, and disputed flags; swap which matrix candidate leads.
    // The first actually visited REAL QK room & position must strictly follow the leading candidate.
    let text = vec![
        "小雀在圆池边。".to_string(),
        "小燕在方池边。".to_string(),
        "圆池边踩踏板。".to_string(),
        "方池边拍水面。".to_string(),
    ];
    let q = "小雀在哪里？";
    let read = BTreeMap::from([("测试".to_string(), text.clone())]);
    let train = vec![["测试".to_string(), q.to_string(), text[0].clone()]];
    let reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let opening = reader.open(&text);
    let graph = Graph::with_view(&reader, &text, q, opening.as_ref())?;
    let bank = chunks::AbstractRelationBank::default();

    let qk_index = reread::Detail::index_qk_rooms(opening.as_ref());
    let q_end = graph.rows[0].iter().position(|t| t.text == "？").unwrap();
    let at_a = graph.rows[0][q_end + 1..]
        .iter()
        .position(|t| t.text.contains('圆'))
        .expect("sentence 0 should contain 圆");
    let at_b = graph.rows[1][q_end + 1..]
        .iter()
        .position(|t| t.text.contains('方'))
        .expect("sentence 1 should contain 方");
    // Bind each candidate to the REAL physical P# QK room attached to its target token
    // (zero fake non-QK room visits).
    let room_a = graph.rows[0][q_end + 1 + at_a]
        .grounded
        .iter()
        .map(|&(s, _)| s)
        .find(|s| qk_index.get(s).is_some_and(|(m, _)| m.label.starts_with("P#")))
        .expect("sentence 0 target should have a real P# QK room");
    let room_b = graph.rows[1][q_end + 1 + at_b]
        .grounded
        .iter()
        .map(|&(s, _)| s)
        .find(|s| {
            *s != room_a
                && qk_index.get(s).is_some_and(|(m, _)| m.label.starts_with("P#"))
        })
        .expect("sentence 1 target should have a distinct real P# QK room");
    assert_ne!(room_a, room_b);

    let cand_a = reread::DirectedCandidate {
        root_at: 0,
        root_slot: room_a,
        root_ordinal: 0,
        root_word: graph.rows[0][0].text.clone(),
        via_row: 0,
        via_at: 0,
        via_slot: room_a,
        via_ordinal: 0,
        via_word: graph.rows[0][q_end + 1].text.clone(),
        via_vector: X,
        target_row: 0,
        target_at: at_a,
        target_slot: room_a,
        target_ordinal: 0,
        target_word: graph.rows[0][q_end + 1 + at_a].text.clone(),
        target_vector: X,
        direction: X,
        weight: 0.9,
        relation_ids: vec![1, 2],
        via_is_verified_premise: false,
    };
    let cand_b = reread::DirectedCandidate {
        root_at: 0,
        root_slot: room_b,
        root_ordinal: 0,
        root_word: graph.rows[0][0].text.clone(),
        via_row: 1,
        via_at: 0,
        via_slot: room_b,
        via_ordinal: 0,
        via_word: graph.rows[1][q_end + 1].text.clone(),
        via_vector: Y,
        target_row: 1,
        target_at: at_b,
        target_slot: room_b,
        target_ordinal: 0,
        target_word: graph.rows[1][q_end + 1 + at_b].text.clone(),
        target_vector: Y,
        direction: Y,
        weight: 0.8,
        relation_ids: vec![3, 4],
        via_is_verified_premise: false,
    };

    let mut stats_a = reread::Stats::default();
    let out_a = reread::Detail::discover_directed(
        &reader,
        &text,
        q,
        &graph,
        opening.as_ref(),
        &qk_index,
        &bank,
        &[cand_a.clone(), cand_b.clone()],
        &[],
        &mut stats_a,
        None,
    )?;
    assert_eq!(out_a.first_visited_room, Some(room_a));
    assert_eq!(out_a.first_visited_position, Some((0, at_a)));
    assert!(out_a.physical_qk_reads > 0);
    assert_eq!(out_a.physical_visits_total, out_a.physical_qk_reads);

    let mut stats_b = reread::Stats::default();
    let out_b = reread::Detail::discover_directed(
        &reader,
        &text,
        q,
        &graph,
        opening.as_ref(),
        &qk_index,
        &bank,
        &[cand_b, cand_a],
        &[],
        &mut stats_b,
        None,
    )?;
    assert_eq!(out_b.first_visited_room, Some(room_b));
    assert_eq!(out_b.first_visited_position, Some((1, at_b)));
    assert_eq!(out_b.physical_visits_total, out_b.physical_qk_reads);
    assert_eq!(
        out_a.visits[0].physical_visits.first().map(|v| v.slot),
        out_a.first_visited_room
    );
    assert_eq!(
        out_b.visits[0].physical_visits.first().map(|v| v.slot),
        out_b.first_visited_room
    );
    assert_ne!(out_a.first_visited_room, out_b.first_visited_room);
    assert_ne!(out_a.first_visited_position, out_b.first_visited_position);
    Ok(())
}

#[test]
fn minimal_pre_pairing_exclusion_abcd_end_to_end() -> Result<()> {
    // End-to-end self-driven minimal acceptance test (ZERO manual `eligible.remove`),
    // strictly matching the required order:
    //   Round 1: enters [甲(2), 乙(3), 丙(4), 丁(5)] -> system verifies 甲(2) -> excludes 2
    //   Round 2: enters [乙(3), 丙(4), 丁(5)] -> system verifies 乙(3)->丁(5) -> excludes {3, 5}
    //   Round 3: enters ONLY [丙(4)], relay_checks == 0, stops cleanly via ZeroSignal!
    let text = vec![
        "甲在圆池边。".to_string(),
        "乙在方池边。".to_string(),
        "丙看云。".to_string(),
        "乙让丁亮。".to_string(),
    ];
    let prompt = "甲乙？";
    let read = BTreeMap::from([("测".to_string(), text.clone())]);
    let train = vec![["测".to_string(), prompt.to_string(), text[0].clone()]];
    let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let mut g = Graph::new(&reader, &text, prompt)?;
    let q_end = g.rows[0].iter().position(|t| t.text == "？").unwrap();
    // Explicit geometric room bindings (ZERO reliance on literal text equality!):
    // - slot 5 links root 甲 & S1 甲
    // - slot 6 links root 乙 & S2 乙
    // - slot 7 links S2 乙 & S4 丁
    g.rows[0][0].grounded.push((5, X));
    g.rows[0][q_end + 1].grounded.push((5, X));
    g.rows[0][1].grounded.push((6, Y));
    g.rows[1][q_end + 1].grounded.push((6, Y));
    g.rows[1][q_end + 1].grounded.push((7, Y));
    g.rows[3][q_end + 1 + 2].grounded.push((7, Y));

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    // Round 1 strongest 1-hop: root 甲(ch 1, X) -> S1 甲(ch 2, X) with X^T W X = 2.0
    d.m1.insert((1, 2), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
    // Round 2 independent 2-hop: root 乙(ch 6, Y) -> S2 乙(ch 3, Y) with Y^T W Y = 1.0
    d.m1.insert((6, 3), [[0.; 3], Y, [0.; 3]]);
    // S2 乙(ch 3, Y) -> S4 丁(ch 5, Z) with Y^T W Z = 1.0 (dir = W^T Y = Z)
    d.m2.insert((3, 5), [[0.; 3], Z, [0.; 3]]);
    let weights_before = (d.m1.clone(), d.m2.clone(), d.m2_bwd.clone());

    let mut cycle = reader.cycle.take().unwrap();
    cycle.dual = Some(d.clone());
    let model = Model {
        ports: d.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };
    let atoms = [
        atom(None, 0, 1, X),    // 0: root 甲
        atom(None, 1, 6, Y),    // 1: root 乙
        atom(Some(0), 0, 2, X), // 2: 甲 (S1@0)
        atom(Some(1), 0, 3, Y), // 3: 乙 (S2@0)
        atom(Some(2), 0, 4, Z), // 4: 丙 (S3@0)
        atom(Some(3), 2, 5, Z), // 5: 丁 (S4@2)
    ];
    let atoms_snapshot = atoms;
    let mut q = ActiveDVec::default();
    q.push(1, X);
    q.push(6, Y);
    let ss = vec![ActiveDVec::default(); 4];
    let base = vec![0.6, 0.2, 0.1, 0.2];
    let disputed = vec![false; 4];
    let mut stats = reread::Stats::default();

    let (_, report, _) = explore::run_exploration(
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        None,
        &base,
        &q,
        &ss,
        &base,
        &atoms,
        &disputed,
        &model,
        false,
        &mut stats,
    )?;

    assert_eq!(report.rounds.len(), 3, "rounds: {:?}", report.rounds);
    // Round 1 (B55): all 4 enter; 2-hop 乙(3)->丁(5) runs before 1-hop direct hits & exits BEFORE Round 2.
    assert_eq!(report.rounds[0].entered_relation_ids, vec![2, 3, 4, 5]);
    assert_eq!(report.verified_paths[0].relation_ids, vec![3, 5]);
    // Round 2: ONLY [甲(2), 丙(4)] enter; 1-hop 甲(2) verified & exits BEFORE Round 3.
    assert_eq!(report.rounds[1].entered_relation_ids, vec![2, 4]);
    assert!(report.rounds[1].first_checks < report.rounds[0].first_checks);
    assert_eq!(report.verified_paths[1].relation_ids, vec![2]);
    // Round 3: ONLY [丙(4)] enters, relay_checks == 0, stops cleanly via ZeroSignal.
    assert_eq!(report.rounds[2].entered_relation_ids, vec![4]);
    assert_eq!(report.rounds[2].first_checks, 2); // 2 roots x 1 remaining relation (丙)
    assert_eq!(report.rounds[2].relay_checks, 0);
    assert_eq!(report.termination, explore::TerminationReason::ZeroSignal);

    // Original atoms and DualDynamicAttn weights remain strictly untouched.
    assert_eq!(
        atoms.map(|a| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits))),
        atoms_snapshot.map(|a| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits)))
    );
    let d_after = cycle.dual.as_ref().unwrap();
    assert_eq!(
        (d_after.m1.clone(), d_after.m2.clone(), d_after.m2_bwd.clone()),
        weights_before
    );
    Ok(())
}

#[test]
fn falsified_edge_does_not_ban_target_from_alternative_via() {
    // Edge-level exclusion check: falsifying `甲(0) -> 乙(1) -> 丁(3)` must NOT ban `丁(3)`
    // from being reached via an alternative intermediate `甲(0) -> 丙(2) -> 丁(3)`!
    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    d.m1.insert((1, 2), [X, [0.; 3], [0.; 3]]); // root -> 乙
    d.m1.insert((1, 3), [Y, [0.; 3], [0.; 3]]); // root -> 丙
    d.m2.insert((2, 4), [Z, [0.; 3], [0.; 3]]); // 乙 -> 丁 (bad edge)
    d.m2.insert((3, 4), [[0.; 3], Z, [0.; 3]]); // 丙 -> 丁 (good alternative edge)
    let atoms = [
        atom(None, 0, 1, X),    // 0: root
        atom(Some(0), 0, 2, X), // 1: 乙
        atom(Some(1), 0, 3, Y), // 2: 丙
        atom(Some(2), 0, 4, Z), // 3: 丁
    ];
    let q = ActiveDVec::default();
    let eligible: BTreeSet<usize> = [1, 2, 3].into_iter().collect();
    let falsified = BTreeSet::from([(0, 1, 3)]); // ONLY edge (0, 1, 3) is falsified!
    let r2 = explore::propose_round(&d, &q, &atoms, &eligible, &falsified, &[]);
    assert_eq!(r2.proposals.len(), 1);
    assert_eq!((r2.proposals[0].via_id, r2.proposals[0].target_id), (2, 3));
}

#[test]
fn unrelated_split_and_dangling_prior_are_material_only_not_verified() -> Result<()> {
    // P0 negative controls:
    // 1. Literal same-text token without shared room/prior does NOT verify Hop 1;
    // 2. Dangling non-empty prior ONLY on target (not shared with via) does NOT verify Hop 2;
    // 3. With zero new split atoms, missing binding returns `Insufficient` (NOT `Verified`).
    let text = vec!["甲看山。".to_string(), "乙看河。".to_string()];
    let prompt = "甲看什么？";
    let read = BTreeMap::from([("测".to_string(), text.clone())]);
    let train = vec![["测".to_string(), prompt.to_string(), text[0].clone()]];
    let reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let mut graph = Graph::new(&reader, &text, prompt)?;
    let q_end = graph.rows[0].iter().position(|t| t.text == "？").unwrap();
    // Clear any grounded rooms on 甲 so we explicitly test NO literal text-equality shortcut,
    // and inject a dangling prior ONLY on S2's target token (frame 999, not shared with via).
    graph.rows[0][0].grounded.clear();
    graph.rows[0][q_end + 1].grounded.clear();
    graph.rows[1][q_end + 1].prior.push((999, X));
    let bank = chunks::AbstractRelationBank::default();
    let qk_index = BTreeMap::new();

    let cand = reread::DirectedCandidate {
        root_at: 0,
        root_slot: 10_001,
        root_ordinal: 0,
        root_word: "甲".into(),
        via_row: 0,
        via_at: 0,
        via_slot: 10_001,
        via_ordinal: 0,
        via_word: "甲".into(),
        via_vector: X,
        target_row: 1,
        target_at: 0,
        target_slot: 10_002,
        target_ordinal: 0,
        target_word: "乙".into(),
        target_vector: X,
        direction: X,
        weight: 0.8,
        relation_ids: vec![1, 2],
        via_is_verified_premise: false,
    };
    let mut stats = reread::Stats::default();
    let out = reread::Detail::discover_directed(
        &reader,
        &text,
        prompt,
        &graph,
        None,
        &qk_index,
        &bank,
        &[cand],
        &[],
        &mut stats,
        None,
    )?;
    assert!(
        matches!(
            out.visits[0].verdict,
            reread::Verdict::Insufficient {
                hop1_verified: false,
                ..
            }
        ),
        "text equality + dangling prior must NOT verify relation: {:?}",
        out.visits[0]
    );
    Ok(())
}

#[test]
fn eliminated_relations_falsification_duplicate_insufficient_and_zero_signal() -> Result<()> {
    // 1. Zero-signal natural silence under centered ReLU^2 (no threshold lowering).
    let mut d = DualDynamicAttn::new();
    d.m1.insert((1, 2), [X, [0.; 3], [0.; 3]]);
    d.m2.insert((2, 3), [[0.; 3], Y, [0.; 3]]);
    let q = ActiveDVec::default();
    let silent_atoms = [
        atom(None, 0, 1, X),
        atom(Some(0), 0, 2, scale3(X, -1.)), // opposite -> centered ReLU^2 <= 0
        atom(Some(1), 0, 3, Y),
    ];
    let silent_eligible: BTreeSet<usize> = [1, 2].into_iter().collect();
    let no_excl = BTreeSet::new();
    let r_silent = explore::propose_round(&d, &q, &silent_atoms, &silent_eligible, &no_excl, &[]);
    assert!(r_silent.proposals.is_empty());
    assert!(r_silent.direct_hits.is_empty());

    // 2. Hard conflict (reversed direction & PV# antipodal), duplicate (same support),
    //    and insufficient premise (unrelated non-conflicting sentence with no QK bridge).
    let text = vec![
        "甲在红台前。".to_string(),
        "乙在蓝台前。".to_string(),
        "蓝台上的钟响了。".to_string(),
        "红台上的灯亮了。".to_string(),
        "山很高。".to_string(),
    ];
    let prompt = "甲如何？";
    let read = BTreeMap::from([("景".to_string(), vec!["山很高。".to_string(), "河很长。".to_string()])]);
    let train = vec![["景".to_string(), "山怎样？".to_string(), "山很高。".to_string()]];
    let reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let opening = reader.open(&text);
    let graph = Graph::with_view(&reader, &text, prompt, opening.as_ref())?;
    let bank = chunks::AbstractRelationBank::default();

    let conflict_cand = reread::DirectedCandidate {
        root_at: 0,
        root_slot: 10_001,
        root_ordinal: 0,
        root_word: "甲".into(),
        via_row: 0,
        via_at: 0,
        via_slot: 10_001,
        via_ordinal: 0,
        via_word: "甲".into(),
        via_vector: X,
        target_row: 1,
        target_at: 0,
        target_slot: 10_002,
        target_ordinal: 0,
        target_word: "乙".into(),
        target_vector: X,
        direction: scale3(X, -1.), // reversed direction -> hard conflict
        weight: 0.7,
        relation_ids: vec![1, 2],
        via_is_verified_premise: false,
    };
    let pv_conflict_cand = reread::DirectedCandidate {
        direction: X, // direction aligns locally, but 甲 vs 乙 is antipodal in PV#
        ..conflict_cand.clone()
    };
    let duplicate_cand = reread::DirectedCandidate {
        direction: X,
        target_row: 0,
        target_slot: 10_005,
        via_row: 0,
        via_slot: 10_001,
        ..conflict_cand.clone()
    };
    let insufficient_cand = reread::DirectedCandidate {
        direction: Y, // orthogonal to target_vector X, no PV conflict, no QK room bridge, no split
        target_row: 4,
        target_at: 0,
        target_slot: 10_099,
        target_word: "山".into(),
        target_vector: X,
        via_row: 0,
        via_slot: 10_098,
        ..conflict_cand.clone()
    };
    let verified = [reread::VerifiedSignature {
        root_at: 0,
        root_ordinal: 0,
        via_row: 0,
        via_at: 0,
        via_slot: 10_001,
        via_ordinal: 0,
        target_row: 0,
        target_at: 0,
        target_slot: 10_005,
        target_ordinal: 0,
    }];
    let qk_index = reread::Detail::index_qk_rooms(opening.as_ref());
    let mut stats = reread::Stats::default();
    let out = reread::Detail::discover_directed(
        &reader,
        &text,
        prompt,
        &graph,
        opening.as_ref(),
        &qk_index,
        &bank,
        &[
            conflict_cand,
            pv_conflict_cand,
            duplicate_cand,
            insufficient_cand,
        ],
        &verified,
        &mut stats,
        None,
    )?;
    assert!(
        matches!(
            out.visits[0].verdict,
            reread::Verdict::Conflict {
                reason: "direction_reversed",
                ..
            }
        ),
        "visit 0: {:?}",
        out.visits[0]
    );
    assert!(
        matches!(
            out.visits[1].verdict,
            reread::Verdict::Conflict {
                reason: "pv_root_target_antipodal",
                ..
            }
        ),
        "visit 1: {:?}",
        out.visits[1]
    );
    assert!(
        matches!(
            out.visits[2].verdict,
            reread::Verdict::Duplicate { verified_index: 0 }
        ),
        "visit 2: {:?}",
        out.visits[2]
    );
    assert!(
        matches!(out.visits[3].verdict, reread::Verdict::Insufficient { .. }),
        "visit 3: {:?}",
        out.visits[3]
    );
    Ok(())
}

#[test]
fn convergent_higher_relation_non_tautological_descent_and_counter_example() -> Result<()> {
    // P1 + P2 + P3 end-to-end dual-space test:
    // - Path A operates in local channel 1 -> 2 -> 4 (target space 4)
    // - Path B operates in local channel 1 -> 3 -> 5 (target space 5 — DISTINCT local space!)
    // Verifies:
    //   1. Unrelated relay direction Z is REJECTED (`HigherStatus::CandidateOnly`).
    //   2. Consistent dual-space paths pass ALL 6 strict checks:
    //      - cross-end SO(3) prediction,
    //      - true counterfactual ablation (strip A, strip B, strip shared root),
    //      - concrete local graph token recovery,
    //      - real role-swap (`via <-> target`) negative control.
    //   3. HigherRelation gets a dedicated slot (`HIGHER_GROUND_BASE + id`), NOT copying branch A.
    //   4. P3: 1 passage does NOT consolidate; 2 distinct passages DO consolidate, retaining BOTH
    //      target_channel = 4 AND target_channel = 5!
    //   5. Passage 3 (unseen!) containing channel 4 & channel 5 recalls 1 hit and descends back
    //      to BOTH channel 4 AND channel 5 independently, with exact `recall_checks > 0`.
    let text = vec![
        "头数够。".to_string(),
        "脚数差。".to_string(),
        "兔确定。".to_string(),
    ];
    let prompt = "鸡兔？";
    let read = BTreeMap::from([("算".to_string(), text.clone())]);
    let train = vec![["算".to_string(), prompt.to_string(), text[2].clone()]];
    let reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let mut graph = Graph::new(&reader, &text, prompt)?;
    let q_end = graph.rows[0].iter().position(|t| t.text == "？").unwrap();
    // Concrete local bindings on the graph for both branches:
    // Branch A: S1@0 (头) & S3@0 (兔) share slot 8 (vector X)
    // Branch B: S2@0 (脚) & S3@0 (兔) share slot 9 (vector Y)
    graph.rows[0][q_end + 1].grounded.push((8, X));
    graph.rows[2][q_end + 1].grounded.push((8, X));
    graph.rows[1][q_end + 1].grounded.push((9, Y));
    graph.rows[2][q_end + 1].grounded.push((9, Y));
    let qk_index = BTreeMap::new();

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    d.m1.insert((1, 2), [X, [0.; 3], [0.; 3]]); // root(1,X) -> via_a(2,X)
    d.m1.insert((1, 3), [Y, [0.; 3], [0.; 3]]); // root(1,X) -> via_b(3,Y)
    d.m2.insert((2, 4), [X, [0.; 3], [0.; 3]]); // via_a(2,X) -> target_a(4,X) [forward only -> swap rejected]
    d.m2.insert((3, 5), [[0.; 3], Y, [0.; 3]]); // via_b(3,Y) -> target_b(5,Y) [forward only -> swap rejected]

    let mut q_vec = ActiveDVec::default();
    q_vec.push(1, X);
    let mut s_vecs = vec![ActiveDVec::default(); 3];
    s_vecs[0].push(2, X);
    s_vecs[1].push(3, Y);
    s_vecs[2].push(4, X);
    s_vecs[2].push(5, Y);
    let base_scores = [0.3, 0.3, 0.2]; // alpha1 > 0 on S1 & S2 once M1 lifts above tau1=0.25

    let mk_path = |round, via_row, via_slot, via_ch: usize, target_slot, target_ch, t_vec, dir, ids: Vec<usize>| {
        explore::VerifiedPath {
            round,
            root_id: 0,
            via_id: ids[0],
            target_id: ids[1],
            root: atom(None, 0, 1, X),
            via: Atom {
                row: Some(via_row),
                at: 0,
                slot: via_slot,
                channel: via_ch,
                vector: if via_ch == 2 { X } else { Y },
            },
            target: Atom {
                row: Some(2),
                at: 0,
                slot: target_slot,
                channel: target_ch,
                vector: t_vec,
            },
            root_word: "鸡".into(),
            via_word: if via_row == 0 { "头".into() } else { "脚".into() },
            target_word: "兔".into(),
            direction: dir,
            gate: 0.9,
            weight: 0.5,
            relation_ids: ids,
            root_via_evidence: reread::EvidenceSource::SharedPriorBinding,
            via_target_evidence: reread::EvidenceSource::SharedPriorBinding,
            dir_align: 0.9,
            atoms_added_on_binding: 0,
            is_direct_hop: false,
            workbench_node_id: None,
            via_port_child_id: None,
        }
    };

    // 1. Negative control: target vectors align via R(Y->X), but independent relay direction is Z (orthogonal!).
    let p_old = mk_path(1, 0, 10_001, 2, 10_004, 4, X, X, vec![1, 2]);
    let p_unrelated = mk_path(2, 1, 10_002, 3, 10_005, 5, Y, Z, vec![3, 4]);
    let (hr_bad, checks_bad, _) = explore::verify_convergent_higher(
        0, 2, 0, &p_old, 1, &p_unrelated, &d, &base_scores, &q_vec, &s_vecs, &graph, &qk_index,
    )
    .unwrap();
    assert_eq!(hr_bad.status, explore::HigherStatus::CandidateOnly);
    assert!(hr_bad.verification.cross_direction_align.abs() < 1e-6);
    assert!(checks_bad > 0);

    // 1b. Non-tautological role-swap negative control: if M2_bwd symmetrically equals M2_fwd
    //     (so swapping via <-> target gives the SAME score), role_swap_rejected MUST be false!
    let p_consistent = mk_path(2, 1, 10_002, 3, 10_005, 5, Y, Y, vec![3, 4]);
    let mut d_sym = d.clone();
    d_sym.m2_bwd.insert((4, 2), [X, [0.; 3], [0.; 3]]);
    d_sym.m2_bwd.insert((5, 3), [[0.; 3], Y, [0.; 3]]);
    let (hr_sym, _, _) = explore::verify_convergent_higher(
        0, 2, 0, &p_old, 1, &p_consistent, &d_sym, &base_scores, &q_vec, &s_vecs, &graph, &qk_index,
    )
    .unwrap();
    assert_eq!(hr_sym.status, explore::HigherStatus::CandidateOnly);
    assert!(!hr_sym.verification.role_swap_rejected);

    // 2. Positive case (Passage 1 — 鸡兔): dual-space convergence passes ALL isolated/marginal/SO(3)/swap checks!
    let (hr_p1, checks_p1, _) = explore::verify_convergent_higher(
        1, 2, 0, &p_old, 1, &p_consistent, &d, &base_scores, &q_vec, &s_vecs, &graph, &qk_index,
    )
    .unwrap();
    assert_eq!(hr_p1.status, explore::HigherStatus::Verified, "{:?}", hr_p1.verification);
    assert!(checks_p1 > 0);
    assert!(hr_p1.verification.cross_direction_align >= 0.99);
    assert!(hr_p1.verification.marginal_a > 1e-9);
    assert!(hr_p1.verification.marginal_b > 1e-9);
    assert!(hr_p1.verification.without_a_survives);
    assert!(hr_p1.verification.without_b_survives);
    assert!(hr_p1.verification.shared_root_causal);
    assert!(hr_p1.verification.concrete_recovery_both);
    assert!(hr_p1.verification.role_swap_rejected);
    assert_eq!(hr_p1.dedicated_slot, explore::HIGHER_GROUND_BASE + 1);
    assert_eq!(hr_p1.branches[0].target_channel, 4);
    assert_eq!(hr_p1.branches[1].target_channel, 5);
    // Verify canonical higher-level axis descends independently back into BOTH local spaces!
    let desc_a = crate::math3d::mat3x3_mul_vec3(
        &crate::math3d::mat3x3_transpose(&hr_p1.branches[0].rotation_to_common),
        hr_p1.common_axis,
    );
    let desc_b = crate::math3d::mat3x3_mul_vec3(
        &crate::math3d::mat3x3_transpose(&hr_p1.branches[1].rotation_to_common),
        hr_p1.common_axis,
    );
    assert!(dot3(desc_a, X) >= 0.99);
    assert!(dot3(desc_b, Y) >= 0.99);

    // 3. Passage 2 (GENUINELY DIFFERENT text, words, independent Graph, and reversed discovery order!):
    //    Single passage must NOT consolidate; 2 genuinely distinct passages DO consolidate!
    let text_p2 = vec![
        "车身齐。".to_string(),
        "轮子多。".to_string(),
        "卡车定。".to_string(),
    ];
    let prompt_p2 = "车轮？";
    let read_p2 = BTreeMap::from([("车".to_string(), text_p2.clone())]);
    let train_p2 = vec![["车".to_string(), prompt_p2.to_string(), text_p2[2].clone()]];
    let reader_p2 = Reader::learn(&read_p2, &train_p2, 57, false, None, 1, false, true, false, None)?;
    let mut graph_p2 = Graph::new(&reader_p2, &text_p2, prompt_p2)?;
    let q_end_p2 = graph_p2.rows[0].iter().position(|t| t.text == "？").unwrap();
    graph_p2.rows[0][q_end_p2 + 1].grounded.push((18, X));
    graph_p2.rows[2][q_end_p2 + 1].grounded.push((18, X));
    graph_p2.rows[1][q_end_p2 + 1].grounded.push((19, Y));
    graph_p2.rows[2][q_end_p2 + 1].grounded.push((19, Y));
    let mut p2_a = p_old.clone();
    p2_a.root_word = "车".into();
    p2_a.via_word = "车身".into();
    p2_a.target_word = "卡车".into();
    let mut p2_b = p_consistent.clone();
    p2_b.root_word = "车".into();
    p2_b.via_word = "轮子".into();
    p2_b.target_word = "卡车".into();
    // Discover in REVERSED branch order on Passage 2!
    let (hr_p2, _, _) = explore::verify_convergent_higher(
        2, 2, 0, &p2_b, 1, &p2_a, &d, &base_scores, &q_vec, &s_vecs, &graph_p2, &qk_index,
    )
    .unwrap();
    assert_eq!(hr_p2.status, explore::HigherStatus::Verified);

    let w1 = consolidate::LearningWitness::from_higher("鸡兔", &hr_p1).unwrap();
    assert!(consolidate::ConsolidatedBank::consolidate(&[w1]).is_empty());
    let w1 = consolidate::LearningWitness::from_higher("鸡兔", &hr_p1).unwrap();
    let w2 = consolidate::LearningWitness::from_higher("车轮", &hr_p2).unwrap();
    let bank = consolidate::ConsolidatedBank::consolidate(&[w1, w2]);
    assert_eq!(bank.len(), 1);
    assert_eq!(bank.entries[0].independent_passages, vec!["鸡兔", "车轮"]);
    assert_eq!(bank.entries[0].branches[0].target_channel, 4);
    assert_eq!(bank.entries[0].branches[1].target_channel, 5);

    // 4. Passage 3 (GENUINELY UNSEEN 3rd passage & independent Graph with different words!):
    //    ConsolidatedBank verifies entity binding on Passage 3's Graph and descends into BOTH local spaces!
    let text_p3 = vec![
        "船身稳。".to_string(),
        "船桨多。".to_string(),
        "大船定。".to_string(),
    ];
    let prompt_p3 = "船桨？";
    let read_p3 = BTreeMap::from([("船".to_string(), text_p3.clone())]);
    let train_p3 = vec![["船".to_string(), prompt_p3.to_string(), text_p3[2].clone()]];
    let reader_p3 = Reader::learn(&read_p3, &train_p3, 101, false, None, 1, false, true, false, None)?;
    let graph_p3 = Graph::new(&reader_p3, &text_p3, prompt_p3)?;
    let unseen_atoms = [
        atom(None, 0, 1, X),    // 0: root (ch 1)
        atom(Some(0), 0, 2, X), // 1: via A (ch 2)
        atom(Some(1), 0, 3, Y), // 2: via B (ch 3)
        atom(Some(2), 0, 4, X), // 3: target at=0 in local space A (ch 4)
        atom(Some(2), 0, 5, Y), // 4: target at=0 in local space B (ch 5)
    ];
    let unseen_eligible: BTreeSet<usize> = [1, 2, 3, 4].into_iter().collect();
    let (hits, recall_checks) =
        bank.recall_on_passage(&d, &graph_p3, &unseen_atoms, &unseen_eligible);
    assert_eq!(hits.len(), 1);
    assert!(recall_checks > 0);
    assert!(hits[0].cross_align >= 0.99 && hits[0].role_swap_rejected);
    assert_eq!(hits[0].branch_targets[0].channel, 4);
    assert_eq!(hits[0].branch_targets[1].channel, 5);
    assert_eq!(hits[0].covered_relation_ids, vec![1, 2, 3, 4]);
    Ok(())
}

#[test]
fn third_path_c_hijack_cannot_falsely_verify_inactive_branches_a_and_b() -> Result<()> {
    // P0 Acceptance Test 1 (exact Path-C Hijack counterexample):
    // Branches A and B BOTH have zero Hop-1 activation (alpha1 == 0), while an unrelated
    // third path C drives `z2_full[target_row] > 0`!
    // The counterfactual ablation MUST detect `marginal_a == 0`, `marginal_b == 0`,
    // `without_a_survives == false`, `without_b_survives == false`, `shared_root_causal == false`,
    // and strictly refuse to mark (A, B) as Verified!
    let text = vec![
        "甲无力。".to_string(),
        "乙无力。".to_string(),
        "丙驱动。".to_string(),
        "目标亮。".to_string(),
    ];
    let prompt = "根？";
    let read = BTreeMap::from([("劫".to_string(), text.clone())]);
    let train = vec![["劫".to_string(), prompt.to_string(), text[3].clone()]];
    let reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let mut graph = Graph::new(&reader, &text, prompt)?;
    let q_end = graph.rows[0].iter().position(|t| t.text == "？").unwrap();
    // Give A and B valid local room bindings so geometry alone passes — ONLY causal ablation catches the hijack!
    graph.rows[0][q_end + 1].grounded.push((8, X));
    graph.rows[3][q_end + 1].grounded.push((8, X));
    graph.rows[1][q_end + 1].grounded.push((9, Y));
    graph.rows[3][q_end + 1].grounded.push((9, Y));
    let qk_index = BTreeMap::new();

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    // Path C (S3, ch 6) is strongly driven by root(ch 1) and relays to target(ch 4):
    d.m1.insert((1, 6), [scale3(X, 2.5), [0.; 3], [0.; 3]]);
    d.m2.insert((6, 4), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
    // Branches A (ch 2 -> ch 4) and B (ch 3 -> ch 5) have valid M2 blocks,
    // BUT base_scores[0] = base_scores[1] = 0.0 and tiny M1 so alpha1[0] == alpha1[1] == 0!
    d.m1.insert((1, 2), [scale3(X, 0.05), [0.; 3], [0.; 3]]);
    d.m1.insert((1, 3), [scale3(Y, 0.05), [0.; 3], [0.; 3]]);
    d.m2.insert((2, 4), [X, [0.; 3], [0.; 3]]);
    d.m2.insert((3, 5), [[0.; 3], Y, [0.; 3]]);

    let mut q_vec = ActiveDVec::default();
    q_vec.push(1, X);
    let mut s_vecs = vec![ActiveDVec::default(); 4];
    s_vecs[0].push(2, X); // Branch A via (S1)
    s_vecs[1].push(3, Y); // Branch B via (S2)
    s_vecs[2].push(6, X); // Third path C via (S3)
    s_vecs[3].push(4, X); // Target space A (S4)
    s_vecs[3].push(5, Y); // Target space B (S4)
    // S1 & S2 stay below tau1=0.25 (alpha1 == 0), while S3 activates strongly!
    let base_hijack = [0.0, 0.0, 0.3, 0.1];
    let (_, alpha_chk, z2_chk, _) = d.forward_passage(&base_hijack, &q_vec, &s_vecs);
    assert_eq!(alpha_chk[0], 0.0);
    assert_eq!(alpha_chk[1], 0.0);
    assert!(alpha_chk[2] > 0.0);
    assert!(z2_chk[3] > 0.0);

    let mk_p = |via_row, via_slot, via_ch: usize, tgt_slot, tgt_ch, vec3, ids: Vec<usize>| {
        explore::VerifiedPath {
            round: 1,
            root_id: 0,
            via_id: ids[0],
            target_id: ids[1],
            root: atom(None, 0, 1, X),
            via: Atom {
                row: Some(via_row),
                at: 0,
                slot: via_slot,
                channel: via_ch,
                vector: vec3,
            },
            target: Atom {
                row: Some(3),
                at: 0,
                slot: tgt_slot,
                channel: tgt_ch,
                vector: vec3,
            },
            root_word: "根".into(),
            via_word: if via_row == 0 { "甲".into() } else { "乙".into() },
            target_word: "目标".into(),
            direction: vec3,
            gate: 0.9,
            weight: 0.5,
            relation_ids: ids,
            root_via_evidence: reread::EvidenceSource::SharedPriorBinding,
            via_target_evidence: reread::EvidenceSource::SharedPriorBinding,
            dir_align: 1.0,
            atoms_added_on_binding: 0,
            is_direct_hop: false,
            workbench_node_id: None,
            via_port_child_id: None,
        }
    };
    let p_a = mk_p(0, 10_001, 2, 10_004, 4, X, vec![1, 2]);
    let p_b = mk_p(1, 10_002, 3, 10_005, 5, Y, vec![3, 4]);

    // Case 1: Both A & B inactive, only Path C active -> MUST be CandidateOnly!
    let (hr_hijack, _, _) = explore::verify_convergent_higher(
        0, 2, 0, &p_a, 1, &p_b, &d, &base_hijack, &q_vec, &s_vecs, &graph, &qk_index,
    )
    .unwrap();
    assert_eq!(hr_hijack.status, explore::HigherStatus::CandidateOnly);
    assert!(hr_hijack.verification.background_z2 > 0.0);
    assert!(hr_hijack.verification.marginal_a.abs() < 1e-12);
    assert!(hr_hijack.verification.marginal_b.abs() < 1e-12);
    assert!(!hr_hijack.verification.without_a_survives);
    assert!(!hr_hijack.verification.without_b_survives);
    assert!(!hr_hijack.verification.shared_root_causal);

    // Case 2: Only A active, B dead, Path C active -> STILL CandidateOnly!
    let base_half = [0.3, 0.0, 0.3, 0.1];
    let (hr_half, _, _) = explore::verify_convergent_higher(
        1, 2, 0, &p_a, 1, &p_b, &d, &base_half, &q_vec, &s_vecs, &graph, &qk_index,
    )
    .unwrap();
    assert_eq!(hr_half.status, explore::HigherStatus::CandidateOnly);
    assert!(hr_half.verification.marginal_a > 0.0);
    assert!(hr_half.verification.marginal_b.abs() < 1e-12);
    assert!(!hr_half.verification.without_a_survives);
    assert!(!hr_half.verification.shared_root_causal);

    // Case 3: Both A AND B genuinely active EVEN WITH Path C background present -> Verified!
    let base_both = [0.3, 0.3, 0.3, 0.1];
    let (hr_both, _, _) = explore::verify_convergent_higher(
        2, 2, 0, &p_a, 1, &p_b, &d, &base_both, &q_vec, &s_vecs, &graph, &qk_index,
    )
    .unwrap();
    assert_eq!(hr_both.status, explore::HigherStatus::Verified, "{:?}", hr_both.verification);
    assert!(hr_both.verification.background_z2 > 0.0);
    assert!(hr_both.verification.marginal_a > 1e-9);
    assert!(hr_both.verification.marginal_b > 1e-9);
    assert!(hr_both.verification.without_a_survives);
    assert!(hr_both.verification.without_b_survives);
    assert!(hr_both.verification.shared_root_causal);
    Ok(())
}

#[test]
fn consolidated_recall_rejects_different_target_positions_without_entity_equivalence() -> Result<()> {
    // P0 Acceptance Test 2:
    // Same sentence row (`小明小红到校。`), Branch A targets token 0 (ch 4) and Branch B targets
    // token 1 (ch 5) with NO entity equivalence proof -> MUST NOT recall or evict!
    // Once a geometric entity-binding room links token 0 and token 1 on `graph`, recall succeeds.
    let text = vec![
        "甲出发。".to_string(),
        "乙出发。".to_string(),
        "小明小红到校。".to_string(),
    ];
    let prompt = "谁到校？";
    let read = BTreeMap::from([("校".to_string(), text.clone())]);
    let train = vec![["校".to_string(), prompt.to_string(), text[2].clone()]];
    let reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let mut graph = Graph::new(&reader, &text, prompt)?;
    let q_end = graph.rows[0].iter().position(|t| t.text == "？").unwrap();
    assert!(graph.rows[2].len() > q_end + 2);

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    d.m1.insert((1, 2), [X, [0.; 3], [0.; 3]]);
    d.m1.insert((1, 3), [Y, [0.; 3], [0.; 3]]);
    d.m2.insert((2, 4), [X, [0.; 3], [0.; 3]]);
    d.m2.insert((3, 5), [[0.; 3], Y, [0.; 3]]);

    let id_mat = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let rot_y_to_x = crate::math3d::align_so3_single(Y, X);
    let mk_leaf_step = |ch: usize, v: Vector, cond: &str| consolidate::ConsolidatedProofStep {
        channel: ch,
        axis: v,
        rotation_to_parent: id_mat,
        child: consolidate::ConsolidatedProofNode {
            tier: 0,
            source: explore::RelationSource::Original,
            channel: ch,
            direction: v,
            forward: None,
            active_port_index: None,
            origin_root_channel: None,
            condition: cond.to_owned(),
            children: Vec::new(),
        },
    };
    let mk_branch_step = |via_ch: usize, tgt_ch: usize, v: Vector, rot: Matrix| {
        consolidate::ConsolidatedProofStep {
            channel: tgt_ch,
            axis: v,
            rotation_to_parent: rot,
            child: consolidate::ConsolidatedProofNode {
                tier: 1,
                source: explore::RelationSource::DerivedRelation,
                channel: tgt_ch,
                direction: v,
                forward: Some(true),
                active_port_index: None,
                origin_root_channel: Some(1),
                condition: format!("ch{via_ch}->ch{tgt_ch}"),
                children: vec![
                    mk_leaf_step(via_ch, v, "via_leaf"),
                    mk_leaf_step(tgt_ch, v, "target_leaf"),
                ],
            },
        }
    };
    let proof_tree = consolidate::ConsolidatedProofNode {
        tier: 2,
        source: explore::RelationSource::ConvergentHigher,
        channel: 4,
        direction: X,
        forward: None,
        active_port_index: None,
        origin_root_channel: None,
        condition: "convergent_higher#0".to_owned(),
        children: vec![
            mk_branch_step(2, 4, X, id_mat),
            mk_branch_step(3, 5, Y, rot_y_to_x),
        ],
    };
    let mk_witness = |title: &str| consolidate::LearningWitness {
        passage_title: title.to_owned(),
        signature: ((1, 2, 4), (1, 3, 5)),
        common_axis: X,
        branches: [
            consolidate::ConsolidatedBranch {
                root_channel: 1,
                via_channel: 2,
                target_channel: 4,
                target_axis: X,
                relay_axis: X,
                rotation_to_common: id_mat,
            },
            consolidate::ConsolidatedBranch {
                root_channel: 1,
                via_channel: 3,
                target_channel: 5,
                target_axis: Y,
                relay_axis: Y,
                rotation_to_common: rot_y_to_x,
            },
        ],
        role_swap_rejected: true,
        proof_tree: Some(proof_tree.clone()),
    };
    let bank = consolidate::ConsolidatedBank::consolidate(&[mk_witness("篇一"), mk_witness("篇二")]);
    assert_eq!(bank.len(), 1);

    // Branch A targets S3@0 ("小"/"小明"), Branch B targets S3@1 (different token!) with NO binding.
    let diff_pos_atoms = [
        atom(None, 0, 1, X),    // 0: root
        atom(Some(0), 0, 2, X), // 1: via A
        atom(Some(1), 0, 3, Y), // 2: via B
        atom(Some(2), 0, 4, X), // 3: target A at=0 (ch 4)
        atom(Some(2), 1, 5, Y), // 4: target B at=1 (ch 5) -> DIFFERENT position!
    ];
    let eligible: BTreeSet<usize> = [1, 2, 3, 4].into_iter().collect();
    let (hits_no_equiv, _) = bank.recall_on_passage(&d, &graph, &diff_pos_atoms, &eligible);
    assert!(
        hits_no_equiv.is_empty(),
        "different target positions without entity equivalence must NOT recall: {hits_no_equiv:?}"
    );

    // Now add an explicit geometric entity-equivalence room linking S3@0 and S3@1 on `graph`:
    graph.rows[2][q_end + 1].grounded.push((99, X));
    graph.rows[2][q_end + 2].grounded.push((99, X));
    let (hits_with_equiv, _) = bank.recall_on_passage(&d, &graph, &diff_pos_atoms, &eligible);
    assert_eq!(hits_with_equiv.len(), 1);
    assert_eq!(hits_with_equiv[0].branch_targets[0].at, 0);
    assert_eq!(hits_with_equiv[0].branch_targets[1].at, 1);
    Ok(())
}

#[test]
fn falsified_strong_root_does_not_suppress_weaker_valid_root() {
    // P0 Acceptance Test 3:
    // Root A (weight 1.0) -> 乙 -> 丁 is falsified (in `excluded_edges`), while
    // Root B (weight 0.8) -> 乙 -> 丁 is still valid. `propose_round` MUST nominate Root B!
    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    d.m1.insert((1, 3), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // Root A (ch 1) -> via 乙 (ch 3) = 1.0
    d.m1.insert((2, 3), [scale3(X, 0.8), [0.; 3], [0.; 3]]); // Root B (ch 2) -> via 乙 (ch 3) = 0.8
    d.m2.insert((3, 4), [X, [0.; 3], [0.; 3]]); // via 乙 (ch 3) -> target 丁 (ch 4)

    let atoms = [
        atom(None, 0, 1, X),    // 0: strong Root A
        atom(None, 1, 2, X),    // 1: weaker Root B
        atom(Some(0), 0, 3, X), // 2: via 乙
        atom(Some(1), 0, 4, X), // 3: target 丁
    ];
    let eligible: BTreeSet<usize> = [2, 3].into_iter().collect();
    let mut excluded_edges = BTreeSet::new();
    excluded_edges.insert((0usize, 2usize, 3usize)); // falsify ONLY Root A -> 乙 -> 丁!

    let mut q = ActiveDVec::default();
    q.push(1, X);
    q.push(2, X);
    let rp = explore::propose_round(&d, &q, &atoms, &eligible, &excluded_edges, &[]);
    assert_eq!(rp.proposals.len(), 1, "weaker valid Root B must still be nominated");
    assert_eq!(rp.proposals[0].root_id, 1);
    assert_eq!(rp.proposals[0].via_id, 2);
    assert_eq!(rp.proposals[0].target_id, 3);
}

#[test]
fn unrelated_conflict_on_same_row_does_not_veto_verified_path() {
    // P0 Acceptance Test 4:
    // Row 2 has ONE strictly verified path (0->1->2) AND ONE unrelated falsified conflict edge
    // (0->9->2) on the same row. Row 1 has ONLY a conflict and NO verified path.
    // Row 2 MUST still be accepted, while Row 1 MUST remain vetoed!
    let before = [0.70, 0.460, 0.460];
    let half = [0.70, 0.510, 0.510];
    let after = [0.70, 0.550, 0.550];
    let verified = vec![explore::VerifiedPath {
        round: 1,
        root_id: 0,
        via_id: 1,
        target_id: 2,
        root: atom(None, 0, 1, X),
        via: atom(Some(0), 0, 2, Y),
        target: atom(Some(2), 0, 3, Z),
        root_word: "问".into(),
        via_word: "丙".into(),
        target_word: "丁".into(),
        direction: Z,
        gate: 0.8,
        weight: 0.5,
        relation_ids: vec![1, 2],
        root_via_evidence: reread::EvidenceSource::DirectedQkRoom,
        via_target_evidence: reread::EvidenceSource::DirectedQkRoom,
        dir_align: 0.95,
        atoms_added_on_binding: 0,
        is_direct_hop: false,
        workbench_node_id: None,
        via_port_child_id: None,
    }];
    let conflict_rows: BTreeSet<usize> = [1, 2].into_iter().collect();
    let falsified_edges: BTreeSet<(usize, usize, usize)> = [(0, 8, 1), (0, 9, 2)]
        .into_iter()
        .collect();
    let evidence = reread::Evidence::default();
    let (accepted, accepted_flips, vetoed_flips) = explore::selective_accept(
        &before,
        &half,
        &after,
        &verified,
        &conflict_rows,
        &falsified_edges,
        &evidence,
    );
    assert_eq!(accepted, vec![true, false, true]);
    assert_eq!(accepted_flips, 1);
    assert_eq!(vetoed_flips, 1);
}

#[test]
fn split_evidence_verification_is_order_independent_across_candidates() -> Result<()> {
    // P1 Acceptance Test 5:
    // Two candidates share the EXACT same nominated rows and compound-word split cut set,
    // but target different token spans. Swapping `[cand_1, cand_2]` vs `[cand_2, cand_1]`
    // must produce IDENTICAL verdicts and `added_atoms` for BOTH candidates!
    let text = vec!["白纸盒子亮。".to_string()];
    let q = "白纸？";
    let read = BTreeMap::from([("盒".to_string(), text.clone())]);
    let train = vec![["盒".to_string(), q.to_string(), text[0].clone()]];
    let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    for w in ["白纸", "盒子", "白纸盒子"] {
        reader.memory.lexicon.confirm_block(w);
    }
    let opening = reader.open(&text);
    let graph = Graph::with_view(&reader, &text, q, opening.as_ref())?;
    let bank = chunks::AbstractRelationBank::default();
    let qk_index = reread::Detail::index_qk_rooms(opening.as_ref());

    let cand_1 = reread::DirectedCandidate {
        root_at: 0,
        root_slot: 10_001,
        root_ordinal: 0,
        root_word: "白纸".into(),
        via_row: 0,
        via_at: 0,
        via_slot: 10_002,
        via_ordinal: 0,
        via_word: "白纸盒子".into(),
        via_vector: X,
        target_row: 0,
        target_at: 0,
        target_slot: 10_003,
        target_ordinal: 0,
        target_word: "白纸盒子".into(),
        target_vector: X,
        direction: X,
        weight: 0.9,
        relation_ids: vec![1, 2],
        via_is_verified_premise: false,
    };
    let cand_2 = reread::DirectedCandidate {
        root_at: 0,
        root_slot: 10_001,
        root_ordinal: 0,
        root_word: "白纸".into(),
        via_row: 0,
        via_at: 0,
        via_slot: 10_002,
        via_ordinal: 0,
        via_word: "白纸盒子".into(),
        via_vector: X,
        target_row: 0,
        target_at: 1,
        target_slot: 10_004,
        target_ordinal: 0,
        target_word: "亮".into(),
        target_vector: Y,
        direction: Y,
        weight: 0.8,
        relation_ids: vec![3, 4],
        via_is_verified_premise: false,
    };

    let mut stats_ab = reread::Stats::default();
    let out_ab = reread::Detail::discover_directed(
        &reader,
        &text,
        q,
        &graph,
        opening.as_ref(),
        &qk_index,
        &bank,
        &[cand_1.clone(), cand_2.clone()],
        &[],
        &mut stats_ab,
        None,
    )?;
    let mut stats_ba = reread::Stats::default();
    let out_ba = reread::Detail::discover_directed(
        &reader,
        &text,
        q,
        &graph,
        opening.as_ref(),
        &qk_index,
        &bank,
        &[cand_2, cand_1],
        &[],
        &mut stats_ba,
        None,
    )?;

    // Candidate 1 is index 0 in `out_ab` and index 1 in `out_ba`; vice versa for Candidate 2.
    assert_eq!(out_ab.visits[0].verdict, out_ba.visits[1].verdict);
    assert_eq!(out_ab.visits[0].added_atoms, out_ba.visits[1].added_atoms);
    assert_eq!(out_ab.visits[1].verdict, out_ba.visits[0].verdict);
    assert_eq!(out_ab.visits[1].added_atoms, out_ba.visits[0].added_atoms);
    assert!(!out_ab.visits[0].split_cuts.is_empty());
    assert_eq!(out_ab.visits[0].split_cuts, out_ba.visits[1].split_cuts);
    Ok(())
}

#[test]
fn selective_acceptance_vetoes_unverified_flip_and_accepts_verified_monotone_flip() {
    // S0 already true and untouched; S1 pushed across 0.5 WITHOUT verified support (must veto!);
    // S2 pushed across 0.5 WITH verified monotone support (must accept!).
    let before = [0.70, 0.483, 0.460];
    let half = [0.70, 0.503, 0.510];
    let after = [0.70, 0.530, 0.550];
    let verified = vec![explore::VerifiedPath {
        round: 1,
        root_id: 0,
        via_id: 1,
        target_id: 2,
        root: atom(None, 0, 1, X),
        via: atom(Some(0), 0, 2, Y),
        target: atom(Some(2), 0, 3, Z),
        root_word: "问".into(),
        via_word: "因".into(),
        target_word: "果".into(),
        direction: Z,
        gate: 0.8,
        weight: 0.5,
        relation_ids: vec![1, 2],
        root_via_evidence: reread::EvidenceSource::DirectedQkRoom,
        via_target_evidence: reread::EvidenceSource::DirectedQkRoom,
        dir_align: 0.95,
        atoms_added_on_binding: 0,
        is_direct_hop: false,
        workbench_node_id: None,
        via_port_child_id: None,
    }];
    let conflicts = BTreeSet::new();
    let falsified_edges = BTreeSet::new();
    let evidence = reread::Evidence::default();
    let (accepted, accepted_flips, vetoed_flips) = explore::selective_accept(
        &before,
        &half,
        &after,
        &verified,
        &conflicts,
        &falsified_edges,
        &evidence,
    );
    assert_eq!(accepted, vec![true, false, true]);
    assert_eq!(accepted_flips, 1);
    assert_eq!(vetoed_flips, 1);
}

#[test]
fn recursive_workbench_ten_invariant_closure_chain_and_budget_separation() -> Result<()> {
    // Minimal Recursive Structural Closure Acceptance Test (ALL 10 Invariants!):
    // Pure relation logic chain with ZERO manual ordering or hardcoded rules:
    //   A + B -> C  (tier 1)
    //   C + D -> E  (tier 2, using C as verified premise while A & B exit competition!)
    //   E + F -> G1 (tier 3, using E as verified premise!)
    //   H + I -> G2 (tier 1, independent disjoint branch on the same target entity!)
    //   G1 + G2 -> Higher Relation K (tier 4, canonical SO(3) space, supersedes G1/G2 premises!)
    //   K + L -> M  (tier 5, using K as ordinary workbench premise!)
    //   Recursive descent from M -> K -> (G1, G2) -> (E, F, H, I) -> (C, D) -> (A, B) leaves!
    //   Plus Natural Termination (`PoolExhausted`) vs Budget Termination (`BudgetReached` with
    //   preserved unfinished state).
    let text = vec![
        "甲起。".to_string(), // row 0: A (id 1)
        "乙成。".to_string(), // row 1: B (id 2) -> C born here
        "丁承。".to_string(), // row 2: D (id 3) -> E born here
        "戊桥。".to_string(), // row 3: H (id 4)
        "己定。".to_string(), // row 4: F/G1 (id 5, ch 6, X) & I/G2 (id 6, ch 7, Y) -> K born here
        "庚果。".to_string(), // row 5: L (id 7, ch 8, Z) -> M born here
    ];
    let prompt = "根？";
    let read = BTreeMap::from([("链".to_string(), text.clone())]);
    let train = vec![["链".to_string(), prompt.to_string(), text[5].clone()]];
    let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let mut g = Graph::new(&reader, &text, prompt)?;
    let q_end = g.rows[0].iter().position(|t| t.text == "？").unwrap();

    // Strictly geometric room bindings (ZERO literal string equality!):
    g.rows[0][0].grounded.push((501, X));
    g.rows[0][q_end + 1].grounded.push((501, X)); // R <-> A
    g.rows[0][q_end + 1].grounded.push((502, X));
    g.rows[1][q_end + 1].grounded.push((502, X)); // A <-> B
    g.rows[1][q_end + 1].grounded.push((503, X));
    g.rows[2][q_end + 1].grounded.push((503, X)); // C(B) <-> D
    g.rows[2][q_end + 1].grounded.push((504, X));
    g.rows[4][q_end + 1].grounded.push((504, X)); // E(D) <-> F(G1)
    g.rows[0][0].grounded.push((505, Y));
    g.rows[3][q_end + 1].grounded.push((505, Y)); // R <-> H
    g.rows[3][q_end + 1].grounded.push((506, Y));
    g.rows[4][q_end + 1].grounded.push((506, Y)); // H <-> I(G2)
    g.rows[4][q_end + 1].grounded.push((507, Z));
    g.rows[5][q_end + 1].grounded.push((507, Z)); // K(G) <-> L(M)

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    // Forward-only M1 & M2 blocks (so role-swap is genuinely rejected on every hop!):
    d.m1.insert((1, 2), [scale3(X, 8.0), [0.; 3], [0.; 3]]);  // R(1,X) -> A(2,X)
    d.m1.insert((1, 5), [scale3(Y, 7.0), [0.; 3], [0.; 3]]);  // R(1,X) -> H(5,Y)
    d.m2.insert((2, 3), [scale3(X, 8.0), [0.; 3], [0.; 3]]);  // A(2,X) -> B(3,X) => C
    d.m2.insert((3, 4), [scale3(X, 20.0), [0.; 3], [0.; 3]]); // C(3,X) -> D(4,X) => E
    d.m2.insert((4, 6), [scale3(X, 10.0), [0.; 3], [0.; 3]]); // E(4,X) -> F(6,X) => G1
    d.m2.insert((5, 7), [[0.; 3], scale3(Y, 6.0), [0.; 3]]);  // H(5,Y) -> I(7,Y) => G2
    d.m2.insert((6, 8), [scale3(Z, 5.0), [0.; 3], [0.; 3]]);  // K_port(6,X) -> L(8,Z) => M
    let weights_before = (d.m1.clone(), d.m2.clone(), d.m2_bwd.clone());

    let mut cycle = reader.cycle.take().unwrap();
    cycle.dual = Some(d.clone());
    let model = Model {
        ports: d.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };

    let atoms = [
        Atom { row: None, at: 0, slot: 100, channel: 1, vector: X },    // 0: root R
        Atom { row: Some(0), at: 0, slot: 101, channel: 2, vector: X }, // 1: A
        Atom { row: Some(1), at: 0, slot: 102, channel: 3, vector: X }, // 2: B
        Atom { row: Some(2), at: 0, slot: 103, channel: 4, vector: X }, // 3: D
        Atom { row: Some(3), at: 0, slot: 104, channel: 5, vector: Y }, // 4: H
        Atom { row: Some(4), at: 0, slot: 105, channel: 6, vector: X }, // 5: F (G1 local space A)
        Atom { row: Some(4), at: 0, slot: 106, channel: 7, vector: Y }, // 6: I (G2 local space B)
        Atom { row: Some(5), at: 0, slot: 107, channel: 8, vector: Z }, // 7: L (M target)
    ];
    let atoms_snapshot = atoms;

    let mut q_vec = ActiveDVec::default();
    q_vec.push(1, X);
    let mut s_vecs = vec![ActiveDVec::default(); 6];
    s_vecs[0].push(2, X);
    s_vecs[1].push(3, X);
    s_vecs[2].push(4, X);
    s_vecs[3].push(5, Y);
    s_vecs[4].push(6, X);
    s_vecs[4].push(7, Y);
    s_vecs[5].push(8, Z);
    // Base scores < tau1=0.25 so WITHOUT shared root R, every chain activation drops to 0.0!
    let base_scores = [0.20, 0.20, 0.20, 0.20, 0.10, 0.10];
    let disputed = vec![false; 6];
    let empty_bank = consolidate::ConsolidatedBank::default();
    let mut stats = reread::Stats::default();

    // Part A: Full autonomous recursive closure run (budget = 8 rounds).
    let (_, report, _) = explore::run_exploration_with_budget(
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        None,
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms,
        &disputed,
        &model,
        &empty_bank,
        8,
        false,
        &mut stats,
    )?;

    // Invariant 1-3 & 5: Autonomous discovery of C, E, G1, G2, K, and M!
    let wb = &report.workbench;
    let node_c = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::DerivedRelation && n.premises == vec![1, 2])
        .expect("C = A + B must be autonomously discovered");
    let node_g2 = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::DerivedRelation && n.premises == vec![4, 6])
        .expect("G2 = H + I must be autonomously discovered");
    let node_e = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::DerivedRelation && n.premises == vec![node_c.id, 3])
        .expect("E = C + D must be discovered using C as a verified premise");
    let node_g1 = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::DerivedRelation && n.premises == vec![node_e.id, 5])
        .expect("G1 = E + F must be discovered using E as a verified premise");
    assert_eq!(node_c.tier, 1);
    assert_eq!(node_e.tier, 2);
    assert_eq!(node_g1.tier, 3);
    assert_eq!(node_g2.tier, 1);

    // Invariant 4: Verified relations exit duplicate competition (never re-enter `entered_relation_ids`).
    let mut verified_so_far = BTreeSet::new();
    for r in &report.rounds {
        for &eid in &r.entered_relation_ids {
            assert!(
                !verified_so_far.contains(&eid),
                "verified relation {eid} must NOT re-enter competition in round {}",
                r.round
            );
        }
        for vp in &report.verified_paths {
            if vp.round == r.round {
                verified_so_far.extend(vp.relation_ids.iter().copied());
            }
        }
    }

    // Invariant 6: G1 + G2 form strictly verified Higher Relation K (tier 4), superseding G1 & G2 premises!
    assert_eq!(report.descent_verified_total, 1, "higher: {:?}", report.higher_relations);
    let node_k = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::ConvergentHigher)
        .expect("Higher Relation K = G1 + G2 must enter the unified workbench");
    assert_eq!(node_k.tier, 4);
    assert!(node_k.premises.contains(&node_g1.id) && node_k.premises.contains(&node_g2.id));
    assert!(!wb.nodes[node_g1.id].can_serve_as_premise, "K supersedes G1 premise to prevent double voting");
    assert!(!wb.nodes[node_g2.id].can_serve_as_premise, "K supersedes G2 premise to prevent double voting");

    // Invariant 7: K acts as an ordinary workbench premise operand to discover M = K + L (tier 5)!
    assert!(report.higher_reused_total >= 1);
    let node_m = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::DerivedRelation && n.premises == vec![node_k.id, 7])
        .expect("M = K + L must be autonomously discovered using Higher Relation K as a premise!");
    assert_eq!(node_m.tier, 5);
    assert_eq!(wb.max_tier, 5);

    // Invariant 8: Recursive multi-level descent from M traces back through K -> (G1, G2) -> ALL 7 original leaves!
    let trace_m = report
        .recursive_descents
        .iter()
        .find(|t| t.start_node_id == node_m.id)
        .expect("recursive descent trace for M must be recorded");
    assert!(trace_m.acyclic, "descent graph must be strictly acyclic");
    assert!(trace_m.all_so3_valid, "every SO(3) transform along descent must have det == 1");
    assert_eq!(trace_m.max_depth_reached, 5);
    assert_eq!(trace_m.leaf_node_ids, vec![1, 2, 3, 4, 5, 6, 7]);

    // Invariant 10: Natural termination (PoolExhausted), zero mutation of original atoms or weights!
    assert_eq!(report.termination, explore::TerminationReason::PoolExhausted);
    assert_eq!(wb.unfinished_competing_count, 0);
    assert_eq!(
        atoms.map(|a| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits))),
        atoms_snapshot.map(|a| (a.row, a.at, a.slot, a.channel, a.vector.map(f64::to_bits)))
    );
    let d_after = cycle.dual.as_ref().unwrap();
    assert_eq!(
        (d_after.m1.clone(), d_after.m2.clone(), d_after.m2_bwd.clone()),
        weights_before
    );

    // Part B: Budget separation — cap at `max_rounds = 2` -> BudgetReached with unfinished state preserved!
    let mut stats_b = reread::Stats::default();
    let (_, budget_report, _) = explore::run_exploration_with_budget(
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        None,
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms,
        &disputed,
        &model,
        &empty_bank,
        2,
        false,
        &mut stats_b,
    )?;
    assert_eq!(budget_report.termination, explore::TerminationReason::BudgetReached);
    assert!(
        budget_report.workbench.unfinished_competing_count > 0,
        "budget stop must explicitly preserve remaining unfinished competing relations"
    );
    Ok(())
}

#[test]
fn reread_split_enters_workbench_and_actively_wakes_suspended_subgoal() -> Result<()> {
    // Priorities #1 & #4 Acceptance Test:
    // Real V-conflict passage natively creates real P#0/P#1/PV#0 frontier QK rooms for "圆" & "踏".
    // 1. Round 1 has two candidates (`prompt` uses S3's exact learned token containing "踏", so
    //    neither "圆" nor "盒" appears in the question and S3 needs zero sub-word splitting):
    //    - Candidate 1 (`root -> S3@<踏-token> -> S5@"亮"`): Hop 1 genuinely binds via learned
    //      prior/book QK rooms (`hop1_verified = true`), while focus has zero overlap with "圆盒"
    //      on row 4 -> zero splits & missing Hop 2 -> `Insufficient { hop1_verified: true }`
    //      -> suspends edge & registers an active `PremiseSubGoal` on row 4 (`S5`)!
    //    - Candidate 2 (`root -> S1@"圆..." -> S5@"圆盒"`): splits "圆盒" -> ["圆", "盒"];
    //      "圆" natively hits real P#0/PV#0 frontier QK rooms and injects genuine `RereadSplit`
    //      3D atoms on row 4 straight into `RelationWorkbench`!
    // 2. The newly injected `RereadSplit` node on row 4 actively wakes the waiting `PremiseSubGoal`
    //    (`subgoals_satisfied >= 1`, `wakeups_triggered >= 1`) AND enters Round 2's matrix
    //    `entered_relation_ids` as a first-class competing operand!
    let text = vec![
        "小雀在圆池边。".to_string(), // row 0: P#0/PV#0 natively has "圆"
        "小燕在方池边。".to_string(), // row 1: V-conflict partner creating real P#0/P#1/PV#0
        "圆池边踩踏板。".to_string(), // row 2: learned token containing "踏"
        "方池边拍水面。".to_string(), // row 3: 2-hop branch B
        "圆盒亮。".to_string(),       // row 4: "圆盒" splits into ["圆", "盒"] hitting native P#0/PV#0!
    ];
    let read = BTreeMap::from([("池".to_string(), text[..4].to_vec())]);
    let train = vec![["池".to_string(), "小雀在哪里？".to_string(), text[0].clone()]];
    let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    reader.memory.lexicon.confirm_block("圆盒");
    let opening = reader.open(&text);
    assert!(
        opening.as_ref().is_some_and(|o| !o.qk_rooms.is_empty()),
        "4-sentence V-conflict passage must build real composite QK rooms"
    );
    let probe_g = Graph::with_view(&reader, &text, "？", opening.as_ref())?;
    let probe_q_end = probe_g.rows[0].iter().position(|t| t.text == "？").unwrap();
    let s2_ta_token = probe_g.rows[2][probe_q_end + 1..]
        .iter()
        .find(|t| t.text.contains('踏'))
        .expect("S3 should contain a learned token with 踏")
        .text
        .clone();
    let prompt_owned = format!("{s2_ta_token}？");
    let prompt = prompt_owned.as_str();
    let g = Graph::with_view(&reader, &text, prompt, opening.as_ref())?;
    let q_end = g.rows[0].iter().position(|t| t.text == "？").unwrap();
    let s0_at_yuan = g.rows[0][q_end + 1..]
        .iter()
        .position(|t| t.text.contains('圆'))
        .expect("S1 should contain 圆");
    let s2_at_ta = g.rows[2][q_end + 1..]
        .iter()
        .position(|t| t.text == s2_ta_token)
        .expect("S3 should contain exact s2_ta_token");
    let s4_at_box = g.rows[4][q_end + 1..]
        .iter()
        .position(|t| t.text == "圆盒")
        .expect("S5 should contain 圆盒");
    let s4_at_liang = g.rows[4][q_end + 1..]
        .iter()
        .position(|t| t.text == "亮")
        .expect("S5 should contain 亮");

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    // Candidate 1 (`root -> S3@<踏-token> -> S5@"亮"`): stronger -> Hop 1 verified, Hop 2 missing -> SubGoal on row 4!
    d.m1.insert((1, 2), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
    d.m2.insert((2, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
    // Candidate 2 (`root -> S1@"圆..." -> S5@"圆盒"`): splits "圆盒" -> RereadSplit on row 4!
    d.m1.insert((1, 4), [scale3(Y, 1.5), [0.; 3], [0.; 3]]);
    d.m2.insert((4, 5), [[0.; 3], scale3(Y, 1.5), [0.; 3]]);

    let mut cycle = reader.cycle.take().unwrap();
    cycle.dual = Some(d.clone());
    let model = Model {
        ports: d.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };
    let atoms = [
        Atom { row: None, at: 0, slot: 900, channel: 1, vector: X },              // 0: root <踏-token>
        Atom { row: Some(2), at: s2_at_ta, slot: 901, channel: 2, vector: X },    // 1: S3@<踏-token>
        Atom { row: Some(4), at: s4_at_liang, slot: 902, channel: 3, vector: X }, // 2: S5@"亮"
        Atom { row: Some(0), at: s0_at_yuan, slot: 903, channel: 4, vector: Y },  // 3: S1@"圆..."
        Atom { row: Some(4), at: s4_at_box, slot: 904, channel: 5, vector: Y },   // 4: S5@"圆盒"
    ];
    let mut q_vec = ActiveDVec::default();
    q_vec.push(1, X);
    let mut s_vecs = vec![ActiveDVec::default(); 5];
    s_vecs[2].push(2, X);
    s_vecs[0].push(4, Y);
    s_vecs[4].push(3, X);
    s_vecs[4].push(5, Y);
    let base_scores = [0.2, 0.2, 0.2, 0.2, 0.2];
    let disputed = vec![false; 5];
    let empty_bank = consolidate::ConsolidatedBank::default();
    let mut stats = reread::Stats::default();

    let (_, report, _) = explore::run_exploration_with_budget(
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        opening.as_ref(),
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms,
        &disputed,
        &model,
        &empty_bank,
        4,
        false,
        &mut stats,
    )?;

    let wb = &report.workbench;
    assert!(
        wb.reread_split_nodes > 0,
        "newly uncovered RereadSplit atoms must enter RelationWorkbench as real nodes: rounds={:?}",
        report.rounds
    );
    assert!(
        wb.subgoals_created >= 1,
        "Insufficient verdict must register an active PremiseSubGoal: rounds={:?}",
        report.rounds
    );
    // Part A strict Woken vs Satisfied boundary (B62): splitting a DIFFERENT token "圆盒" (at=0)
    // on row 4 cannot overlap "亮" (at=1) in `spans_overlap`, so it must NOT falsely wake or
    // mark the waiting sub-goal `Satisfied` (R5: "至多唤醒，不标记完成").
    assert_eq!(
        wb.subgoals_woken, 0,
        "unrelated different-token same-row split must NOT falsely wake sub-goal: {:?}",
        wb.subgoals
    );
    assert_eq!(
        wb.subgoals_satisfied, 0,
        "unrelated same-row split must NOT falsely mark a sub-goal Satisfied: {:?}",
        wb.subgoals
    );
    assert_eq!(
        wb.subgoals[0].status,
        explore::SubGoalStatus::Pending,
        "failed re-evaluation after wakeup must revert Woken -> Pending: {:?}",
        wb.subgoals[0]
    );
    assert!(
        report.rounds.len() >= 2,
        "woken subgoal & new split node must drive Round 2: {:?}",
        report.rounds
    );
    let first_split_id = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::RereadSplit && n.atom.row.is_some())
        .map(|n| n.id)
        .expect("should have a passage RereadSplit node");
    assert!(
        report.rounds[1].entered_relation_ids.contains(&first_split_id),
        "RereadSplit node {first_split_id} must enter Round 2's dynamic matrix: {:?}",
        report.rounds[1].entered_relation_ids
    );

    // Part B (TRUE Active Sub-Goal Solving Closed Loop with ZERO Candidate 2!):
    // Place `via` (`s2_ta_token`) on row 4 (`"<s2_ta_token>响。"`, ZERO "圆" on row 4) and
    // `target` ("圆盒") on row 5 (`"圆盒亮。"`). Node 3 (`S1@"圆..."` on row 0) shares `P#0`
    // with `via` but has ZERO M1/M2 weights (so NO Candidate 2 is ever nominated by the matrix!).
    // Round 1: only edge `(0, 1, 2)` runs -> row 4 & row 5 cannot split "圆盒" -> `Insufficient { hop1_verified: true }`
    //   -> creates `PremiseSubGoal { needed_row: 5, status: Pending }`.
    // Round 2: active sub-goal solver inspects grounded-room adjacency from `via` (row 4), finds
    //   room-adjacent `S1@"圆..."` (row 0), actively probes `[row 0, row 5]`, splits "圆盒" -> ["圆", "盒"],
    //   injects real `RereadSplit` atoms hitting P#0, wakes `(0, 1, 2)` (`Pending -> Woken`),
    //   re-evaluates `(0, 1, 2)` -> `Verdict::Verified (SplitSharedRoom)` -> `SubGoalStatus::Satisfied`!
    let text_b = vec![
        "小雀在圆池边。".to_string(),
        "小燕在方池边。".to_string(),
        "圆池边踩踏板。".to_string(),
        "方池边拍水面。".to_string(),
        format!("{s2_ta_token}响。"), // row 4: exact learned token in P#0, zero '圆'
        "圆盒亮。".to_string(),       // row 5: unsplit compound "圆盒"
    ];
    let opening_b = reader.open(&text_b);
    let g_b = Graph::with_view(&reader, &text_b, prompt, opening_b.as_ref())?;
    let q_end_b = g_b.rows[0].iter().position(|t| t.text == "？").unwrap();
    let b_s0_yuan = g_b.rows[0][q_end_b + 1..]
        .iter()
        .position(|t| t.text.contains('圆'))
        .expect("S1 should contain 圆");
    let b_s4_ta = g_b.rows[4][q_end_b + 1..]
        .iter()
        .position(|t| t.text == s2_ta_token)
        .expect("S5 should contain exact s2_ta_token");
    let b_s5_box = g_b.rows[5][q_end_b + 1..]
        .iter()
        .position(|t| t.text == "圆盒")
        .expect("S6 should contain 圆盒");

    let mut d_active = DualDynamicAttn::new();
    d_active.m1.clear();
    d_active.m2.clear();
    d_active.m2_bwd.clear();
    d_active.m1.insert((1, 2), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
    d_active.m2.insert((2, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
    cycle.dual = Some(d_active.clone());
    let model_active = Model {
        ports: d_active.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };
    let atoms_active = [
        Atom { row: None, at: 0, slot: 900, channel: 1, vector: X },           // 0: root <踏-token>
        Atom { row: Some(4), at: b_s4_ta, slot: 901, channel: 2, vector: X },  // 1: S5@<踏-token>
        Atom { row: Some(5), at: b_s5_box, slot: 902, channel: 3, vector: X }, // 2: S6@"圆盒"
        Atom { row: Some(0), at: b_s0_yuan, slot: 903, channel: 4, vector: Y }, // 3: dormant room-adjacent bridge (NO M1/M2!)
    ];
    let mut q_act = ActiveDVec::default();
    q_act.push(1, X);
    let mut ss_act = vec![ActiveDVec::default(); 6];
    ss_act[4].push(2, X);
    ss_act[5].push(3, X);
    let base_b = [0.2; 6];
    let disp_b = vec![false; 6];
    let mut stats_act = reread::Stats::default();
    let (_, rep_act, _) = explore::run_exploration_with_budget(
        &cycle,
        &reader,
        &text_b,
        prompt,
        &g_b,
        opening_b.as_ref(),
        &base_b,
        &q_act,
        &ss_act,
        &base_b,
        &atoms_active,
        &disp_b,
        &model_active,
        &empty_bank,
        4,
        false,
        &mut stats_act,
    )?;
    let wb_act = &rep_act.workbench;
    assert!(
        wb_act.active_subgoal_probes >= 1,
        "pending sub-goal must trigger active solving probe even with zero Candidate 2: {:?}",
        wb_act.subgoals
    );
    assert!(
        wb_act.reread_split_nodes > 0 && wb_act.wakeups_triggered >= 1,
        "active probe must uncover RereadSplit atoms and wake waiting edge: {:?}",
        wb_act.subgoals
    );
    assert!(
        wb_act.subgoals_satisfied >= 1
            && wb_act
                .subgoals
                .iter()
                .any(|sg| sg.status == explore::SubGoalStatus::Satisfied && sg.satisfied_by_node.is_some()),
        "woken waiting edge must genuinely pass verification and mark sub-goal Satisfied: rounds={:?} subgoals={:?}",
        rep_act.rounds,
        wb_act.subgoals
    );
    assert!(
        rep_act
            .verified_paths
            .iter()
            .any(|p| p.via_id == 1 && p.target_id == 2 && p.via_target_evidence == reread::EvidenceSource::SplitSharedRoom),
        "original waiting edge (0, 1, 2) must complete verification via uncovered SplitSharedRoom: {:?}",
        rep_act.verified_paths
    );
    Ok(())
}

#[test]
fn derived_direction_divergence_matches_real_derivation_dag_not_leaf_vectors() -> Result<()> {
    // P0 #1: Forward reasoning and counterfactual verification MUST follow the EXACT SAME
    // derived direction (`C = M2(A, B)` -> `E = M2(C, D)`), NOT flatten back to leaf `B`!
    // Exact example:
    // - `B`'s original vector = `X = [1, 0, 0]`, `A` = `X`.
    // - `M2(A -> B)` outputs derived `C.direction = [0.6, 0.8, 0.0]` (`dir_align` with `B` = 0.6 >= 0.35).
    // - `M2(C -> D)` responds ONLY to the Y-component (`row 1 = [10, 0, 0]`, `row 0 = [0, 0, 0]`):
    //   * On raw leaf `B = X`: `X^T W X = 0.0` (old flattened verification fails with 0.0!).
    //   * On real derived `C = [0.6, 0.8, 0.0]`: `[0.6, 0.8, 0]^T W X = 8.0 > 0` (SUCCEEDS!).
    // - Converges with independent branch `H + I -> E2` into a Verified `ConvergentHigher`!
    // - Negative control: if `M2(C -> D)` ONLY responds to `Z` while `A + B -> C` produces `[0.6, 0.8, 0]`,
    //   DAG replay returns `0.0` (never fakes support using raw leaf vectors).
    let text = vec![
        "甲到。".to_string(), // row 0: A
        "乙转。".to_string(), // row 1: B -> C (derived direction [0.6, 0.8, 0])
        "丙支。".to_string(), // row 2: H
        "丁合。".to_string(), // row 3: D (target E) & I (target E2)
    ];
    let prompt = "根？";
    let read = BTreeMap::from([("链".to_string(), text.clone())]);
    let train = vec![["链".to_string(), prompt.to_string(), text[3].clone()]];
    let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let mut g = Graph::new(&reader, &text, prompt)?;
    let q_end = g.rows[0].iter().position(|t| t.text == "？").unwrap();
    g.rows[0][0].grounded.push((601, X));
    g.rows[0][q_end + 1].grounded.push((601, X)); // R -> A
    g.rows[0][0].grounded.push((602, Y));
    g.rows[2][q_end + 1].grounded.push((602, Y)); // R -> H
    g.rows[0][q_end + 1].grounded.push((603, X));
    g.rows[1][q_end + 1].grounded.push((603, X)); // A -> B
    g.rows[1][q_end + 1].grounded.push((604, X));
    g.rows[3][q_end + 1].grounded.push((604, X)); // C -> D
    g.rows[2][q_end + 1].grounded.push((605, Y));
    g.rows[3][q_end + 1].grounded.push((605, Y)); // H -> I

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    d.m1.insert((1, 2), [scale3(X, 8.0), [0.; 3], [0.; 3]]); // R(1,X) -> A(2,X)
    d.m1.insert((1, 5), [scale3(Y, 7.0), [0.; 3], [0.; 3]]); // R(1,X) -> H(5,Y)
    // A(2,X) -> B(3,X): w^T * X = [6, 8, 0] -> derived C.direction = [0.6, 0.8, 0]!
    d.m2.insert((2, 3), [[6.0, 8.0, 0.0], [0.; 3], [0.; 3]]);
    // C(3, [0.6,0.8,0]) -> D(4,X): ZERO on raw B=X ([1,0,0]), POSITIVE ONLY on Y-component!
    d.m2.insert((3, 4), [[0.; 3], [10.0, 0.0, 0.0], [0.; 3]]);
    // Independent branch H(5,Y) -> I(6,Y) => E2 (output direction Y)
    d.m2.insert((5, 6), [[0.; 3], scale3(Y, 6.0), [0.; 3]]);

    let mut cycle = reader.cycle.take().unwrap();
    cycle.dual = Some(d.clone());
    let model = Model {
        ports: d.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };
    let atoms = [
        Atom { row: None, at: 0, slot: 600, channel: 1, vector: X },    // 0: R
        Atom { row: Some(0), at: 0, slot: 601, channel: 2, vector: X }, // 1: A
        Atom { row: Some(1), at: 0, slot: 603, channel: 3, vector: X }, // 2: B (raw X!)
        Atom { row: Some(2), at: 0, slot: 602, channel: 5, vector: Y }, // 3: H
        Atom { row: Some(3), at: 0, slot: 604, channel: 4, vector: X }, // 4: D
        Atom { row: Some(3), at: 0, slot: 605, channel: 6, vector: Y }, // 5: I
    ];
    let mut q_vec = ActiveDVec::default();
    q_vec.push(1, X);
    let mut s_vecs = vec![ActiveDVec::default(); 4];
    s_vecs[0].push(2, X);
    s_vecs[1].push(3, X);
    s_vecs[2].push(5, Y);
    s_vecs[3].push(4, X);
    s_vecs[3].push(6, Y);
    let base_scores = [0.20, 0.20, 0.20, 0.10];
    let disputed = vec![false; 4];
    let empty_bank = consolidate::ConsolidatedBank::default();
    let mut stats = reread::Stats::default();

    // Confirm raw leaf `B` indeed produces ZERO on `M2(3, 4)`!
    assert!(
        d.interaction(Hop::Forward, atoms[2].input(), atoms[4].input()).is_none(),
        "raw leaf B=X must produce ZERO signal on M2(3, 4)"
    );

    let (_, report, _) = explore::run_exploration_with_budget(
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        None,
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms,
        &disputed,
        &model,
        &empty_bank,
        6,
        false,
        &mut stats,
    )?;

    let wb = &report.workbench;
    let node_c = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::DerivedRelation && n.premises == vec![1, 2])
        .expect("C = A + B must be derived");
    assert!(
        (node_c.direction[0] - 0.6).abs() < 1e-6 && (node_c.direction[1] - 0.8).abs() < 1e-6,
        "C must store its real derived direction [0.6, 0.8, 0], got {:?}",
        node_c.direction
    );
    let node_e = wb
        .nodes
        .iter()
        .find(|n| n.source == explore::RelationSource::DerivedRelation && n.premises == vec![node_c.id, 4])
        .expect("E = C + D must be derived using C's real derived direction [0.6, 0.8, 0]");
    assert!(
        report.higher_relations.iter().any(|h| h.status == explore::HigherStatus::Verified),
        "E (divergent derived direction) + E2 must pass topological DAG counterfactual ablation & verify: {:?}",
        report.higher_relations
    );

    // Negative control: if M2(3, 4) ONLY responds to raw X (`[10, 0, 0]` on row 0) while we
    // modify M2(2, 3) to produce pure Y (`[0, 8, 0]` on row 0), topological DAG replay of E
    // MUST return 0.0 (cannot fake support from raw leaf B=X!).
    let mut d_neg = d.clone();
    d_neg.m2.insert((2, 3), [[0.0, 8.0, 0.0], [0.; 3], [0.; 3]]); // C' -> pure Y (0 X-component!)
    d_neg.m2.insert((3, 4), [[10.0, 0.0, 0.0], [0.; 3], [0.; 3]]); // responds ONLY to X!
    let mut wb_replay = explore::RelationWorkbench::from_initial_atoms(&atoms);
    wb_replay.nodes = wb.nodes.clone();
    let rep_neg = wb_replay.evaluate_dag_node(
        node_e.id,
        &d_neg,
        &base_scores,
        &q_vec.lex_seq,
        Some(atoms[0]),
        &BTreeSet::new(),
    );
    let act_neg = rep_neg.causal_activation;
    assert_eq!(
        act_neg, 0.0,
        "DAG replay must reject when real derived C' has zero projection on M2(C->D), even if raw B=X would match!"
    );
    Ok(())
}

#[test]
fn higher_relation_second_port_recursive_convergence_and_branch_order_invariance() -> Result<()> {
    // P0 #2: Multi-level higher-relation recursion via SECOND local port + branch-order invariance!
    //   A + B -> G1 (ch 6, X)
    //   C + D -> G2 (ch 7, Y)
    //   G1 + G2 -> K (ConvergentHigher: Port A = ch 6, Port B = ch 7)
    //   K's Port A (ch 6) has NO block to L (ch 8)! ONLY Port B (ch 7 -> G2!) connects to L -> M!
    //   Independent branch H + I -> M2 (ch 9, Z) targets the same entity as M!
    //   M + M2 -> N (higher tier ConvergentHigher whose DAG replay MUST traverse K's Port B -> G2!)
    //   N + J -> P (continues recursively one tier further!)
    // Finally, swap G1 vs G2 weights so K stores `[G2, G1]` instead of `[G1, G2]` and assert
    // identical M, N (Verified), P, and descended leaf provenance!
    let run_with_g2_stronger = |g2_stronger: bool| -> Result<explore::ExplorationReport> {
        let text = vec![
            "甲起。".to_string(), // row 0: A (branch 1)
            "丙起。".to_string(), // row 1: C (branch 2)
            "合点。".to_string(), // row 2: B (G1, ch 6) & D (G2, ch 7) -> K
            "旁起。".to_string(), // row 3: H (independent M2 branch)
            "再合。".to_string(), // row 4: L (M, ch 8) & I (M2, ch 9) -> N
            "终结。".to_string(), // row 5: J (P, ch 10)
        ];
        let prompt = "根？";
        let read = BTreeMap::from([("双港".to_string(), text.clone())]);
        let train = vec![["双港".to_string(), prompt.to_string(), text[5].clone()]];
        let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
        let mut g = Graph::new(&reader, &text, prompt)?;
        let q_end = g.rows[0].iter().position(|t| t.text == "？").unwrap();
        // Root bindings: R -> A, R -> C, R -> H
        g.rows[0][0].grounded.push((701, X));
        g.rows[0][q_end + 1].grounded.push((701, X));
        g.rows[0][0].grounded.push((702, Y));
        g.rows[1][q_end + 1].grounded.push((702, Y));
        g.rows[0][0].grounded.push((703, Z));
        g.rows[3][q_end + 1].grounded.push((703, Z));
        // Hop bindings: A->B, C->D, K(row2)->L(row4), H->I, N(row4)->J(row5)
        g.rows[0][q_end + 1].grounded.push((704, X));
        g.rows[2][q_end + 1].grounded.push((704, X));
        g.rows[1][q_end + 1].grounded.push((705, Y));
        g.rows[2][q_end + 1].grounded.push((705, Y));
        g.rows[2][q_end + 1].grounded.push((706, Y));
        g.rows[4][q_end + 1].grounded.push((706, Y));
        g.rows[3][q_end + 1].grounded.push((707, Z));
        g.rows[4][q_end + 1].grounded.push((707, Z));
        g.rows[4][q_end + 1].grounded.push((708, X));
        g.rows[5][q_end + 1].grounded.push((708, X));

        let (w_a, w_c) = if g2_stronger { (6.0, 9.0) } else { (9.0, 6.0) };
        let mut d = DualDynamicAttn::new();
        d.m1.clear();
        d.m2.clear();
        d.m2_bwd.clear();
        d.m1.insert((1, 2), [scale3(X, w_a), [0.; 3], [0.; 3]]); // R -> A
        d.m1.insert((1, 3), [scale3(Y, w_c), [0.; 3], [0.; 3]]); // R -> C
        d.m1.insert((1, 4), [scale3(Z, 5.0), [0.; 3], [0.; 3]]); // R -> H
        d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]); // A -> B => G1 (ch 6, X)
        d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]); // C -> D => G2 (ch 7, Y)
        // CRITICAL: Port A (ch 6) has NO block to L (ch 8)! ONLY Port B (ch 7 -> G2!) connects to L!
        d.m2.insert((7, 8), [[0.; 3], scale3(X, 8.0), [0.; 3]]); // K_port(ch 7, Y) -> L(ch 8, X) => M (dir X)
        d.m2.insert((4, 9), [[0.; 3], [0.; 3], scale3(Z, 8.0)]); // H -> I => M2 (ch 9, Z)
        // N's port on ch 8 (X) continues recursively into J (ch 10, X) => P!
        d.m2.insert((8, 10), [scale3(X, 7.0), [0.; 3], [0.; 3]]);

        let mut cycle = reader.cycle.take().unwrap();
        cycle.dual = Some(d.clone());
        let model = Model {
            ports: d.with_relation_ports(),
            joint: None,
            strength: 1.,
            consolidated: consolidate::ConsolidatedBank::default(),
        };
        let atoms = [
            Atom { row: None, at: 0, slot: 700, channel: 1, vector: X },     // 0: R
            Atom { row: Some(0), at: 0, slot: 701, channel: 2, vector: X },  // 1: A
            Atom { row: Some(1), at: 0, slot: 702, channel: 3, vector: Y },  // 2: C
            Atom { row: Some(2), at: 0, slot: 704, channel: 6, vector: X },  // 3: B (G1)
            Atom { row: Some(2), at: 0, slot: 705, channel: 7, vector: Y },  // 4: D (G2)
            Atom { row: Some(3), at: 0, slot: 703, channel: 4, vector: Z },  // 5: H
            Atom { row: Some(4), at: 0, slot: 706, channel: 8, vector: X },  // 6: L (M)
            Atom { row: Some(4), at: 0, slot: 707, channel: 9, vector: Z },  // 7: I (M2)
            Atom { row: Some(5), at: 0, slot: 708, channel: 10, vector: X }, // 8: J (P)
        ];
        let mut q_vec = ActiveDVec::default();
        q_vec.push(1, X);
        let mut s_vecs = vec![ActiveDVec::default(); 6];
        s_vecs[0].push(2, X);
        s_vecs[1].push(3, Y);
        s_vecs[2].push(6, X);
        s_vecs[2].push(7, Y);
        s_vecs[3].push(4, Z);
        s_vecs[4].push(8, X);
        s_vecs[4].push(9, Z);
        s_vecs[5].push(10, X);
        let base_scores = [0.20, 0.20, 0.15, 0.20, 0.15, 0.10];
        let disputed = vec![false; 6];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let mut stats = reread::Stats::default();
        let (_, report, _) = explore::run_exploration_with_budget(
            &cycle,
            &reader,
            &text,
            prompt,
            &g,
            None,
            &base_scores,
            &q_vec,
            &s_vecs,
            &base_scores,
            &atoms,
            &disputed,
            &model,
            &empty_bank,
            8,
            false,
            &mut stats,
        )?;
        Ok(report)
    };

    let rep_ab = run_with_g2_stronger(false)?;
    let rep_ba = run_with_g2_stronger(true)?;

    for (label, rep) in [("G1_first", &rep_ab), ("G2_first", &rep_ba)] {
        let wb = &rep.workbench;
        let node_g2 = wb
            .nodes
            .iter()
            .find(|n| n.source == explore::RelationSource::DerivedRelation && n.premises == vec![2, 4])
            .unwrap_or_else(|| panic!("[{label}] G2 = C + D must exist"));
        let node_k = wb
            .nodes
            .iter()
            .find(|n| n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(2))
            .unwrap_or_else(|| panic!("[{label}] K = G1 + G2 must exist"));
        let node_m = wb
            .nodes
            .iter()
            .find(|n| {
                n.source == explore::RelationSource::DerivedRelation
                    && n.premises == vec![node_k.id, 6]
            })
            .unwrap_or_else(|| panic!("[{label}] M = K_port2 + L must exist: {:?}", wb.nodes));
        let op_m = node_m.derivation.as_ref().expect("M must store DerivationOp");
        assert_eq!(
            op_m.via_port_child_id,
            Some(node_g2.id),
            "[{label}] M must record exact port provenance pointing to G2 (ch 7), not premises[0]!"
        );
        assert_eq!(op_m.via_input.channel, 7);
        let node_n = wb
            .nodes
            .iter()
            .find(|n| n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(4))
            .unwrap_or_else(|| {
                panic!(
                    "[{label}] N = M + M2 (second-tier ConvergentHigher!) must pass verification: {:?}",
                    rep.higher_relations
                )
            });
        let node_p = wb
            .nodes
            .iter()
            .find(|n| {
                n.source == explore::RelationSource::DerivedRelation
                    && n.premises == vec![node_n.id, 8]
            })
            .unwrap_or_else(|| panic!("[{label}] P = N + J must continue recursively: {:?}", wb.nodes));
        let trace_p = rep
            .recursive_descents
            .iter()
            .find(|t| t.start_node_id == node_p.id)
            .unwrap_or_else(|| panic!("[{label}] P must have a verified recursive descent trace"));
        assert!(
            trace_p.verified
                && trace_p.acyclic
                && trace_p.all_so3_valid
                && trace_p.all_axes_aligned
                && trace_p.all_derivations_reverified
                && trace_p.all_leaves_grounded,
            "[{label}] P descent trace must pass ALL chained top-down re-verification checks: {trace_p:?}"
        );
        let leaf_set: BTreeSet<usize> = trace_p.leaf_node_ids.iter().copied().collect();
        let expected: BTreeSet<usize> = [1, 2, 3, 4, 5, 6, 7, 8].into_iter().collect();
        assert_eq!(leaf_set, expected, "[{label}] P must descend to all 8 leaves");
    }
    assert_eq!(rep_ab.descent_verified_total, 2, "both K and N must verify");
    assert_eq!(rep_ba.descent_verified_total, 2, "swapping G1/G2 order must verify both K and N identically");
    Ok(())
}

#[test]
fn recursive_descent_reverification_gates_corrupted_so3_axis_and_matrix() -> Result<()> {
    // P0 #3: Chained top-down recursive descent re-verification MUST reject:
    //   1. Non-orthogonal shear with `det(R) == 1.0` (must check `R^T R = I`, not just `det = 1`!);
    //   2. Valid `SO(3)` 180-deg flip that breaks `local_axis_align`;
    //   3. Corrupted rotation whose `link.local_axis` was ALSO spoofed, caught by propagating the
    //      recovered direction down into the child `DerivedRelation`'s frozen M2 re-check;
    //   4. Out-of-bounds leaf token grounding.
    let text = vec![
        "甲起。".to_string(),
        "乙起。".to_string(),
        "丙合。".to_string(),
    ];
    let prompt = "根？";
    let read = BTreeMap::from([("验".to_string(), text.clone())]);
    let train = vec![["验".to_string(), prompt.to_string(), text[2].clone()]];
    let reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let g = Graph::new(&reader, &text, prompt)?;

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    d.m1.insert((1, 2), [scale3(X, 4.0), [0.; 3], [0.; 3]]);
    d.m1.insert((1, 3), [scale3(Y, 4.0), [0.; 3], [0.; 3]]);
    d.m2.insert((2, 4), [scale3(X, 5.0), [0.; 3], [0.; 3]]);
    d.m2.insert((3, 5), [[0.; 3], scale3(Y, 5.0), [0.; 3]]);

    let atoms = [
        Atom { row: None, at: 0, slot: 800, channel: 1, vector: X },
        Atom { row: Some(0), at: 0, slot: 801, channel: 2, vector: X },
        Atom { row: Some(1), at: 0, slot: 802, channel: 3, vector: Y },
        Atom { row: Some(2), at: 0, slot: 803, channel: 4, vector: X },
        Atom { row: Some(2), at: 0, slot: 804, channel: 5, vector: Y },
    ];
    let mut wb = explore::RelationWorkbench::from_initial_atoms(&atoms);
    let ga = wb.record_verified_derivation(
        1, 0, atoms[0], 1, None, None, atoms[1], 3, atoms[3], true, X, 0.5, "A->B".into(),
    );
    let gb = wb.record_verified_derivation(
        1, 0, atoms[0], 2, None, None, atoms[2], 4, atoms[4], true, Y, 0.5, "C->D".into(),
    );
    let id_mat = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let rot_y_to_x = crate::math3d::align_so3_single(Y, X);
    let k_id = wb.record_convergent_higher(
        1, 0, 0, atoms[0], 0, atoms[0], ga, gb, 2, 0, X, id_mat, rot_y_to_x, X, Y, 0.5,
    );

    // 0. Clean baseline must pass ALL checks!
    let clean = wb.verify_recursive_descent(k_id, &d, &g, None);
    assert!(
        clean.verified && clean.all_so3_valid && clean.all_axes_aligned && clean.all_derivations_reverified && clean.all_leaves_grounded && clean.reverification_checks >= 2,
        "clean trace must verify: {clean:?}"
    );

    // 1. Shear matrix with `det == 1.0` but `R^T R != I` must be rejected!
    let shear = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!((workbench::mat3x3_det(&shear) - 1.0).abs() < 1e-9);
    let (tent_shear, _) =
        wb.verify_tentative_higher_descent(X, ga, shear, X, gb, rot_y_to_x, Y, &d, &g, None);
    assert!(!tent_shear, "non-orthogonal shear with det=1 must fail pre-acceptance descent gate!");
    let mut wb_shear = wb.clone();
    wb_shear.nodes[k_id].descent_links[0].rotation_to_parent = shear;
    let t_shear = wb_shear.verify_recursive_descent(k_id, &d, &g, None);
    assert!(!t_shear.all_so3_valid && !t_shear.verified, "{t_shear:?}");

    // 2. Valid SO(3) 180-deg rotation around Z flips X -> -X -> fails `all_axes_aligned`!
    let flip_z_180 = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(explore::is_valid_so3(&flip_z_180));
    let mut wb_flip = wb.clone();
    wb_flip.nodes[k_id].descent_links[0].rotation_to_parent = flip_z_180;
    let t_flip = wb_flip.verify_recursive_descent(k_id, &d, &g, None);
    assert!(!t_flip.all_axes_aligned && !t_flip.verified, "{t_flip:?}");

    // 3. Even if `link.local_axis` is ALSO spoofed to `-X`, top-down propagation catches it
    //    when re-verifying child `ga`'s frozen M2 derivation (`recomputed = +X` vs `incoming = -X`)!
    wb_flip.nodes[k_id].descent_links[0].local_axis = scale3(X, -1.0);
    let t_spoof = wb_flip.verify_recursive_descent(k_id, &d, &g, None);
    assert!(
        !t_spoof.all_derivations_reverified && !t_spoof.verified,
        "spoofed local_axis must STILL be caught by child M2 re-verification: {t_spoof:?}"
    );

    // 4. Out-of-bounds leaf token offset fails `all_leaves_grounded`!
    let mut wb_oob = wb.clone();
    wb_oob.nodes[1].atom.at = 99;
    let t_oob = wb_oob.verify_recursive_descent(k_id, &d, &g, None);
    assert!(!t_oob.all_leaves_grounded && !t_oob.verified, "{t_oob:?}");
    Ok(())
}

#[test]
fn falsified_strong_root_and_failed_direct_root_unlock_weaker_root_without_early_stop() -> Result<()> {
    // P1 #5: End-to-end scheduling & natural termination!
    //   - Case A: Strong root (2.0) hits Conflict on `via -> target`; exploration MUST NOT early-stop
    //     after Round 1, and MUST unlock weaker valid root (1.0) in Round 2!
    //   - Case B: Strong root fails 1-hop direct verification; edge-level `tried_direct_edges`
    //     MUST NOT block weaker valid root from verifying the same 1-hop relation in Round 2!
    let text = vec![
        "甲在红台前。".to_string(),
        "乙在蓝台前。".to_string(),
        "蓝台上的钟响了。".to_string(),
        "红台上的灯亮了。".to_string(),
    ];
    let prompt = "甲乙？";
    let read = BTreeMap::from([("景".to_string(), vec!["山很高。".to_string(), "河很长。".to_string()])]);
    let train = vec![["景".to_string(), "山怎样？".to_string(), "山很高。".to_string()]];
    let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let opening = reader.open(&text);
    let mut g = Graph::with_view(&reader, &text, prompt, opening.as_ref())?;
    let q_end = g.rows[0].iter().position(|t| t.text == "？").unwrap();
    // Root 0 ("甲", at=0) conflicts with S2 ("乙") in PV#, while Root 1 ("乙", at=1) binds S2 ("乙")!
    let r_weak_at = g.rows[0][..q_end]
        .iter()
        .position(|t| t.text == "乙")
        .unwrap_or(1);
    g.rows[0][r_weak_at].grounded.push((950, Y));
    g.rows[1][q_end + 1].grounded.push((950, Y));
    g.rows[1][q_end + 1].grounded.push((951, Y));
    g.rows[2][q_end + 1].grounded.push((951, Y));

    // Case A: 2-hop conflict on StrongRoot -> unlocks WeakRoot in Round 2!
    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    d.m1.insert((1, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]); // StrongRoot(ch1) -> via(S2, ch3)
    d.m1.insert((2, 3), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // WeakRoot(ch2) -> via(S2, ch3)
    d.m2.insert((3, 4), [scale3(X, 2.0), [0.; 3], [0.; 3]]); // via(S2, ch3) -> target(S3, ch4)
    let mut cycle = reader.cycle.take().unwrap();
    cycle.dual = Some(d.clone());
    let model = Model {
        ports: d.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };
    let pv_slot = opening
        .as_ref()
        .and_then(|o| {
            o.meta
                .iter()
                .find(|(&s, m)| {
                    m.label.starts_with("PV#")
                        && o.qk_rooms.iter().any(|(slot, room)| {
                            *slot == s && room.query_pos("甲").is_some() && room.key_pos("乙").is_some()
                        })
                })
                .map(|(&s, _)| s)
        })
        .expect("4-sentence contrast passage must have a real PV# antipodal room separating 甲 and 乙");
    let atoms_a = [
        Atom { row: None, at: 0, slot: pv_slot, channel: 1, vector: X },      // 0: StrongRoot "甲" (PV# conflict w/ S2 "乙"!)
        Atom { row: None, at: r_weak_at, slot: 950, channel: 2, vector: X },  // 1: WeakRoot "乙" (valid!)
        Atom { row: Some(1), at: 0, slot: pv_slot, channel: 3, vector: X },   // 2: via S2 "乙"
        Atom { row: Some(2), at: 0, slot: 951, channel: 4, vector: X },       // 3: target S3
    ];
    let mut q_vec = ActiveDVec::default();
    q_vec.push(1, X);
    q_vec.push(2, X);
    let mut s_vecs = vec![ActiveDVec::default(); 4];
    s_vecs[1].push(3, X);
    s_vecs[2].push(4, X);
    let base_scores = [0.2; 4];
    let disputed = vec![false; 4];
    let empty_bank = consolidate::ConsolidatedBank::default();
    let mut stats = reread::Stats::default();

    let (_, rep_a, _) = explore::run_exploration_with_budget(
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        opening.as_ref(),
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms_a,
        &disputed,
        &model,
        &empty_bank,
        4,
        false,
        &mut stats,
    )?;
    assert!(
        rep_a.rounds.len() >= 2 && rep_a.falsified_edges_count >= 1,
        "conflict on strong root must NOT early-stop before weak root competes: {:?}",
        rep_a.rounds
    );
    assert!(
        rep_a.verified_paths.iter().any(|p| p.root_id == 1 && p.via_id == 2 && p.target_id == 3),
        "weak valid root (id=1) must win in Round 2 after strong root (id=0) was falsified: {:?}",
        rep_a.verified_paths
    );

    // Case B: 1-hop direct-hit failure on StrongRoot -> unlocks WeakRoot on the SAME relation_id!
    let mut d_direct = DualDynamicAttn::new();
    d_direct.m1.clear();
    d_direct.m2.clear();
    d_direct.m2_bwd.clear();
    d_direct.m1.insert((1, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]); // StrongRoot fails direct check
    d_direct.m1.insert((2, 3), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // WeakRoot succeeds direct check
    cycle.dual = Some(d_direct.clone());
    let model_direct = Model {
        ports: d_direct.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };
    let atoms_b = [
        Atom { row: None, at: 0, slot: 960, channel: 1, vector: X },         // 0: StrongRoot "甲"
        Atom { row: None, at: r_weak_at, slot: 950, channel: 2, vector: X }, // 1: WeakRoot "乙"
        Atom { row: Some(1), at: 0, slot: 950, channel: 3, vector: X },      // 2: target S2 "乙"
    ];
    let mut stats_b = reread::Stats::default();
    let (_, rep_b, _) = explore::run_exploration_with_budget(
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        opening.as_ref(),
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms_b,
        &disputed,
        &model_direct,
        &empty_bank,
        4,
        false,
        &mut stats_b,
    )?;
    assert!(
        rep_b.verified_paths.iter().any(|p| p.is_direct_hop && p.root_id == 1 && p.target_id == 2),
        "failed direct-hit on strong root must NOT block weak valid root on same target: rounds={:?} verified={:?}",
        rep_b.rounds,
        rep_b.verified_paths
    );
    Ok(())
}

#[test]
fn budget_pause_and_resumption_matches_continuous_run_bit_for_bit() -> Result<()> {
    // P1 #6: Running 2 rounds (BudgetReached) -> saving ExplorationState -> resuming 6 rounds
    // MUST match running 8 continuous rounds identically, with ZERO duplicate re-verification!
    let text = vec![
        "甲起。".to_string(),
        "乙承。".to_string(),
        "丙转。".to_string(),
        "戊起。".to_string(),
        "丁合。".to_string(),
        "庚终。".to_string(),
    ];
    let prompt = "根？";
    let read = BTreeMap::from([("续".to_string(), text.clone())]);
    let train = vec![["续".to_string(), prompt.to_string(), text[5].clone()]];
    let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
    let mut g = Graph::new(&reader, &text, prompt)?;
    let q_end = g.rows[0].iter().position(|t| t.text == "？").unwrap();
    g.rows[0][0].grounded.push((101, X));
    g.rows[0][q_end + 1].grounded.push((101, X));
    g.rows[0][0].grounded.push((104, Y));
    g.rows[3][q_end + 1].grounded.push((104, Y));
    g.rows[0][q_end + 1].grounded.push((201, X));
    g.rows[1][q_end + 1].grounded.push((201, X));
    g.rows[1][q_end + 1].grounded.push((202, X));
    g.rows[2][q_end + 1].grounded.push((202, X));
    g.rows[2][q_end + 1].grounded.push((203, X));
    g.rows[4][q_end + 1].grounded.push((203, X));
    g.rows[3][q_end + 1].grounded.push((204, Y));
    g.rows[4][q_end + 1].grounded.push((204, Y));
    g.rows[4][q_end + 1].grounded.push((205, Z));
    g.rows[5][q_end + 1].grounded.push((205, Z));

    let mut d = DualDynamicAttn::new();
    d.m1.clear();
    d.m2.clear();
    d.m2_bwd.clear();
    d.m1.insert((1, 2), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
    d.m1.insert((1, 5), [scale3(Y, 7.0), [0.; 3], [0.; 3]]);
    d.m2.insert((2, 3), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
    d.m2.insert((3, 4), [scale3(X, 20.0), [0.; 3], [0.; 3]]);
    d.m2.insert((4, 6), [scale3(X, 10.0), [0.; 3], [0.; 3]]);
    d.m2.insert((5, 7), [[0.; 3], scale3(Y, 6.0), [0.; 3]]);
    d.m2.insert((6, 8), [scale3(Z, 5.0), [0.; 3], [0.; 3]]);

    let mut cycle = reader.cycle.take().unwrap();
    cycle.dual = Some(d.clone());
    let model = Model {
        ports: d.with_relation_ports(),
        joint: None,
        strength: 1.,
        consolidated: consolidate::ConsolidatedBank::default(),
    };
    let atoms = [
        Atom { row: None, at: 0, slot: 100, channel: 1, vector: X },
        Atom { row: Some(0), at: 0, slot: 101, channel: 2, vector: X },
        Atom { row: Some(1), at: 0, slot: 102, channel: 3, vector: X },
        Atom { row: Some(2), at: 0, slot: 103, channel: 4, vector: X },
        Atom { row: Some(3), at: 0, slot: 104, channel: 5, vector: Y },
        Atom { row: Some(4), at: 0, slot: 105, channel: 6, vector: X },
        Atom { row: Some(4), at: 0, slot: 106, channel: 7, vector: Y },
        Atom { row: Some(5), at: 0, slot: 107, channel: 8, vector: Z },
    ];
    let mut q_vec = ActiveDVec::default();
    q_vec.push(1, X);
    let mut s_vecs = vec![ActiveDVec::default(); 6];
    s_vecs[0].push(2, X);
    s_vecs[1].push(3, X);
    s_vecs[2].push(4, X);
    s_vecs[3].push(5, Y);
    s_vecs[4].push(6, X);
    s_vecs[4].push(7, Y);
    s_vecs[5].push(8, Z);
    let base_scores = [0.20, 0.20, 0.20, 0.20, 0.10, 0.10];
    let disputed = vec![false; 6];
    let empty_bank = consolidate::ConsolidatedBank::default();

    // Continuous 8-round run
    let mut stats_full = reread::Stats::default();
    let (bits_full, rep_full, _) = explore::run_exploration_with_budget(
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        None,
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms,
        &disputed,
        &model,
        &empty_bank,
        8,
        false,
        &mut stats_full,
    )?;

    // Split run: 2 rounds -> pause & inspect -> resume 6 rounds!
    let mut stats_split = reread::Stats::default();
    let mut state = explore::start_exploration(&d, &g, &base_scores, &q_vec, &s_vecs, &atoms, &empty_bank);
    explore::resume_exploration(
        &mut state, &cycle, &reader, &text, prompt, &g, None, &base_scores, 2, &mut stats_split,
    )?;
    let (_, rep_mid, _) = explore::finalize_exploration(
        &state,
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms,
        &disputed,
        &model,
        false,
        &mut stats_split,
    )?;
    assert_eq!(rep_mid.termination, explore::TerminationReason::BudgetReached);
    assert_eq!(state.completed_rounds, 2);
    assert!(rep_mid.workbench.unfinished_competing_count > 0);
    let r12_verified: BTreeSet<usize> = rep_mid
        .verified_paths
        .iter()
        .flat_map(|p| p.relation_ids.iter().copied())
        .collect();

    explore::resume_exploration(
        &mut state, &cycle, &reader, &text, prompt, &g, None, &base_scores, 6, &mut stats_split,
    )?;
    let (bits_resumed, rep_resumed, _) = explore::finalize_exploration(
        &state,
        &cycle,
        &reader,
        &text,
        prompt,
        &g,
        &base_scores,
        &q_vec,
        &s_vecs,
        &base_scores,
        &atoms,
        &disputed,
        &model,
        false,
        &mut stats_split,
    )?;

    assert_eq!(bits_resumed, bits_full);
    assert_eq!(rep_resumed.termination, rep_full.termination);
    assert_eq!(rep_resumed.rounds.len(), rep_full.rounds.len());
    assert_eq!(rep_resumed.verified_paths.len(), rep_full.verified_paths.len());
    assert_eq!(rep_resumed.higher_relations.len(), rep_full.higher_relations.len());
    assert_eq!(rep_resumed.workbench.total_nodes, rep_full.workbench.total_nodes);
    assert_eq!(rep_resumed.workbench.max_tier, rep_full.workbench.max_tier);
    assert_eq!(rep_resumed.total_first_checks, rep_full.total_first_checks);
    assert_eq!(rep_resumed.total_relay_checks, rep_full.total_relay_checks);
    assert_eq!(rep_resumed.verification_checks, rep_full.verification_checks);
    assert_eq!(rep_resumed.recursive_descents.len(), rep_full.recursive_descents.len());
    // Zero re-entry of Round 1-2 verified relations in Rounds 3..N!
    for r in &rep_resumed.rounds[2..] {
        for &rid in &r.entered_relation_ids {
            assert!(
                !r12_verified.contains(&rid),
                "resumed Round {} re-entered already-verified relation {rid}!",
                r.round
            );
        }
    }
    Ok(())
}

#[test]
fn recursive_consolidated_memory_preserves_and_expands_deep_proof_tree() -> Result<()> {
    // P1 #7: Deep recursive knowledge (tier >= 4: A+B->C->E->G1 + H+I->G2 -> K) consolidates
    // across 2 independent passages keeping BOTH:
    //   1. Compressed fast-path interface (`common_axis`, independent dual target channels 6 & 7);
    //   2. Full expandable recursive proof tree (`ConsolidatedProofNode`, `max_proof_tier >= 4`,
    //      all original leaf channels intact, verified `SO(3)` descent);
    //   3. On Passage 3 (all intermediate prerequisites present): recalls hit (proof_tier >= 4)
    //      AND on-demand proof expansion passes (`checks > 0`);
    //   4. On Passage 4 (missing intermediate prerequisite M2 block C->D `(3, 4)`!): on-demand
    //      proof expansion catches the broken prerequisite and REJECTS false shortcut recall!
    let build_passage = |title: &str, words: [&str; 5]| -> Result<(
        Reader,
        Loop,
        Graph,
        DualDynamicAttn,
        Model,
        ActiveDVec,
        Vec<ActiveDVec>,
        [Atom; 7],
        Vec<String>,
    )> {
        let text: Vec<String> = words.iter().map(|s| (*s).to_string()).collect();
        let prompt = "根？";
        let read = BTreeMap::from([(title.to_string(), text.clone())]);
        let train = vec![[title.to_string(), prompt.to_string(), text[4].clone()]];
        let mut reader = Reader::learn(&read, &train, 31, false, None, 1, false, true, false, None)?;
        let mut g = Graph::new(&reader, &text, prompt)?;
        let q_end = g.rows[0].iter().position(|t| t.text == "？").unwrap();
        g.rows[0][0].grounded.push((101, X));
        g.rows[0][q_end + 1].grounded.push((101, X));
        g.rows[0][0].grounded.push((104, Y));
        g.rows[3][q_end + 1].grounded.push((104, Y));
        g.rows[0][q_end + 1].grounded.push((201, X));
        g.rows[1][q_end + 1].grounded.push((201, X));
        g.rows[1][q_end + 1].grounded.push((202, X));
        g.rows[2][q_end + 1].grounded.push((202, X));
        g.rows[2][q_end + 1].grounded.push((203, X));
        g.rows[4][q_end + 1].grounded.push((203, X));
        g.rows[3][q_end + 1].grounded.push((204, Y));
        g.rows[4][q_end + 1].grounded.push((204, Y));

        let mut d = DualDynamicAttn::new();
        d.m1.clear();
        d.m2.clear();
        d.m2_bwd.clear();
        d.m1.insert((1, 2), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d.m1.insert((1, 5), [scale3(Y, 7.0), [0.; 3], [0.; 3]]);
        d.m2.insert((2, 3), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d.m2.insert((3, 4), [scale3(X, 20.0), [0.; 3], [0.; 3]]);
        d.m2.insert((4, 6), [scale3(X, 10.0), [0.; 3], [0.; 3]]);
        d.m2.insert((5, 7), [[0.; 3], scale3(Y, 6.0), [0.; 3]]);
        let mut cycle = reader.cycle.take().unwrap();
        cycle.dual = Some(d.clone());
        let model = Model {
            ports: d.with_relation_ports(),
            joint: None,
            strength: 1.,
            consolidated: consolidate::ConsolidatedBank::default(),
        };
        let atoms = [
            Atom { row: None, at: 0, slot: 100, channel: 1, vector: X },
            Atom { row: Some(0), at: 0, slot: 101, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 102, channel: 3, vector: X },
            Atom { row: Some(2), at: 0, slot: 103, channel: 4, vector: X },
            Atom { row: Some(3), at: 0, slot: 104, channel: 5, vector: Y },
            Atom { row: Some(4), at: 0, slot: 105, channel: 6, vector: X },
            Atom { row: Some(4), at: 0, slot: 106, channel: 7, vector: Y },
        ];
        let mut q_vec = ActiveDVec::default();
        q_vec.push(1, X);
        let mut s_vecs = vec![ActiveDVec::default(); 5];
        s_vecs[0].push(2, X);
        s_vecs[1].push(3, X);
        s_vecs[2].push(4, X);
        s_vecs[3].push(5, Y);
        s_vecs[4].push(6, X);
        s_vecs[4].push(7, Y);
        Ok((reader, cycle, g, d, model, q_vec, s_vecs, atoms, text))
    };

    let base_scores = [0.20, 0.20, 0.20, 0.20, 0.10];
    let disputed = vec![false; 5];
    let empty_bank = consolidate::ConsolidatedBank::default();

    let (r1, c1, g1, _, m1, q1, s1, a1, t1) =
        build_passage("篇甲", ["风起。", "云涌。", "雨落。", "雷鸣。", "润土。"])?;
    let mut st1 = reread::Stats::default();
    let (_, rep1, _) = explore::run_exploration_with_budget(
        &c1, &r1, &t1, "根？", &g1, None, &base_scores, &q1, &s1, &base_scores, &a1, &disputed,
        &m1, &empty_bank, 8, false, &mut st1,
    )?;

    let (r2, c2, g2, _, m2, q2, s2, a2, t2) =
        build_passage("篇乙", ["春暖。", "冰融。", "溪涨。", "燕归。", "草青。"])?;
    let mut st2 = reread::Stats::default();
    let (_, rep2, _) = explore::run_exploration_with_budget(
        &c2, &r2, &t2, "根？", &g2, None, &base_scores, &q2, &s2, &base_scores, &a2, &disputed,
        &m2, &empty_bank, 8, false, &mut st2,
    )?;

    let mut witnesses = Vec::new();
    for (title, rep) in [("篇甲", &rep1), ("篇乙", &rep2)] {
        for hr in &rep.higher_relations {
            if let Some(w) =
                consolidate::LearningWitness::from_higher_with_workbench(title, hr, &rep.workbench.nodes)
            {
                witnesses.push(w);
            }
        }
    }
    let bank = consolidate::ConsolidatedBank::consolidate(&witnesses);
    assert_eq!(bank.len(), 1, "deep 4-tier recursive relation must consolidate across 2 passages");
    let entry = &bank.entries[0];
    assert!(
        entry.max_proof_tier >= 4,
        "consolidated entry must retain true recursion tier >= 4, got {}",
        entry.max_proof_tier
    );
    let tree = entry
        .proof_tree
        .as_ref()
        .expect("consolidated entry must store expandable recursive proof tree");
    let (desc_ok, max_d, leaf_n) = entry.expand_proof_descent();
    assert!(
        desc_ok && max_d >= 3 && leaf_n >= 6,
        "proof tree descent must verify deeply: ok={desc_ok} max_d={max_d} leaf_n={leaf_n}"
    );
    let leaf_chs: BTreeSet<usize> = tree.leaf_channels().into_iter().collect();
    for ch in [2, 3, 4, 5, 6, 7] {
        assert!(leaf_chs.contains(&ch), "proof tree must retain leaf channel {ch}: {leaf_chs:?}");
    }

    // Passage 3 (unseen, all intermediate M2 prerequisites intact): fast-path recall + deep verification pass!
    let (_, _, g3, d3, _, _, _, a3, _) =
        build_passage("篇丙", ["火起。", "水沸。", "汽升。", "盖动。", "壶响。"])?;
    let elig3: BTreeSet<usize> = (1..a3.len()).collect();
    let (hits3, checks3) = bank.recall_on_passage(&d3, &g3, &a3, &elig3);
    assert_eq!(hits3.len(), 1, "Passage 3 with intact prerequisites must recall consolidated hit");
    assert_eq!(hits3[0].proof_tier, entry.max_proof_tier);
    assert!(checks3 > 0);
    let (cond_ok, cond_checks) =
        entry.verify_proof_conditions_on_passage(&d3, &g3, &a3[0], &a3, &elig3);
    assert!(cond_ok && cond_checks > 0);

    // Passage 4: remove intermediate prerequisite `M2(3, 4)` (C -> D)!
    // On-demand proof expansion MUST detect the broken intermediate prerequisite and reject recall!
    let mut d4 = d3.clone();
    d4.m2.remove(&(3, 4));
    let (cond_broken, _) =
        entry.verify_proof_conditions_on_passage(&d4, &g3, &a3[0], &a3, &elig3);
    assert!(!cond_broken, "missing intermediate prerequisite C->D must fail proof expansion");
    let (hits4, _) = bank.recall_on_passage(&d4, &g3, &a3, &elig3);
    assert_eq!(
        hits4.len(),
        0,
        "deep consolidated shortcut MUST NOT recall when an intermediate proof condition is missing!"
    );
    Ok(())
}

#[test]
#[ignore = "freeze 3-way paired runs (assemble vs infer-relations vs directed-reread) + unseen material"]
fn frozen_directed_reread_audit() -> Result<()> {
    let seed: u64 = std::env::var("HC_SEED")
        .unwrap_or_else(|_| "31".into())
        .parse()?;
    let (mut r, read, train, _) = bridge_probe::trained_reader(seed)?;
    let before = HippocampusPrefix::capture(&r.memory);
    let new_read = lessons("new_read")?;
    let life = lessons("life/check_read")?;
    let primer_check_read = lessons("primer/check_read")?;
    let primer_check_qs = load("primer/check")?;
    let follow_read = lessons("primer/follow_read")?;
    let follow_qs = load("primer/follow")?;

    let infer_model = Model::fit(&r)?;
    let directed_model = Model::fit_directed(&r, &read, &train)?;
    let mut out = vec![];
    let mut timing_ms = BTreeMap::<&str, u128>::new();
    let train_qs: Table<2> = train
        .iter()
        .map(|row| [row[0].clone(), row[1].clone()])
        .collect();

    for (set, texts, qs) in [
        ("train", &read, train_qs),
        ("review", &read, load("review")?),
        ("transfer", &new_read, load("transfer")?),
        ("swap", &life, load("life/check")?),
        ("primer_retest", &primer_check_read, primer_check_qs),
        ("unseen_follow", &follow_read, follow_qs),
    ] {
        // 1. Original assembly (--assemble)
        r.assemble = true;
        r.directed_reread = false;
        r.inference = None;
        let t0 = std::time::Instant::now();
        let orig = answer_all(&r, texts, &qs)?;
        *timing_ms.entry("assemble").or_insert(0) += t0.elapsed().as_millis();

        // 2. Current joint reread (--infer-relations)
        r.directed_reread = false;
        r.inference = Some(Model {
            ports: infer_model.ports.clone(),
            joint: infer_model.joint.clone(),
            strength: 1.,
            consolidated: consolidate::ConsolidatedBank::default(),
        });
        let t1 = std::time::Instant::now();
        let joint = answer_all(&r, texts, &qs)?;
        *timing_ms.entry("infer").or_insert(0) += t1.elapsed().as_millis();

        // 3. Matrix-directed reread & multi-round exploration (--directed-reread)
        r.directed_reread = true;
        r.inference = Some(Model {
            ports: directed_model.ports.clone(),
            joint: directed_model.joint.clone(),
            strength: 1.,
            consolidated: directed_model.consolidated.clone(),
        });
        let t2 = std::time::Instant::now();
        let directed = answer_all(&r, texts, &qs)?;
        *timing_ms.entry("directed").or_insert(0) += t2.elapsed().as_millis();

        for ((([title, q], a_orig), a_joint), a_dir) in
            qs.iter().zip(orig).zip(joint).zip(directed)
        {
            out.push(json!({
                "set": set,
                "title": title,
                "q": q,
                "sentences": texts[title],
                "assemble": a_orig.answer,
                "infer": a_joint.answer,
                "directed": a_dir.answer,
                "infer_trace": a_joint.route,
                "directed_trace": a_dir.route,
            }));
        }
    }

    before.verify(&r.memory)?;
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../outputs/directed_reread_audit");
    std::fs::create_dir_all(&folder)?;
    std::fs::write(
        folder.join(format!("{seed}.json")),
        serde_json::to_vec(&json!({
            "seed": seed,
            "timing_ms": timing_ms,
            "records": out,
        }))?,
    )?;
    Ok(())
}


/// Strictly static, fixed-weight isolation probes (B36–B40 & R1–R7).
/// Every fixture inside this module is constructed from an empty `SlimHippocampus`,
/// empty literal `Field`/`Encoder`/`Loop`, `blocks::Opening::empty_static()`, and explicit
/// hand-specified frozen `DualDynamicAttn` / `QkRoom3x6` matrices — zero corpus ingestion,
/// zero parameter updates, zero optimization calls.
mod no_learn_probes {
    mod m4;
    use super::*;
    use crate::hippocampus::SlimHippocampus;

    const ID3: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    const ROT_Y_TO_X: Matrix = [[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]];

    fn empty_field() -> Field {
        Field {
            independent: Some(independent::Projections::default()),
            kind: Continuation::Sentence(String::new()),
            index: BTreeMap::new(),
            weights: Vec::new(),
            key_bias: [0.; 3],
            local: [0.; 3],
            transport: [[0.; 3]; 3],
            probe: None,
            blocks: vec![vec![]],
        }
    }

    fn empty_dual() -> DualDynamicAttn {
        let mut d = DualDynamicAttn::new();
        d.m1.clear();
        d.m2.clear();
        d.m2_bwd.clear();
        d
    }

    fn static_qk_room(label: &str, words: &[(&str, Vector)]) -> chunks::QkRoom3x6 {
        let mut room = chunks::QkRoom3x6::new(label, 0);
        room.q = [
            [1., 0., 0., 0., 0., 0.],
            [0., 1., 0., 0., 0., 0.],
            [0., 0., 1., 0., 0., 0.],
        ];
        room.k = room.q;
        for &(w, v) in words {
            room.words
                .insert(w.to_owned(), [v[0], v[1], v[2], 0., 0., 0.]);
        }
        room
    }

    fn static_fixture(
        lines: &[&str],
        prompt: &str,
        confirmed_blocks: &[&str],
        dual: &DualDynamicAttn,
        opening: Option<&blocks::Opening>,
        atoms: &[Atom],
        ground_atoms: bool,
    ) -> Result<(
        Vec<String>,
        Reader,
        Loop,
        Graph,
        usize,
        Model,
        ActiveDVec,
        Vec<ActiveDVec>,
    )> {
        let text: Vec<String> = lines.iter().map(|s| (*s).to_owned()).collect();
        let mut memory =
            SlimHippocampus::from_blocks(std::iter::empty::<&str>(), 0, None, None);
        for &b in confirmed_blocks {
            memory.lexicon.confirm_block(b);
        }
        let encoder = Encoder {
            book: None,
            memory: None,
            vocab: Default::default(),
            contexts: Default::default(),
            referents: Default::default(),
            singletons: Default::default(),
            prior: Default::default(),
            inferred: Default::default(),
            seed: 0,
            frozen: Vec::new(),
            relay: false,
        };
        let reader = Reader {
            assemble: false,
            directed_reread: true,
            inference: None,
            silent: None,
            student: None,
            primer: None,
            memory,
            encoder,
            switch: empty_field(),
            cycle: None,
            course: None,
            verbose: false,
            reread: false,
            cross: true,
        };
        let loop_ctx = Loop {
            guards: Vec::new(),
            feedback: false,
            detail: None,
            abstract_bank: chunks::AbstractRelationBank::default(),
            dual: Some(dual.clone()),
            upper: empty_field(),
            middle: None,
            before: None,
        };
        let mut g = Graph::with_view(&reader, &text, prompt, opening)?;
        let q_end = g.rows[0]
            .iter()
            .position(|t| t.text == "？")
            .expect("prompt must contain ？");
        if ground_atoms {
            for a in atoms {
                match a.row {
                    None => g.rows[0][a.at].grounded.push((a.slot, a.vector)),
                    Some(r) => g.rows[r][q_end + 1 + a.at]
                        .grounded
                        .push((a.slot, a.vector)),
                }
            }
        }
        let mut q_vec = ActiveDVec::default();
        let mut s_vecs = vec![ActiveDVec::default(); text.len()];
        for a in atoms {
            match a.row {
                None => q_vec.push(a.channel, a.vector),
                Some(r) => s_vecs[r].push(a.channel, a.vector),
            }
        }
        let model = Model {
            ports: dual.with_relation_ports(),
            joint: None,
            strength: 1.0,
            consolidated: consolidate::ConsolidatedBank::default(),
        };
        Ok((text, reader, loop_ctx, g, q_end, model, q_vec, s_vecs))
    }

    fn evidence_key(
        ev: &reread::Evidence,
    ) -> Vec<(Option<usize>, usize, usize, usize, usize, usize, [u64; 3])> {
        ev.newly_uncovered_atoms()
            .into_iter()
            .map(|(r, s, e, sl, ord, ch, v)| (r, s, e, sl, ord, ch, v.map(f64::to_bits)))
            .collect()
    }

    fn dvec_key(v: &ActiveDVec) -> (usize, Vec<[u64; 3]>, BTreeMap<usize, Vec<[u64; 3]>>) {
        (
            v.max_channel,
            v.lex_seq.iter().map(|x| x.map(f64::to_bits)).collect(),
            v.channels
                .iter()
                .map(|(&c, xs)| (c, xs.iter().map(|x| x.map(f64::to_bits)).collect()))
                .collect(),
        )
    }

    fn assert_exploration_state_eq(
        a: &explore::ExplorationState,
        b: &explore::ExplorationState,
    ) {
        assert_eq!(serde_json::to_value(&a.wb.nodes).unwrap(), serde_json::to_value(&b.wb.nodes).unwrap(), "wb.nodes");
        assert_eq!(a.wb.subgoals.len(), b.wb.subgoals.len(), "wb.subgoals.len");
        for (sa, sb) in a.wb.subgoals.iter().zip(&b.wb.subgoals) {
            assert_eq!(serde_json::to_value(sa).unwrap(), serde_json::to_value(sb).unwrap(), "wb.subgoal");
            assert_eq!(sa.tried_triggers, sb.tried_triggers, "subgoal.tried_triggers");
            assert_eq!(sa.waiting_edge, sb.waiting_edge, "subgoal.waiting_edge");
            assert_eq!(sa.active_probe_attempts, sb.active_probe_attempts, "subgoal.active_probe_attempts");
        }
        assert_eq!(
            serde_json::to_value(a.wb.snapshot(a.suspended_edges.len())).unwrap(),
            serde_json::to_value(b.wb.snapshot(b.suspended_edges.len())).unwrap(),
            "wb.snapshot"
        );
        assert_eq!(dvec_key(&a.q_work), dvec_key(&b.q_work), "q_work");
        assert_eq!(a.ss_work.len(), b.ss_work.len(), "ss_work.len");
        for (i, (va, vb)) in a.ss_work.iter().zip(&b.ss_work).enumerate() {
            assert_eq!(dvec_key(va), dvec_key(vb), "ss_work[{i}]");
        }
        assert_eq!(a.verified_ids, b.verified_ids, "verified_ids");
        assert_eq!(a.falsified_edges, b.falsified_edges, "falsified_edges");
        assert_eq!(a.suspended_edges, b.suspended_edges, "suspended_edges");
        assert_eq!(a.duplicate_edges, b.duplicate_edges, "duplicate_edges");
        assert_eq!(a.duplicate_edge_origins, b.duplicate_edge_origins, "duplicate_edge_origins");
        assert_eq!(a.evaluated_edges, b.evaluated_edges, "evaluated_edges");
        assert_eq!(a.tried_direct_edges, b.tried_direct_edges, "tried_direct_edges");
        assert_eq!(a.conflict_rows, b.conflict_rows, "conflict_rows");
        assert_eq!(a.conflicted_bindings, b.conflicted_bindings, "conflicted_bindings");
        assert!(a.pruning_state_eq(b), "pruning_state_eq");
        assert_eq!(serde_json::to_value(&a.verified_paths).unwrap(), serde_json::to_value(&b.verified_paths).unwrap(), "verified_paths");
        assert_eq!(a.verified_sigs, b.verified_sigs, "verified_sigs");
        assert_eq!(a.verified_sig_origins, b.verified_sig_origins, "verified_sig_origins");
        assert_eq!(serde_json::to_value(&a.higher_relations).unwrap(), serde_json::to_value(&b.higher_relations).unwrap(), "higher_relations");
        assert_eq!(a.higher_candidates_count, b.higher_candidates_count, "higher_candidates_count");
        assert_eq!(evidence_key(&a.combined_evidence), evidence_key(&b.combined_evidence), "combined_evidence");
        assert_eq!(evidence_key(&a.r1_evidence), evidence_key(&b.r1_evidence), "r1_evidence");
        assert_eq!(evidence_key(&a.all_split_evidence), evidence_key(&b.all_split_evidence), "all_split_evidence");
        assert_eq!(a.r1_verified_count, b.r1_verified_count, "r1_verified_count");
        assert_eq!(a.r1_visited_rows, b.r1_visited_rows, "r1_visited_rows");
        assert_eq!(a.r1_conflict_rows, b.r1_conflict_rows, "r1_conflict_rows");
        assert!(a.wb.internal_indices_eq(&b.wb), "wb private dedup indices");
        assert_eq!(serde_json::to_value(&a.consolidated_hits).unwrap(), serde_json::to_value(&b.consolidated_hits).unwrap(), "consolidated_hits");
        assert_eq!(a.recall_cursor, b.recall_cursor, "recall_cursor");
        assert_eq!(a.recall_budget_exhausted, b.recall_budget_exhausted, "recall_budget_exhausted");
        assert_eq!(a.incomplete_recall_entry_ids, b.incomplete_recall_entry_ids, "incomplete_recall_entry_ids");
        assert_eq!(a.recall_budget_exhausted, b.recall_budget_exhausted, "recall_budget_exhausted");
        assert_eq!(a.incomplete_recall_entry_ids, b.incomplete_recall_entry_ids, "incomplete_recall_entry_ids");
        assert_eq!(a.consolidation_recall_checks, b.consolidation_recall_checks, "consolidation_recall_checks");
        assert_eq!(a.estimated_lower_pairings_bypassed, b.estimated_lower_pairings_bypassed, "estimated_lower_pairings_bypassed");
        assert_eq!(serde_json::to_value(&a.rounds).unwrap(), serde_json::to_value(&b.rounds).unwrap(), "rounds");
        assert_eq!(a.completed_rounds, b.completed_rounds, "completed_rounds");
        assert_eq!(a.first_visited_room, b.first_visited_room, "first_visited_room");
        assert_eq!(a.first_visited_position, b.first_visited_position, "first_visited_position");
        assert_eq!(a.physical_qk_reads_total, b.physical_qk_reads_total, "physical_qk_reads_total");
        assert_eq!(a.physical_visits_total, b.physical_visits_total, "physical_visits_total");
        assert_eq!(a.total_first_checks, b.total_first_checks, "total_first_checks");
        assert_eq!(a.total_relay_checks, b.total_relay_checks, "total_relay_checks");
        assert_eq!(a.total_verification_checks, b.total_verification_checks, "total_verification_checks");
        assert_eq!(
            a.total_verification_forward_checks_upper_bound,
            b.total_verification_forward_checks_upper_bound,
            "total_verification_forward_checks_upper_bound"
        );
        assert_eq!(a.higher_reused_total, b.higher_reused_total, "higher_reused_total");
        assert_eq!(a.material_only_count, b.material_only_count, "material_only_count");
        assert_eq!(a.termination, b.termination, "termination");
    }

    fn assert_check_accounting(rep: &explore::ExplorationReport) {
        let sum = rep.consolidation_recall_checks
            + rep.total_first_checks
            + rep.total_relay_checks
            + rep.verification_checks
            + rep.report_descent_checks;
        assert_eq!(rep.total_actual_checks, sum, "total_actual_checks must include every check bucket");
        let desc_sum: usize = rep.recursive_descents.iter().map(|t| t.reverification_checks).sum();
        assert_eq!(rep.report_descent_checks, desc_sum, "report_descent_checks mismatch");
    }

    fn assert_no_verified_reentry(rep: &explore::ExplorationReport) {
        let mut seen = BTreeSet::new();
        for r in &rep.rounds {
            for id in &r.entered_relation_ids {
                assert!(!seen.contains(id), "verified relation {id} re-entered round {}", r.round);
            }
            for vp in &rep.verified_paths {
                if vp.round == r.round {
                    seen.extend(vp.relation_ids.iter().copied());
                }
            }
        }
    }

    fn attach_4tier_bindings(g: &mut Graph, q_end: usize, root_at: usize) {
        // Shared room bindings on R->A, R->H, A->B, B->D, D->F, H->I (distinct from leaf slots).
        g.rows[0][root_at].grounded.push((10_201, X));
        g.rows[0][q_end + 1].grounded.push((10_201, X));
        g.rows[0][root_at].grounded.push((10_202, Y));
        g.rows[3][q_end + 1].grounded.push((10_202, Y));
        g.rows[0][q_end + 1].grounded.push((10_203, X));
        g.rows[1][q_end + 1].grounded.push((10_203, X));
        g.rows[1][q_end + 1].grounded.push((10_204, X));
        g.rows[2][q_end + 1].grounded.push((10_204, X));
        g.rows[2][q_end + 1].grounded.push((10_205, X));
        g.rows[4][q_end + 1].grounded.push((10_205, X));
        g.rows[3][q_end + 1].grounded.push((10_206, Y));
        g.rows[4][q_end + 1].grounded.push((10_206, Y));
    }

    fn build_static_4tier_passage(
        lines: &[&str; 5],
    ) -> Result<(
        Vec<String>,
        Reader,
        Loop,
        Graph,
        DualDynamicAttn,
        Model,
        ActiveDVec,
        Vec<ActiveDVec>,
        Vec<Atom>,
    )> {
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 8.0), [0.; 3], [0.; 3]]); // R -> A
        d.m1.insert((1, 5), [scale3(Y, 7.0), [0.; 3], [0.; 3]]); // R -> H
        d.m2.insert((2, 3), [scale3(X, 8.0), [0.; 3], [0.; 3]]); // A -> B
        d.m2.insert((3, 4), [scale3(X, 10.0), [0.; 3], [0.; 3]]); // C -> D
        d.m2.insert((4, 6), [scale3(X, 10.0), [0.; 3], [0.; 3]]); // E -> F (G1)
        d.m2.insert((5, 7), [[0.; 3], scale3(Y, 6.0), [0.; 3]]); // H -> I (G2)
        let atoms = vec![
            Atom { row: None, at: 0, slot: 10_100, channel: 1, vector: X },    // 0: R
            Atom { row: Some(0), at: 0, slot: 10_101, channel: 2, vector: X }, // 1: A
            Atom { row: Some(1), at: 0, slot: 10_102, channel: 3, vector: X }, // 2: B
            Atom { row: Some(2), at: 0, slot: 10_103, channel: 4, vector: X }, // 3: D
            Atom { row: Some(3), at: 0, slot: 10_104, channel: 5, vector: Y }, // 4: H
            Atom { row: Some(4), at: 0, slot: 10_105, channel: 6, vector: X }, // 5: F (G1)
            Atom { row: Some(4), at: 0, slot: 10_106, channel: 7, vector: Y }, // 6: I (G2)
        ];
        let (text, reader, cycle, mut g, q_end, model, q_vec, s_vecs) =
            static_fixture(lines, "根？", &[], &d, None, &atoms, true)?;
        attach_4tier_bindings(&mut g, q_end, 0);
        Ok((text, reader, cycle, g, d, model, q_vec, s_vecs, atoms))
    }

    #[test]
    fn no_learn_probe_b36_nonempty_wrong_initial_revised_by_3round_recursion_and_ablated() -> Result<()> {
        let lines = ["甲误。", "丙起。", "丁承。", "戊转。", "乙对。", "旁杂。"];
        let prompt = "根？";
        let pv_slot = 10_500;
        let mut opening = blocks::Opening::empty_static();
        opening.meta.insert(
            pv_slot,
            blocks::RoomInfo {
                slot: pv_slot,
                label: "PV#0".into(),
                dim: "conflict".into(),
                members: vec!["丙".into(), "甲".into()],
            },
        );
        opening.qk_rooms.push((
            pv_slot,
            static_qk_room("PV#0", &[("丙", X), ("甲", scale3(X, -1.0))]),
        ));

        let mut d = empty_dual();
        // Keep weights modest so real `forward_passage` yields a clean wrong non-empty initial
        // decision `[true, false, false, false, false, false]` (only 甲 > 0.5).
        d.m1.insert((1, 2), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // R -> 丙
        d.m2_bwd.insert((2, 6), [scale3(X, 1.2), [0.; 3], [0.; 3]]); // 丙 -> 甲 (conflicts in PV#0!)
        d.m2.insert((2, 3), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 丙 -> 丁 (Round 1 -> C)
        d.m2.insert((3, 4), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // C -> 戊 (Round 2 -> E, middle premise D)
        d.m2.insert((4, 5), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // E -> 乙 (Round 3 -> F)
        let d_frozen = d.clone();

        let atoms = [
            Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },    // 0: 根
            Atom { row: Some(1), at: 0, slot: 10_002, channel: 2, vector: X }, // 1: 丙
            Atom { row: Some(2), at: 0, slot: 10_003, channel: 3, vector: X }, // 2: 丁
            Atom { row: Some(3), at: 0, slot: 10_004, channel: 4, vector: X }, // 3: 戊 (D)
            Atom { row: Some(4), at: 0, slot: 10_005, channel: 5, vector: X }, // 4: 乙
            Atom { row: Some(0), at: 0, slot: pv_slot, channel: 6, vector: X }, // 5: 甲
        ];
        let (text, reader, cycle, mut g, q_end, mut model, q_vec, s_vecs) =
            static_fixture(&lines, prompt, &[], &d, Some(&opening), &atoms, true)?;
        g.rows[0][0].grounded.push((10_201, X));
        g.rows[1][q_end + 1].grounded.push((10_201, X));
        g.rows[1][q_end + 1].grounded.push((pv_slot, X));
        g.rows[1][q_end + 1].grounded.push((10_202, X));
        g.rows[2][q_end + 1].grounded.push((10_202, X));
        g.rows[2][q_end + 1].grounded.push((10_203, X));
        g.rows[3][q_end + 1].grounded.push((10_203, X));
        g.rows[3][q_end + 1].grounded.push((10_204, X));
        g.rows[4][q_end + 1].grounded.push((10_204, X));
        // Fixed read-only port lifting verified 乙 message channel (2 * 5 + 1 = 11).
        model
            .ports
            .m1
            .insert((2, 11), [scale3(X, 25.0), [0.; 3], [0.; 3]]);

        let base_scores = [0.65, 0.10, 0.10, 0.10, 0.25, 0.45];
        let before_scores = d.forward_passage(&base_scores, &q_vec, &s_vecs).3;
        assert_eq!(
            before_scores.iter().map(|&v| v > 0.5).collect::<Vec<_>>(),
            vec![true, false, false, false, false, false],
            "initial forward_passage must select only wrong non-empty 甲: {before_scores:?}"
        );
        let disputed = vec![false; 6];
        let bank = consolidate::ConsolidatedBank::default();
        let mut stats = reread::Stats::default();
        let (accepted, rep, _) = explore::run_exploration_with_budget(
            &cycle,
            &reader,
            &text,
            prompt,
            &g,
            Some(&opening),
            &base_scores,
            &q_vec,
            &s_vecs,
            &before_scores,
            &atoms,
            &disputed,
            &model,
            &bank,
            8,
            false,
            &mut stats,
        )?;
        assert!(
            d.m1 == d_frozen.m1 && d.m2 == d_frozen.m2 && d.m2_bwd == d_frozen.m2_bwd,
            "frozen weights must never mutate"
        );
        assert!(
            rep.verified_paths
                .iter()
                .any(|p| p.round >= 3 && p.target.row == Some(4)),
            "乙 must be derived via >= 3-round recursion: {:?}",
            rep.verified_paths
        );
        assert!(rep.workbench.max_tier >= 3 && rep.falsified_edges_count >= 1);
        assert!(rep.report_descent_checks > 0);
        assert_check_accounting(&rep);
        assert_no_verified_reentry(&rep);
        assert_eq!(
            accepted,
            vec![false, false, false, false, true, false],
            "wrong non-empty initial 甲 must revise to 乙 after Round-3 verified derivation: half={:?} after={:?}",
            rep.half,
            rep.after
        );

        // Ablation 1: remove middle premise D (`M2(3, 4)`) -> 乙 is never reached or selected!
        let mut d_abl = d.clone();
        d_abl.m2.remove(&(3, 4));
        let mut cycle_abl = cycle;
        cycle_abl.dual = Some(d_abl.clone());
        let mut model_abl = Model {
            ports: d_abl.with_relation_ports(),
            joint: None,
            strength: 1.0,
            consolidated: consolidate::ConsolidatedBank::default(),
        };
        model_abl
            .ports
            .m1
            .insert((2, 11), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
        let mut stats_abl = reread::Stats::default();
        let before_abl = d_abl.forward_passage(&base_scores, &q_vec, &s_vecs).3;
        let (acc_abl, rep_abl, _) = explore::run_exploration_with_budget(
            &cycle_abl,
            &reader,
            &text,
            prompt,
            &g,
            Some(&opening),
            &base_scores,
            &q_vec,
            &s_vecs,
            &before_abl,
            &atoms,
            &disputed,
            &model_abl,
            &bank,
            8,
            false,
            &mut stats_abl,
        )?;
        assert!(
            rep_abl.verified_paths.iter().all(|p| p.target.row != Some(4)),
            "ablating middle premise D must prevent deriving 乙"
        );
        assert!(!acc_abl[4], "ablating middle premise D must keep 乙 unselected");

        // Ablation 2: query-side split scopes ONLY to rows sharing the split slot; unrelated
        // high-score background row 5 cannot substitute or flip!
        g.rows[4][q_end + 1].grounded.push((10_777, X));
        let mut ev_q = reread::Evidence::default();
        ev_q.push_static_for_test(None, 0, 3, 10_777, 0, 99, X);
        let b_q = [0.20, 0.20, 0.20, 0.20, 0.40, 0.40];
        let h_q = [0.20, 0.20, 0.20, 0.20, 0.55, 0.65];
        let a_q = [0.20, 0.20, 0.20, 0.20, 0.75, 0.90];
        let (acc_scoped, af_s, vf_s) = explore::selective_accept_scoped(
            &b_q,
            &h_q,
            &a_q,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &ev_q,
            Some(&g),
        );
        assert!(acc_scoped[4] && af_s == 1, "slot-bound row 4 should accept: {acc_scoped:?}");
        assert!(!acc_scoped[5] && vf_s == 1, "unrelated high-score row 5 must be vetoed: {acc_scoped:?}");
        let (acc_nograph, _, vf_ng) = explore::selective_accept_scoped(
            &b_q,
            &h_q,
            &a_q,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &ev_q,
            None,
        );
        assert!(!acc_nograph[4] && !acc_nograph[5] && vf_ng == 2);

        // Ablation 3 (Turn-11 #1 adversarial repro): weak detour `根 -> 旁 -> 甲` with Hop-1
        // `pv_root_via_antipodal` OR unverified Hop-2 `pv_via_target_antipodal` OR both (even
        // when `根 <-> 旁` shares a room!) MUST NOT delete independently supported `甲`!
        let run_detour = |root_via_pv: bool, via_target_pv: bool, root_via_shared: bool| -> Result<Vec<bool>> {
            let mut op = blocks::Opening::empty_static();
            if root_via_pv {
                let s = 10_510;
                op.meta.insert(s, blocks::RoomInfo { slot: s, label: "PV#1".into(), dim: "c".into(), members: vec!["根".into(), "旁".into()] });
                op.qk_rooms.push((s, static_qk_room("PV#1", &[("根", X), ("旁", scale3(X, -1.0))])));
            }
            if via_target_pv {
                let s = 10_520;
                op.meta.insert(s, blocks::RoomInfo { slot: s, label: "PV#2".into(), dim: "c".into(), members: vec!["旁".into(), "甲".into()] });
                op.qk_rooms.push((s, static_qk_room("PV#2", &[("旁", X), ("甲", scale3(X, -1.0))])));
            }
            let mut dd = empty_dual();
            dd.m1.insert((1, 2), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 根 -> 丙
            dd.m2.insert((2, 3), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 丙 -> 丁
            dd.m2.insert((3, 4), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 丁 -> 戊
            dd.m2.insert((4, 5), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 戊 -> 乙
            dd.m1.insert((1, 8), [scale3(X, 0.1), [0.; 3], [0.; 3]]); // weak detour 根 -> 旁
            dd.m2_bwd.insert((8, 6), [scale3(X, 0.1), [0.; 3], [0.; 3]]); // weak detour 旁 -> 甲
            let ats = [
                Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },
                Atom { row: Some(1), at: 0, slot: 10_002, channel: 2, vector: X },
                Atom { row: Some(2), at: 0, slot: 10_003, channel: 3, vector: X },
                Atom { row: Some(3), at: 0, slot: 10_004, channel: 4, vector: X },
                Atom { row: Some(4), at: 0, slot: 10_005, channel: 5, vector: X },
                Atom { row: Some(0), at: 0, slot: 10_520, channel: 6, vector: X }, // 甲
                Atom { row: Some(6), at: 0, slot: 10_510, channel: 8, vector: X }, // 旁
            ];
            let lns = ["甲误。", "丙起。", "丁承。", "戊转。", "乙对。", "杂句。", "旁支。"];
            let (tx, rd, cy, mut gg, qe, mut mm, qv, sv) =
                static_fixture(&lns, "根？", &[], &dd, Some(&op), &ats, true)?;
            gg.rows[0][0].grounded.push((10_201, X));
            gg.rows[1][qe + 1].grounded.push((10_201, X));
            gg.rows[1][qe + 1].grounded.push((10_202, X));
            gg.rows[2][qe + 1].grounded.push((10_202, X));
            gg.rows[2][qe + 1].grounded.push((10_203, X));
            gg.rows[3][qe + 1].grounded.push((10_203, X));
            gg.rows[3][qe + 1].grounded.push((10_204, X));
            gg.rows[4][qe + 1].grounded.push((10_204, X));
            if root_via_pv {
                gg.rows[0][0].grounded.push((10_510, X));
            }
            if via_target_pv {
                gg.rows[6][qe + 1].grounded.push((10_520, X));
            }
            if root_via_shared {
                gg.rows[0][0].grounded.push((10_299, X));
                gg.rows[6][qe + 1].grounded.push((10_299, X));
            }
            mm.ports.m1.insert((2, 11), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
            let bs = [0.65, 0.10, 0.10, 0.10, 0.25, 0.45, 0.10];
            let bef = dd.forward_passage(&bs, &qv, &sv).3;
            let mut st = reread::Stats::default();
            let (acc, rep_d, _) = explore::run_exploration_with_budget(
                &cy, &rd, &tx, "根？", &gg, Some(&op), &bs, &qv, &sv, &bef, &ats,
                &[false; 7], &mm, &bank, 8, false, &mut st,
            )?;
            if root_via_pv || via_target_pv {
                assert!(rep_d.falsified_edges_count >= 1);
            }
            Ok(acc)
        };
        let acc_no_pv = run_detour(false, false, false)?;
        let acc_hop1_pv = run_detour(true, false, false)?;
        let acc_unver_hop2_pv = run_detour(false, true, false)?;
        let acc_both_pv = run_detour(true, true, true)?;
        assert_eq!(acc_no_pv, vec![true, false, false, false, true, false, false]);
        assert_eq!(acc_hop1_pv, acc_no_pv, "RootVia conflict on weak detour must NOT delete 甲");
        assert_eq!(acc_unver_hop2_pv, acc_no_pv, "ViaTarget conflict from unverified 旁 must NOT delete 甲");
        assert_eq!(acc_both_pv, acc_no_pv, "RootVia conflict must override ViaTarget even when bound_slots checks target_slot first");

        // Ablation 4 (Turn-12 #1 adversarial repro): secondary-token conflict on `"甲误。"` (`at=1`, `"误"`)
        // must NEVER drop row 0 (`甲`, `at=0`) — neither via raw shared slot `10_299` on `根/旁` nor
        // when `根 -> 旁` IS verified via `DirectedQkRoom` while `甲 (at=0)` remains unrefuted!
        let run_scoped_detour =
            |include_jia_atom: bool, verified_root_via_qk: bool, m1_supports_jia: bool, conflict_on_jia: bool|
             -> Result<Vec<bool>> {
                let mut op = blocks::Opening::empty_static();
                if verified_root_via_qk {
                    let s = 10_510;
                    op.meta.insert(s, blocks::RoomInfo { slot: s, label: "P#RV".into(), dim: "r".into(), members: vec!["根".into(), "旁".into()] });
                    op.qk_rooms.push((s, static_qk_room("P#RV", &[("根", X), ("旁", X)])));
                }
                let pv_slot_wu = 10_520;
                let pv_slot_jia = 10_521;
                let (pv_s, pv_word) = if conflict_on_jia { (pv_slot_jia, "甲") } else { (pv_slot_wu, "误") };
                op.meta.insert(pv_s, blocks::RoomInfo { slot: pv_s, label: "PV#2".into(), dim: "c".into(), members: vec!["旁".into(), pv_word.into()] });
                op.qk_rooms.push((pv_s, static_qk_room("PV#2", &[("旁", X), (pv_word, scale3(X, -1.0))])));
                let mut dd = empty_dual();
                dd.m1.insert((1, 2), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 根 -> 丙
                dd.m2.insert((2, 3), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 丙 -> 丁
                dd.m2.insert((3, 4), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 丁 -> 戊
                dd.m2.insert((4, 5), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // 戊 -> 乙
                dd.m1.insert((1, 8), [scale3(X, 0.1), [0.; 3], [0.; 3]]); // weak detour 根 -> 旁
                let conflict_ch = if conflict_on_jia { 9 } else { 6 };
                dd.m2_bwd.insert((8, conflict_ch), [scale3(X, 0.1), [0.; 3], [0.; 3]]);
                if m1_supports_jia {
                    dd.m1.insert((1, 9), [scale3(X, 10.0), [0.; 3], [0.; 3]]); // 根 -> 甲 lifts row 0 > 0.5
                }
                let mut ats = vec![
                    Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },
                    Atom { row: Some(1), at: 0, slot: 10_002, channel: 2, vector: X },
                    Atom { row: Some(2), at: 0, slot: 10_003, channel: 3, vector: X },
                    Atom { row: Some(3), at: 0, slot: 10_004, channel: 4, vector: X },
                    Atom { row: Some(4), at: 0, slot: 10_005, channel: 5, vector: X },
                    Atom { row: Some(0), at: 1, slot: pv_slot_wu, channel: 6, vector: X }, // 误 (at=1)
                    Atom { row: Some(6), at: 0, slot: 10_510, channel: 8, vector: X },     // 旁
                ];
                if include_jia_atom {
                    ats.push(Atom { row: Some(0), at: 0, slot: pv_slot_jia, channel: 9, vector: X }); // 甲 (at=0)
                }
                let lns = ["甲误。", "丙起。", "丁承。", "戊转。", "乙对。", "杂句。", "旁支。"];
                let (tx, rd, cy, mut gg, qe, mut mm, qv, sv) =
                    static_fixture(&lns, "根？", &[], &dd, Some(&op), &ats, true)?;
                gg.rows[0][0].grounded.push((10_201, X));
                gg.rows[1][qe + 1].grounded.push((10_201, X));
                gg.rows[1][qe + 1].grounded.push((10_202, X));
                gg.rows[2][qe + 1].grounded.push((10_202, X));
                gg.rows[2][qe + 1].grounded.push((10_203, X));
                gg.rows[3][qe + 1].grounded.push((10_203, X));
                gg.rows[3][qe + 1].grounded.push((10_204, X));
                gg.rows[4][qe + 1].grounded.push((10_204, X));
                // Raw shared slot 10_299 between 根 and 旁 (Turn-12 #1 trigger).
                gg.rows[0][0].grounded.push((10_299, X));
                gg.rows[6][qe + 1].grounded.push((10_299, X));
                gg.rows[6][qe + 1].grounded.push((pv_s, X));
                if verified_root_via_qk {
                    gg.rows[0][0].grounded.push((10_510, X));
                }
                mm.ports.m1.insert((2, 11), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
                let b0 = if m1_supports_jia { 0.20 } else { 0.65 };
                let bs = [b0, 0.10, 0.10, 0.10, 0.25, 0.45, 0.10];
                let bef = dd.forward_passage(&bs, &qv, &sv).3;
                assert!(bef[0] > 0.5 && bef[4] <= 0.5, "initial must select row 0 only: {bef:?}");
                let mut st = reread::Stats::default();
                let (acc, rep_d, _) = explore::run_exploration_with_budget(
                    &cy, &rd, &tx, "根？", &gg, Some(&op), &bs, &qv, &sv, &bef, &ats,
                    &[false; 7], &mm, &bank, 8, false, &mut st,
                )?;
                assert!(rep_d.falsified_edges_count >= 1);
                assert_check_accounting(&rep_d);
                Ok(acc)
            };
        // Exact Turn-12 #1 repro: `误 (at=1)` with raw shared slot `10_299` keeps row 0 (`[甲, 乙]`).
        assert_eq!(run_scoped_detour(false, false, false, false)?, acc_no_pv, "raw shared-slot detour on 误 must keep 甲");
        // Even with verified QK `根 -> 旁`, conflicting `误 (at=1)` while `甲 (at=0)` exists keeps row 0!
        assert_eq!(run_scoped_detour(true, true, false, false)?, acc_no_pv, "conflict on 误 must not drop unrefuted sibling 甲");
        // When `M1(根, 甲)` is what actually lifted row 0 above 0.5: conflicting `误` keeps row 0,
        // while conflicting `甲` itself (the actual M1 supporter) drops row 0 to `[乙]`!
        assert_eq!(run_scoped_detour(true, true, true, false)?, acc_no_pv, "conflict on non-supporting 误 must keep M1-supported 甲");
        assert_eq!(
            run_scoped_detour(true, true, true, true)?,
            vec![false, false, false, false, true, false, false],
            "verified conflict directly on sole M1 supporter 甲 must revise row 0 out"
        );
        Ok(())
    }

    #[test]
    fn no_learn_probe_b36_loop_answer_end_to_end_and_assembly_guard() -> Result<()> {
        // Full end-to-end literal `Loop::answer` check (zero corpus lines, fixed frozen weights):
        // On the standard parallel passage `PAIRS`, `assembly::resolve_with_inference` genuinely
        // closes on rows {0, 3} ("甲在红台前。红台上的灯亮了。").
        // Verify: (A) unchanged exploration keeps assembly output; (B) multi-round verified
        // revision (`如 -> 乙 -> 钟 -> 山`) protects `chosen` from assembly overwrite;
        // (C) ablating the middle M2 block (`乙 -> 钟`) removes the revision and returns assembly!
        let lines = ["甲在红台前。", "乙在蓝台前。", "蓝台上的钟响了。", "红台上的灯亮了。", "山很高。"];
        let text: Vec<String> = lines.iter().map(|s| (*s).to_owned()).collect();
        let prompt = "甲如何？";
        let memory = SlimHippocampus::from_blocks(std::iter::empty::<&str>(), 31, None, None);
        let brain = Brain {
            context: crate::real_recursive_flywheel::self_explanation::ContextIndex::from_memory(&memory),
            rooms: vec![],
            links: vec![],
            paths: BTreeMap::new(),
            biases: vec![],
            changes: vec![],
        };
        let mut book = blocks::Book::new(&memory, &brain, 31);
        book.known.insert("如".into(), vec![(10_501, X), (10_601, X)]);
        book.known.insert("甲".into(), vec![(10_500, X)]);
        book.known.insert("乙".into(), vec![(10_502, X), (10_601, X), (10_602, X)]);
        book.known.insert("钟".into(), vec![(10_503, X), (10_602, X), (10_603, X)]);
        book.known.insert("山".into(), vec![(10_504, X), (10_603, X)]);
        let book = std::sync::Arc::new(book);

        let make_reader_and_cycle = |dual: DualDynamicAttn, port_weight: Option<(usize, usize)>| {
            let mut model = Model {
                ports: dual.with_relation_ports(),
                joint: None,
                strength: 1.0,
                consolidated: consolidate::ConsolidatedBank::default(),
            };
            if let Some((qc, tc)) = port_weight {
                model.ports.m1.insert((qc, tc), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
            }
            let encoder = Encoder {
                book: Some(book.clone()),
                memory: None,
                vocab: Default::default(),
                contexts: Default::default(),
                referents: Default::default(),
                singletons: Default::default(),
                prior: Default::default(),
                inferred: Default::default(),
                seed: 31,
                frozen: Vec::new(),
                relay: false,
            };
            let reader = Reader {
                assemble: false,
                directed_reread: true,
                inference: Some(model),
                silent: None,
                student: None,
                primer: None,
                memory: SlimHippocampus::from_blocks(std::iter::empty::<&str>(), 31, None, None),
                encoder,
                switch: empty_field(),
                cycle: None,
                course: None,
                verbose: false,
                reread: false,
                cross: true,
            };
            let cycle = Loop {
                guards: Vec::new(),
                feedback: false,
                detail: None,
                abstract_bank: chunks::AbstractRelationBank::default(),
                dual: Some(dual),
                upper: empty_field(),
                middle: None,
                before: None,
            };
            (reader, cycle)
        };

        // Read assigned overflow channels directly from `pack_atoms` (no hardcoded channel offsets).
        let (r_probe, c_probe) = make_reader_and_cycle(empty_dual(), None);
        let op_probe = r_probe.open(&text);
        let g_probe = Graph::with_view(&r_probe, &text, prompt, op_probe.as_ref())?;
        let (_, _, packed) = c_probe.pack_atoms(&r_probe, &g_probe, &g_probe.rows);
        let ch_of = |slot: usize| packed.iter().find(|a| a.slot == slot).map(|a| a.channel).unwrap();
        let ch_r = ch_of(10_501);
        let ch_jia = ch_of(10_500);
        let ch_yi = ch_of(10_502);
        let ch_zhong = ch_of(10_503);
        let ch_shan = ch_of(10_504);

        // Case A: zero revision -> assembly closes & returns rows {0, 3}.
        let mut cost_a = Cost::default();
        let ans_a = c_probe.answer(&r_probe, &text, prompt, &mut cost_a)?;
        assert!(cost_a.route.as_ref().unwrap().accepted(), "assembly must genuinely close on PAIRS");
        assert_eq!(ans_a, "甲在红台前。红台上的灯亮了。");
        assert_eq!(cost_a.close.changed, 0);
        assert!(cost_a.paused.is_none());

        // Case B: multi-round verified revision flips row 4 ("山很高。") ON from non-empty [0].
        let mut d_rev = empty_dual();
        d_rev.m1.insert((ch_r, ch_jia), [scale3(X, 18.0), [0.; 3], [0.; 3]]); // lifts row 0 > 0.5
        d_rev.m1.insert((ch_r, ch_yi), [scale3(X, 1.0), [0.; 3], [0.; 3]]);
        d_rev.m2.insert((ch_yi, ch_zhong), [scale3(X, 1.0), [0.; 3], [0.; 3]]);
        d_rev.m2.insert((ch_zhong, ch_shan), [scale3(X, 1.0), [0.; 3], [0.; 3]]);
        let (r_rev, c_rev) = make_reader_and_cycle(d_rev.clone(), Some((2 * ch_r, 2 * ch_shan + 1)));
        let mut cost_b = Cost::default();
        let ans_b = c_rev.answer(&r_rev, &text, prompt, &mut cost_b)?;
        let route_b = cost_b.route.as_ref().unwrap();
        assert!(route_b.accepted(), "assembly must still close on PAIRS in Case B");
        let exp_b = route_b.exploration.as_ref().unwrap();
        assert!(exp_b.verified_paths.iter().any(|p| p.round >= 2 && p.target.row == Some(4)));
        assert_check_accounting(exp_b);
        assert_eq!(cost_b.close.changed, 1);
        assert!(cost_b.paused.is_none());
        assert_eq!(ans_b, "甲在红台前。山很高。", "Loop::answer must NOT let assembly overwrite verified directed revision");

        // Case C: ablate middle M2 block (`ch_yi -> ch_zhong`) -> revision disappears!
        let mut d_abl = d_rev;
        d_abl.m2.remove(&(ch_yi, ch_zhong));
        let (r_abl, c_abl) = make_reader_and_cycle(d_abl, Some((2 * ch_r, 2 * ch_shan + 1)));
        let mut cost_c = Cost::default();
        let ans_c = c_abl.answer(&r_abl, &text, prompt, &mut cost_c)?;
        assert_eq!(cost_c.close.changed, 0);
        assert!(cost_c.paused.is_none());
        assert_eq!(ans_c, "甲在红台前。红台上的灯亮了。");

        // B59: When `assembly` closes on rows {0, 3} and `directed_reread` pauses at `BudgetReached`
        // (1-round budget on the 2-round `如 -> 乙 -> 钟 -> 山` chain):
        // (D) Zero revision & zero authoritative conflict -> release closed `assembly` as Completed,
        //     keeping `cost.paused.is_none()` and `exploration.termination == BudgetReached`.
        let mut d_pause = empty_dual();
        d_pause.m1.insert((ch_r, ch_yi), [scale3(X, 1.0), [0.; 3], [0.; 3]]);
        d_pause.m2.insert((ch_yi, ch_zhong), [scale3(X, 1.0), [0.; 3], [0.; 3]]);
        d_pause.m2.insert((ch_zhong, ch_shan), [scale3(X, 1.0), [0.; 3], [0.; 3]]);
        let (r_p0, c_p0) = make_reader_and_cycle(d_pause.clone(), None);
        let mut cost_p0 = Cost::default();
        match c_p0.answer_resumable(&r_p0, &text, prompt, Some(1), &mut cost_p0)? {
            AnswerOutcome::Completed(ans) => assert_eq!(ans, "甲在红台前。红台上的灯亮了。"),
            AnswerOutcome::Paused { .. } => panic!("B59: closed assembly with zero revision must release on pause"),
        }
        assert!(cost_p0.paused.is_none());
        let route_p0 = cost_p0.route.as_ref().unwrap();
        assert!(route_p0.accepted());
        assert_eq!(
            route_p0.exploration.as_ref().unwrap().termination,
            explore::TerminationReason::BudgetReached
        );

        // (E) Verified revision already flipped row 2 ON before pausing -> MUST stay Paused (B36 guard).
        let (r_p1, c_p1) = make_reader_and_cycle(d_pause, Some((2 * ch_r, 2 * ch_zhong + 1)));
        let mut cost_p1 = Cost::default();
        let cp_p1 = match c_p1.answer_resumable(&r_p1, &text, prompt, Some(1), &mut cost_p1)? {
            AnswerOutcome::Paused { partial, checkpoint } => {
                assert!(partial.contains("钟"), "partial must reflect round-1 verified revision: {partial}");
                checkpoint
            }
            AnswerOutcome::Completed(ans) => panic!("B59: paused revision must NOT be overwritten by assembly: {ans}"),
        };
        assert!(cost_p1.route.as_ref().unwrap().accepted());
        // Resuming 2 rounds completes and keeps the revised answer (not assembly).
        match c_p1.resume_answer(&r_p1, *cp_p1, 2, &mut cost_p1)? {
            AnswerOutcome::Completed(ans) => assert!(ans.contains("钟"), "resumed answer must keep revision: {ans}"),
            AnswerOutcome::Paused { .. } => panic!("resuming 2 rounds must finish"),
        }
        Ok(())
    }

    #[test]
    fn no_learn_probe_b37_forward_replay_numeric_identity_marginal_split_and_leaf_binding() -> Result<()> {
        let lines = ["甲起。", "乙承。", "丙转。", "丁合。"];
        let prompt = "根？";
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 10.0), [0.; 3], [0.; 3]]); // R -> A
        d.m1.insert((1, 5), [scale3(Z, 8.0), [0.; 3], [0.; 3]]); // R -> H (shallow branch)
        // Divergent derived C' = [0.6, 0.8, 0.0] while raw B = [1, 0, 0] (X)!
        d.m2.insert((2, 3), [[6.0, 8.0, 0.0], [0.; 3], [0.; 3]]);
        // Responds ONLY to Y component (0.8 on C', 0.0 on raw X!).
        d.m2.insert((3, 4), [[0.; 3], scale3(X, 10.0), [0.; 3]]);
        // Shallow branch H -> I -> Z (converges with E on row 3!).
        d.m2.insert((5, 6), [[0.; 3], [0.; 3], scale3(Z, 10.0)]);

        let atoms = [
            Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },    // 0: R
            Atom { row: Some(0), at: 0, slot: 10_001, channel: 2, vector: X }, // 1: A
            Atom { row: Some(1), at: 0, slot: 10_002, channel: 3, vector: X }, // 2: B (raw X!)
            Atom { row: Some(3), at: 0, slot: 10_003, channel: 4, vector: X }, // 3: D (target E)
            Atom { row: Some(2), at: 0, slot: 10_004, channel: 5, vector: Z }, // 4: H
            Atom { row: Some(3), at: 0, slot: 10_005, channel: 6, vector: Z }, // 5: I (target M2)
        ];
        let (text, reader, cycle, mut g, q_end, model, q_vec, s_vecs) =
            static_fixture(&lines, prompt, &[], &d, None, &atoms, true)?;
        g.rows[0][0].grounded.push((10_301, X));
        g.rows[0][q_end + 1].grounded.push((10_301, X));
        g.rows[0][0].grounded.push((10_302, Z));
        g.rows[2][q_end + 1].grounded.push((10_302, Z));
        g.rows[0][q_end + 1].grounded.push((10_303, X));
        g.rows[1][q_end + 1].grounded.push((10_303, X));
        g.rows[1][q_end + 1].grounded.push((10_304, X));
        g.rows[3][q_end + 1].grounded.push((10_304, X));
        g.rows[2][q_end + 1].grounded.push((10_305, Z));
        g.rows[3][q_end + 1].grounded.push((10_305, Z));

        let base = [0.20, 0.20, 0.20, 0.10];
        let disputed = vec![false; 4];
        let bank = consolidate::ConsolidatedBank::default();
        let mut stats = reread::Stats::default();
        let mut state = explore::start_exploration(&d, &g, &base, &q_vec, &s_vecs, &atoms, &bank);
        explore::resume_exploration(
            &mut state, &cycle, &reader, &text, prompt, &g, None, &base, 6, &mut stats,
        )?;
        let (_, rep, _) = explore::finalize_exploration(
            &state, &cycle, &reader, &text, prompt, &g, &base, &q_vec, &s_vecs, &base, &atoms,
            &disputed, &model, false, &mut stats,
        )?;
        let node_e = state
            .wb
            .nodes
            .iter()
            .find(|n| n.source == explore::RelationSource::DerivedRelation && n.tier == 2)
            .expect("must derive tier-2 node E via divergent C'=[0.6,0.8,0]")
            .clone();
        let z1 = d.interaction(Hop::First, atoms[0].input(), atoms[1].input()).unwrap().0;
        let relu2 = |x: f64| if x > 0.0 { x * x } else { 0.0 };
        let empty = BTreeSet::new();
        let r_low = state.wb.evaluate_dag_node(node_e.id, &d, &[0.0; 4], &q_vec.lex_seq, Some(atoms[0]), &empty);
        let r_high = state.wb.evaluate_dag_node(node_e.id, &d, &[0.6; 4], &q_vec.lex_seq, Some(atoms[0]), &empty);
        let r_sub = state.wb.evaluate_dag_node(node_e.id, &d, &[-10.0; 4], &q_vec.lex_seq, Some(atoms[0]), &empty);
        assert!(r_low.nomination_matches_forward && r_high.nomination_matches_forward && r_sub.nomination_matches_forward);
        assert!((r_low.nomination_weight - node_e.premise_weight).abs() < 1e-9);
        assert!((r_high.nomination_weight - node_e.premise_weight).abs() < 1e-9);
        assert!((r_sub.nomination_weight - node_e.premise_weight).abs() < 1e-9);
        assert_eq!(r_sub.causal_activation, 0.0, "below tau1 must gate causal_activation to 0");
        let expected_ratio = relu2(0.6 + z1 - d.tau1) / relu2(0.0 + z1 - d.tau1);
        assert!(((r_high.causal_activation / r_low.causal_activation) - expected_ratio).abs() < 1e-9);

        // Negative control: C' produces pure Z while M2(3,4) responds only to Y -> 0.
        let mut d_neg = d.clone();
        d_neg.m2.insert((2, 3), [[0.0, 0.0, 8.0], [0.; 3], [0.; 3]]);
        let r_neg = state.wb.evaluate_dag_node(node_e.id, &d_neg, &base, &q_vec.lex_seq, Some(atoms[0]), &empty);
        assert_eq!(r_neg.nomination_weight, 0.0);
        assert_eq!(r_neg.causal_activation, 0.0);

        // Honest 2-layer marginal vs deep isolated DAG split on convergent E + M2 -> K.
        let hr = rep
            .higher_relations
            .iter()
            .find(|h| h.status == explore::HigherStatus::Verified)
            .expect("E + M2 should form a verified HigherRelation");
        let v = &hr.verification;
        assert!(v.branch_a_is_deep_dag ^ v.branch_b_is_deep_dag, "one deep + one shallow: {v:?}");
        if v.branch_a_is_deep_dag {
            assert_eq!(v.marginal_a, 0.0, "deep branch marginal must not spoof 2-layer delta");
            assert!(v.isolated_dag_a > 1e-9 && v.nomination_matches_forward_a);
            assert!(v.marginal_b > 1e-9 && v.isolated_dag_b > 1e-9);
        } else {
            assert_eq!(v.marginal_b, 0.0, "deep branch marginal must not spoof 2-layer delta");
            assert!(v.isolated_dag_b > 1e-9 && v.nomination_matches_forward_b);
            assert!(v.marginal_a > 1e-9 && v.isolated_dag_a > 1e-9);
        }

        // Strict recursive descent & leaf (slot, ordinal, vector) / RereadSplit binding checks.
        let k_id = hr.workbench_node_id.unwrap();
        let clean = state.wb.verify_recursive_descent(k_id, &d, &g, None);
        assert!(clean.verified && clean.all_so3_valid && clean.all_axes_aligned && clean.all_derivations_reverified && clean.all_leaves_grounded);

        // 1. Shear det=1 rejected
        let shear = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!((workbench::mat3x3_det(&shear) - 1.0).abs() < 1e-9);
        let mut wb_shear = state.wb.clone();
        wb_shear.nodes[k_id].descent_links[0].rotation_to_parent = shear;
        assert!(!wb_shear.verify_recursive_descent(k_id, &d, &g, None).all_so3_valid);

        // 2. 180-deg flip rejected
        let flip = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut wb_flip = state.wb.clone();
        wb_flip.nodes[k_id].descent_links[0].rotation_to_parent = flip;
        assert!(!wb_flip.verify_recursive_descent(k_id, &d, &g, None).all_axes_aligned);

        // 3. Spoofed local_axis still caught by child M2 re-verification
        let orig_axis = wb_flip.nodes[k_id].descent_links[0].local_axis;
        wb_flip.nodes[k_id].descent_links[0].local_axis = scale3(orig_axis, -1.0);
        let t_spoof = wb_flip.verify_recursive_descent(k_id, &d, &g, None);
        assert!(!t_spoof.verified && !t_spoof.all_derivations_reverified, "{t_spoof:?}");

        // 4. Out-of-bounds leaf offset
        let mut wb_oob = state.wb.clone();
        wb_oob.nodes[1].atom.at = 99;
        assert!(!wb_oob.verify_recursive_descent(k_id, &d, &g, None).all_leaves_grounded);

        // 5. Valid offset, swapped slot
        let mut wb_slot = state.wb.clone();
        wb_slot.nodes[1].atom.slot = 99_999;
        assert!(!wb_slot.verify_recursive_descent(k_id, &d, &g, None).all_leaves_grounded);

        // 6. Valid offset, bad ordinal
        let mut wb_ord = state.wb.clone();
        wb_ord.nodes[1].ordinal = 1;
        assert!(!wb_ord.verify_recursive_descent(k_id, &d, &g, None).all_leaves_grounded);

        // 7. Valid offset, flipped grounded vector on Graph
        for (sl, vec) in &mut g.rows[0][q_end + 1].grounded {
            if *sl == 10_001 {
                *vec = scale3(X, -1.0);
            }
        }
        assert!(!state.wb.verify_recursive_descent(k_id, &d, &g, None).all_leaves_grounded);
        for (sl, vec) in &mut g.rows[0][q_end + 1].grounded {
            if *sl == 10_001 {
                *vec = X;
            }
        }

        // 8. RereadSplit leaf requires exact (row, start, end, slot, ordinal, vector) in Evidence
        let mut wb_sp = state.wb.clone();
        let sp_id = wb_sp
            .inject_reread_split_atom(1, Some(0), 0, 3, 0, 10_888, 0, 77, Y)
            .unwrap();
        assert!(!workbench::verify_leaf_graph_binding(&g, &wb_sp.nodes[sp_id], None));
        let mut ev_bad = reread::Evidence::default();
        ev_bad.push_static_for_test(Some(0), 0, 3, 10_888, 1, 77, Y);
        assert!(!workbench::verify_leaf_graph_binding(&g, &wb_sp.nodes[sp_id], Some(&ev_bad)));
        let mut ev_ok = reread::Evidence::default();
        ev_ok.push_static_for_test(Some(0), 0, 3, 10_888, 0, 77, Y);
        assert!(workbench::verify_leaf_graph_binding(&g, &wb_sp.nodes[sp_id], Some(&ev_ok)));
        Ok(())
    }

    #[test]
    fn no_learn_probe_b38_material_only_retry_same_channel_ports_and_binding_keys() -> Result<()> {
        // Part A: MaterialOnly edge MUST be suspended with a PremiseSubGoal, terminate with
        // MaterialUnverifiedOnly when no new evidence exists, and retry & verify once real
        // split evidence arrives later!
        let mut opening = blocks::Opening::empty_static();
        let shared_slot = blocks::FRONTIER_GROUND_BASE + 100;
        let unrelated_slot = blocks::FRONTIER_GROUND_BASE + 600;
        // Focus word "踏" splits "踏盒" -> ["踏", "盒"] in Round 1, yielding only unrelated "盒"
        // outside target "方盖"'s byte span -> Verdict::MaterialOnly!
        // In Round 2, active subgoal probe contrasts dormant "方" with "方盖" -> ["方", "盖"]
        // inside "方盖"'s byte span, hitting `shared_slot` -> Verdict::Verified!
        opening.coords.insert("盒".into(), vec![(unrelated_slot, X)]);
        opening.coords.insert("方".into(), vec![(shared_slot, X)]);

        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
        d.m2.insert((2, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
        let lines = ["踏响。", "踏盒方盖。", "方片。"];
        let atoms_full = [
            Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },    // 0: 根 "踏"
            Atom { row: Some(0), at: 0, slot: 10_001, channel: 2, vector: X }, // 1: via "踏"
            Atom { row: Some(1), at: 1, slot: 10_002, channel: 3, vector: X }, // 2: target "方盖"
            Atom { row: Some(2), at: 0, slot: 10_003, channel: 4, vector: Y }, // 3: dormant "方" (no M1/M2!)
        ];
        let (text, reader, cycle, mut g, q_end, model, q_vec, s_vecs) = static_fixture(
            &lines,
            "踏？",
            &["踏盒", "方盖"],
            &d,
            Some(&opening),
            &atoms_full,
            true,
        )?;
        g.rows[0][0].grounded.push((shared_slot, X));
        g.rows[0][q_end + 1].grounded.push((shared_slot, X));
        // Dormant "方" already sits in `shared_slot` from `opening.coords`!
        let base = [0.2; 3];
        let disp = vec![false; 3];
        let bank = consolidate::ConsolidatedBank::default();

        // Sub-case A1: without dormant row-2 bridge atom -> Round 1 gets MaterialOnly (splits "圆盒"
        // outside "方盖"), suspends with subgoal, and terminates as MaterialUnverifiedOnly!
        let atoms_no_bridge = &atoms_full[..3];
        let mut s_nb = s_vecs.clone();
        s_nb[2] = ActiveDVec::default();
        let mut st_nb = explore::start_exploration(&d, &g, &base, &q_vec, &s_nb, atoms_no_bridge, &bank);
        let mut rstats = reread::Stats::default();
        explore::resume_exploration(
            &mut st_nb, &cycle, &reader, &text, "踏？", &g, Some(&opening), &base, 1, &mut rstats,
        )?;
        assert_eq!(st_nb.material_only_count, 1, "Round 1 must emit MaterialOnly: {:?}", st_nb.rounds);
        assert!(st_nb.suspended_edges.contains_key(&(0, 1, None, 2)));
        assert_eq!(st_nb.wb.subgoals.len(), 1);
        explore::resume_exploration(
            &mut st_nb, &cycle, &reader, &text, "踏？", &g, Some(&opening), &base, 4, &mut rstats,
        )?;
        assert_eq!(
            st_nb.termination,
            explore::TerminationReason::MaterialUnverifiedOnly,
            "unlinked MaterialOnly with no bridge must terminate MaterialUnverifiedOnly: {:?}",
            st_nb.rounds
        );

        // Sub-case A2: with dormant row-2 bridge atom -> Round 1 MaterialOnly, Round 2 active
        // probe splits "方盖" -> wakes (0, 1, None, 2) -> Verified -> SubGoalStatus::Satisfied!
        let mut rstats2 = reread::Stats::default();
        let (_, rep_retry, _) = explore::run_exploration_with_budget(
            &cycle,
            &reader,
            &text,
            "踏？",
            &g,
            Some(&opening),
            &base,
            &q_vec,
            &s_vecs,
            &base,
            &atoms_full,
            &disp,
            &model,
            &bank,
            5,
            false,
            &mut rstats2,
        )?;
        assert!(rep_retry.material_only_count >= 1);
        assert_eq!(
            rep_retry.verified_paths.len(),
            1,
            "MaterialOnly edge must be retried & verified once real split evidence arrives: {:?}",
            rep_retry.rounds
        );
        assert_eq!(rep_retry.workbench.subgoals_satisfied, 1);

        // Part B: Same-channel distinct-rotation ports preserved on ConvergentHigher & port-aware EdgeKey!
        let run_ports = |swap_order: bool| -> Result<(usize, f64, usize)> {
            let root = Atom { row: None, at: 0, slot: 10, channel: 1, vector: X };
            let a_leaf = Atom { row: Some(0), at: 0, slot: 11, channel: 2, vector: X };
            let b_leaf = Atom { row: Some(1), at: 0, slot: 12, channel: 6, vector: X };
            let c_leaf = Atom { row: Some(1), at: 1, slot: 13, channel: 6, vector: Y };
            let tgt = Atom { row: Some(2), at: 0, slot: 14, channel: 8, vector: Y };
            let mut wb = explore::RelationWorkbench::from_initial_atoms(&[root, a_leaf, b_leaf, c_leaf, tgt]);
            let ga = wb.record_verified_derivation(1, 0, root, 1, None, None, a_leaf, 2, b_leaf, true, X, 0.5, "ga".into());
            let gb = wb.record_verified_derivation(1, 0, root, 1, None, None, a_leaf, 3, c_leaf, true, Y, 0.5, "gb".into());
            let k_id = if swap_order {
                wb.record_convergent_higher(1, 0, 0, root, 0, root, gb, ga, 1, 0, X, ROT_Y_TO_X, ID3, Y, X, 0.5)
            } else {
                wb.record_convergent_higher(1, 0, 0, root, 0, root, ga, gb, 1, 0, X, ID3, ROT_Y_TO_X, X, Y, 0.5)
            };
            let ports: Vec<_> = wb
                .active_premise_ports()
                .into_iter()
                .filter(|p| p.node_id == k_id)
                .collect();
            let mut dp = empty_dual();
            // Same channel 6 -> 8, responds strictly to Y (gb's descended port!).
            dp.m2.insert((6, 8), [[0.; 3], scale3(Y, 4.0), [0.; 3]]);
            let mut qp = ActiveDVec::default();
            qp.push(1, X);
            // Falsifying ga's port `(0, k_id, Some(ga), 4)` MUST NOT exclude gb's port `(0, k_id, Some(gb), 4)`!
            let excl: BTreeSet<explore::EdgeKey> = [(0, k_id, Some(ga), 4)].into_iter().collect();
            let rp = explore::propose_from_workbench(&dp, &qp, &wb, &excl);
            let best = rp.proposals.iter().find(|p| p.via_id == k_id && p.target_id == 4).unwrap();
            assert_eq!(best.via_port_child_id, Some(gb));
            Ok((ports.len(), best.weight(), gb))
        };
        let (p_cnt1, w1, gb1) = run_ports(false)?;
        let (p_cnt2, w2, gb2) = run_ports(true)?;
        assert_eq!(p_cnt1, 2, "same-channel distinct-rotation ports must BOTH survive");
        assert_eq!(p_cnt2, 2);
        assert!((w1 - w2).abs() < 1e-12 && gb1 == gb2);

        // Part C: Distinct ordinals preserved + same-room different-offset targets NOT collapsed!
        let mut ev = reread::Evidence::default();
        ev.push_static_for_test(Some(0), 0, 3, 10_300, 0, 5, X);
        ev.push_static_for_test(Some(0), 0, 3, 10_300, 1, 5, Y);
        let exported = ev.newly_uncovered_atoms();
        assert_eq!(exported.len(), 2);
        assert_eq!((exported[0].4, exported[1].4), (0, 1));
        let mut wb_ord = explore::RelationWorkbench::from_initial_atoms(&[]);
        assert!(wb_ord.inject_reread_split_atom(1, Some(0), 0, 3, 0, 10_300, 0, 5, X).is_some());
        assert!(wb_ord.inject_reread_split_atom(1, Some(0), 0, 3, 0, 10_300, 1, 5, Y).is_some());

        let mut d_off = empty_dual();
        d_off.m1.insert((1, 2), [scale3(X, 4.0), [0.; 3], [0.; 3]]);
        d_off.m2.insert((2, 3), [scale3(X, 4.0), [0.; 3], [0.; 3]]);
        let atoms_off = [
            Atom { row: None, at: 0, slot: 10_400, channel: 1, vector: X },
            Atom { row: Some(0), at: 0, slot: 10_401, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 10_402, channel: 3, vector: X }, // offset 0
            Atom { row: Some(1), at: 1, slot: 10_402, channel: 3, vector: X }, // offset 1, SAME slot & ch!
        ];
        let (t_off, r_off, c_off, mut g_off, qe_off, m_off, q_off, s_off) = static_fixture(
            &["甲起。", "乙丙。"],
            "根？",
            &[],
            &d_off,
            None,
            &atoms_off,
            true,
        )?;
        g_off.rows[0][0].grounded.push((10_410, X));
        g_off.rows[0][qe_off + 1].grounded.push((10_410, X));
        g_off.rows[0][qe_off + 1].grounded.push((10_402, X));
        let mut st_off = explore::start_exploration(&d_off, &g_off, &base, &q_off, &s_off, &atoms_off, &bank);
        let mut rs_off = reread::Stats::default();
        explore::resume_exploration(
            &mut st_off, &c_off, &r_off, &t_off, "根？", &g_off, None, &[0.2, 0.2], 3, &mut rs_off,
        )?;
        let (_, _, _) = explore::finalize_exploration(
            &st_off, &c_off, &r_off, &t_off, "根？", &g_off, &[0.2, 0.2], &q_off, &s_off,
            &[0.2, 0.2], &atoms_off, &[false, false], &m_off, false, &mut rs_off,
        )?;
        let tgt_ats: BTreeSet<usize> = st_off.verified_paths.iter().map(|p| p.target.at).collect();
        assert_eq!(tgt_ats, BTreeSet::from([0, 1]), "same-room distinct target offsets must NOT collapse: {:?}", st_off.rounds);
        assert_eq!(st_off.duplicate_edges.len(), 0);
        let sig_ats: BTreeSet<usize> = st_off.verified_sigs.iter().map(|s| s.target_at).collect();
        assert_eq!(sig_ats, BTreeSet::from([0, 1]));

        // Part D (Turn-11 #4): SAME token offset, SAME room, SAME channel, SAME direction,
        // distinct `ordinal = 0, 1` (and also 10 copies exceeding MAX_CANDIDATES_PER_ROUND = 8!).
        let atoms_ord2 = [
            Atom { row: None, at: 0, slot: 10_400, channel: 1, vector: X },
            Atom { row: Some(0), at: 0, slot: 10_401, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 10_402, channel: 3, vector: X }, // ID 2, ordinal 0
            Atom { row: Some(1), at: 0, slot: 10_402, channel: 3, vector: X }, // ID 3, ordinal 1
        ];
        let (t_o2, r_o2, c_o2, mut g_o2, qe_o2, _, q_o2, s_o2) = static_fixture(
            &["甲起。", "乙丙。"], "根？", &[], &d_off, None, &atoms_ord2, true,
        )?;
        g_o2.rows[0][0].grounded.push((10_410, X));
        g_o2.rows[0][qe_o2 + 1].grounded.push((10_410, X));
        g_o2.rows[0][qe_o2 + 1].grounded.push((10_402, X));
        let mut st_o2 = explore::start_exploration(&d_off, &g_o2, &base, &q_o2, &s_o2, &atoms_ord2, &bank);
        let mut rs_o2 = reread::Stats::default();
        explore::resume_exploration(
            &mut st_o2, &c_o2, &r_o2, &t_o2, "根？", &g_o2, None, &[0.2, 0.2], 3, &mut rs_o2,
        )?;
        let ids_o2: BTreeSet<usize> = st_o2.verified_paths.iter().map(|p| p.target_id).collect();
        assert_eq!(ids_o2, BTreeSet::from([2, 3]), "distinct ordinals at same token must BOTH verify: {:?}", st_o2.rounds);
        assert_eq!(st_o2.duplicate_edges.len(), 0);
        let ords_o2: BTreeSet<usize> = st_o2.verified_sigs.iter().map(|s| s.target_ordinal).collect();
        assert_eq!(ords_o2, BTreeSet::from([0, 1]));

        // 10 identical-token distinct-ordinal copies (> MAX_CANDIDATES_PER_ROUND = 8):
        // `promote_via_premise` keeps Round-2 deferred copies alive after `via` retires!
        let mut atoms_ord10 = vec![
            Atom { row: None, at: 0, slot: 10_400, channel: 1, vector: X },
            Atom { row: Some(0), at: 0, slot: 10_401, channel: 2, vector: X },
        ];
        for _ in 0..10 {
            atoms_ord10.push(Atom { row: Some(1), at: 0, slot: 10_402, channel: 3, vector: X });
        }
        let (t_o10, r_o10, c_o10, mut g_o10, qe_o10, _, q_o10, s_o10) = static_fixture(
            &["甲起。", "乙丙。"], "根？", &[], &d_off, None, &atoms_ord10, true,
        )?;
        g_o10.rows[0][0].grounded.push((10_410, X));
        g_o10.rows[0][qe_o10 + 1].grounded.push((10_410, X));
        g_o10.rows[0][qe_o10 + 1].grounded.push((10_402, X));
        let mut st_o10 = explore::start_exploration(&d_off, &g_o10, &base, &q_o10, &s_o10, &atoms_ord10, &bank);
        let mut rs_o10 = reread::Stats::default();
        explore::resume_exploration(
            &mut st_o10, &c_o10, &r_o10, &t_o10, "根？", &g_o10, None, &[0.2, 0.2], 4, &mut rs_o10,
        )?;
        let ords_o10: BTreeSet<usize> = st_o10.verified_sigs.iter().map(|s| s.target_ordinal).collect();
        assert_eq!(ords_o10, (0..10).collect(), "all 10 ordinal copies must verify across rounds");
        Ok(())
    }

    #[test]
    fn no_learn_probe_b39_deep_recall_continuous_chain_no_archived_axis_and_exact_root_id() -> Result<()> {
        let base = [0.20, 0.20, 0.20, 0.20, 0.10];
        let disp = vec![false; 5];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let (t1, r1, c1, g1, _, m1, q1, s1, a1) =
            build_static_4tier_passage(&["风起。", "云涌。", "雨落。", "雷鸣。", "润土。"])?;
        let mut st1 = reread::Stats::default();
        let (_, rep1, _) = explore::run_exploration_with_budget(
            &c1, &r1, &t1, "根？", &g1, None, &base, &q1, &s1, &base, &a1, &disp, &m1, &empty_bank,
            8, false, &mut st1,
        )?;
        let (t2, r2, c2, g2, _, m2, q2, s2, a2) =
            build_static_4tier_passage(&["春暖。", "冰融。", "溪涨。", "燕归。", "草青。"])?;
        let mut st2 = reread::Stats::default();
        let (_, rep2, _) = explore::run_exploration_with_budget(
            &c2, &r2, &t2, "根？", &g2, None, &base, &q2, &s2, &base, &a2, &disp, &m2, &empty_bank,
            8, false, &mut st2,
        )?;

        let mut witnesses = Vec::new();
        for (title, rep) in [("篇甲", &rep1), ("篇乙", &rep2)] {
            for hr in &rep.higher_relations {
                if let Some(w) = consolidate::LearningWitness::from_higher_with_workbench(
                    title,
                    hr,
                    &rep.workbench.nodes,
                ) {
                    witnesses.push(w);
                }
            }
        }
        let bank = consolidate::ConsolidatedBank::consolidate(&witnesses);
        assert_eq!(bank.len(), 1);
        let entry = &bank.entries[0];
        assert!(entry.max_proof_tier >= 4, "tier={}", entry.max_proof_tier);

        // Passage 3: intact -> recalls with exact root_ids [0, 0]!
        let (_, _, _, g3, d3, _, q3, s3, a3) =
            build_static_4tier_passage(&["火起。", "水沸。", "汽升。", "盖动。", "壶响。"])?;
        let elig3: BTreeSet<usize> = (1..a3.len()).collect();
        let (hits3, checks3) = bank.recall_on_passage(&d3, &g3, &a3, &elig3);
        assert_eq!(hits3.len(), 1);
        assert_eq!(hits3[0].root_ids, [0, 0]);
        assert!(checks3 > 0);
        assert!(entry.verify_proof_conditions_on_passage(&d3, &g3, &a3[0], &a3, &elig3).0);

        // Turn-11 #2: Post-recall causal replay & revocation on the recalled Consolidated node!
        let mut st3 = explore::start_exploration(&d3, &g3, &base, &q3, &s3, &a3, &bank);
        let c_id = st3
            .wb
            .nodes
            .iter()
            .find(|n| n.source == explore::RelationSource::Consolidated)
            .expect("consolidated node must be inserted")
            .id;
        assert!(
            (st3.wb.nodes[c_id].premise_weight - 1.0).abs() > 1e-6,
            "consolidated node must carry actual current-passage bilinear weight, not hardcoded 1.0"
        );
        let rep_intact = st3.wb.evaluate_dag_node(c_id, &d3, &base, &q3.lex_seq, Some(a3[0]), &BTreeSet::new());
        assert!(
            rep_intact.checks >= 5
                && rep_intact.nomination_matches_forward
                && rep_intact.nomination_weight > 0.0
                && rep_intact.causal_activation > 0.0,
            "intact consolidated replay must run real matrix checks: {rep_intact:?}"
        );
        // Ablate intermediate leaf B (ID 2) -> MUST collapse to 0!
        let rep_no_b = st3.wb.evaluate_dag_node(c_id, &d3, &base, &q3.lex_seq, Some(a3[0]), &BTreeSet::from([2]));
        assert_eq!(rep_no_b.nomination_weight, 0.0);
        assert_eq!(rep_no_b.causal_activation, 0.0);
        assert!(rep_no_b.checks >= 1);
        // Reversed root vector -> MUST collapse to 0 even when base_scores > tau1!
        let mut rev_root = a3[0];
        rev_root.vector = scale3(X, -1.0);
        let rep_rev = st3.wb.evaluate_dag_node(c_id, &d3, &[0.6; 5], &q3.lex_seq, Some(rev_root), &BTreeSet::new());
        assert_eq!(rep_rev.nomination_weight, 0.0);
        assert_eq!(rep_rev.causal_activation, 0.0);
        assert!(rep_rev.checks >= 1);
        // Recursive descent verifies intact, fails when M2(3,4) removed or proof cleared!
        assert!(st3.wb.verify_recursive_descent(c_id, &d3, &g3, None).verified);
        let mut d3_cut = d3.clone();
        d3_cut.m2.remove(&(3, 4));
        assert!(!st3.wb.verify_recursive_descent(c_id, &d3_cut, &g3, None).verified);
        // Revocation restores covered lower nodes back to competition!
        let restored = st3.wb.revoke_consolidated_node(c_id);
        assert!(!restored.is_empty());
        assert!(!st3.wb.nodes[c_id].can_serve_as_premise);
        assert!(restored.iter().all(|&id| st3.wb.nodes[id].can_compete));

        // Passage 4: drop ONLY M1(1, 2) (root -> origin leaf A) -> MUST return 0 hits!
        let mut d4 = d3.clone();
        d4.m1.remove(&(1, 2));
        assert_eq!(bank.recall_on_passage(&d4, &g3, &a3, &elig3).0.len(), 0);
        assert!(!entry.verify_proof_conditions_on_passage(&d4, &g3, &a3[0], &a3, &elig3).0);

        // Passage 5: flip intermediate leaf B from +X to -X -> MUST return 0 hits (no archived axis fallback)!
        let (_, _, _, mut g5, _, _, _, _, mut a5) =
            build_static_4tier_passage(&["火起。", "水沸。", "汽升。", "盖动。", "壶响。"])?;
        a5[2].vector = scale3(X, -1.0);
        let qe5 = g5.rows[0].iter().position(|t| t.text == "？").unwrap();
        for (sl, v) in &mut g5.rows[1][qe5 + 1].grounded {
            if *sl == 10_102 {
                *v = scale3(X, -1.0);
            }
        }
        assert_eq!(bank.recall_on_passage(&d3, &g5, &a5, &elig3).0.len(), 0);

        // Passage 6: two roots sharing channel 1 ([RootBad=-X, RootGood=+X] vs reversed) ->
        // binds exact RootGood ID in BOTH ConsolidatedHit and start_exploration's workbench node!
        for good_first in [false, true] {
            let r_bad = Atom { row: None, at: 0, slot: 10_100, channel: 1, vector: scale3(X, -1.0) };
            let r_good = Atom { row: None, at: 1, slot: 10_100, channel: 1, vector: X };
            let mut a6 = if good_first {
                vec![r_good, r_bad]
            } else {
                vec![r_bad, r_good]
            };
            a6.extend_from_slice(&a3[1..]);
            let good_idx = usize::from(!good_first);
            let (_, _, _, mut g6, qe6, _, q6, s6) = static_fixture(
                &["火起。", "水沸。", "汽升。", "盖动。", "壶响。"],
                "虚实？",
                &[],
                &d3,
                None,
                &a6,
                true,
            )?;
            // Give row 0..4 identical shared-room bindings so every proof edge is grounded on g6.
            attach_4tier_bindings(&mut g6, qe6, r_good.at);
            let elig6: BTreeSet<usize> = (2..a6.len()).collect();
            let (hits6, _) = bank.recall_on_passage(&d3, &g6, &a6, &elig6);
            assert_eq!(hits6.len(), 1, "good_first={good_first}");
            assert_eq!(hits6[0].root_ids, [good_idx, good_idx], "good_first={good_first}");
            let st6 = explore::start_exploration(&d3, &g6, &base, &q6, &s6, &a6, &bank);
            let c_node = st6
                .wb
                .nodes
                .iter()
                .find(|n| n.source == explore::RelationSource::Consolidated)
                .expect("consolidated node must be inserted");
            assert_eq!(c_node.premise_root_id, Some(good_idx), "good_first={good_first}");
        }

        // Turn-11 #3A: 16 reversed, distinct-slot, graph-grounded distractor leaves on channel 3
        // BEFORE vs AFTER real B -> BOTH orders recall 1 hit (zero MAX_WITNESSES truncation)!
        for distractors_first in [true, false] {
            let mut a7 = Vec::new();
            a7.push(a3[0]); // R
            a7.push(a3[1]); // A
            if distractors_first {
                for k in 0..16 {
                    a7.push(Atom { row: Some(1), at: 0, slot: 12_000 + k, channel: 3, vector: scale3(X, -1.0) });
                }
            }
            let real_b_id = a7.len();
            a7.push(a3[2]); // real B
            if !distractors_first {
                for k in 0..16 {
                    a7.push(Atom { row: Some(1), at: 0, slot: 12_000 + k, channel: 3, vector: scale3(X, -1.0) });
                }
            }
            a7.extend_from_slice(&a3[3..]);
            let (_, _, _, g7, _, _, _, _) = static_fixture(
                &["火起。", "水沸。", "汽升。", "盖动。", "壶响。"],
                "根？", &[], &d3, None, &a7, true,
            )?;
            let elig7: BTreeSet<usize> = (1..a7.len()).collect();
            let (hits7, _) = bank.recall_on_passage(&d3, &g7, &a7, &elig7);
            assert_eq!(hits7.len(), 1, "distractors_first={distractors_first}");
            assert!(hits7[0].covered_relation_ids.contains(&real_b_id));

            if distractors_first {
                // Incremental resumable recall budget: small chunk reports `budget_exhausted = true`
                // (never silently claims absent evidence!) and resuming finds the exact hit!
                let mut cursor = consolidate::RecallCursor::default();
                let mut total_hits = 0usize;
                let mut steps = 0usize;
                let (h_first, st_first) = bank.recall_on_passage_with_budget(&d3, &g7, &a7, &elig7, 9, &mut cursor);
                assert!(h_first.is_empty() && st_first.budget_exhausted && st_first.incomplete_entry_ids == vec![entry.id]);
                let mut exhausted = st_first.budget_exhausted;
                while exhausted && steps < 32 {
                    let (hc, stc) = bank.recall_on_passage_with_budget(&d3, &g7, &a7, &elig7, 9, &mut cursor);
                    total_hits += hc.len();
                    exhausted = stc.budget_exhausted;
                    steps += 1;
                }
                assert!(!exhausted && total_hits == 1, "resumable recall must finish with 1 hit: steps={steps} total_hits={total_hits}");
            }
        }

        // Turn-11 #3B: Same-channel distinct-rotation port recovery is canonical across branch order!
        let build_same_ch_tree = |swap_order: bool| {
            let root = Atom { row: None, at: 0, slot: 10_010, channel: 1, vector: X };
            let a_leaf = Atom { row: Some(0), at: 0, slot: 10_011, channel: 2, vector: X };
            let b_leaf = Atom { row: Some(1), at: 0, slot: 10_012, channel: 6, vector: X };
            let c_leaf = Atom { row: Some(0), at: 1, slot: 10_013, channel: 3, vector: Y };
            let d_leaf = Atom { row: Some(1), at: 0, slot: 10_014, channel: 6, vector: Y };
            let l_leaf = Atom { row: Some(2), at: 0, slot: 10_015, channel: 8, vector: Y };
            let mut wb = explore::RelationWorkbench::from_initial_atoms(&[root, a_leaf, b_leaf, c_leaf, d_leaf, l_leaf]);
            let ga = wb.record_verified_derivation(1, 0, root, 1, None, None, a_leaf, 2, b_leaf, true, X, 0.5, "ga".into());
            let gb = wb.record_verified_derivation(1, 0, root, 3, None, None, c_leaf, 4, d_leaf, true, Y, 0.5, "gb".into());
            let k_id = if swap_order {
                wb.record_convergent_higher(1, 0, 0, root, 0, root, gb, ga, 1, 0, X, ROT_Y_TO_X, ID3, Y, X, 0.5)
            } else {
                wb.record_convergent_higher(1, 0, 0, root, 0, root, ga, gb, 1, 0, X, ID3, ROT_Y_TO_X, X, Y, 0.5)
            };
            let gb_idx = if swap_order { 0 } else { 1 };
            let m_id = wb.record_verified_derivation(2, 0, root, k_id, Some(gb_idx), Some(gb), d_leaf, 5, l_leaf, true, Y, 0.5, "m".into());
            (consolidate::ConsolidatedProofNode::from_workbench_node(&wb.nodes, m_id).unwrap(), vec![root, a_leaf, b_leaf, c_leaf, d_leaf, l_leaf])
        };
        let (tree_1, ats_sc) = build_same_ch_tree(false);
        let (tree_2, _) = build_same_ch_tree(true);
        assert_eq!(tree_1.structural_signature(), tree_2.structural_signature());
        assert_eq!(tree_1.active_port_index, tree_2.active_port_index);
        let mut d_sc = empty_dual();
        d_sc.m1.insert((1, 2), [scale3(X, 4.0), [0.; 3], [0.; 3]]);
        d_sc.m1.insert((1, 3), [scale3(Y, 4.0), [0.; 3], [0.; 3]]);
        d_sc.m2.insert((2, 6), [scale3(X, 4.0), [0.; 3], [0.; 3]]);
        d_sc.m2.insert((3, 6), [[0.; 3], scale3(Y, 4.0), [0.; 3]]);
        // Responds strictly to Y (gb's port, NOT ga's X port!).
        d_sc.m2.insert((6, 8), [[0.; 3], scale3(Y, 4.0), [0.; 3]]);
        let (_, _, _, g_sc, _, _, _, _) = static_fixture(
            &["甲起。", "乙合。", "丙终。"], "根？", &[], &d_sc, None, &ats_sc, true,
        )?;
        let elig_sc: BTreeSet<usize> = (1..ats_sc.len()).collect();
        assert!(tree_1.verify_conditions_on_passage(&d_sc, &g_sc, &ats_sc[0], &ats_sc, &elig_sc).0);
        assert!(tree_2.verify_conditions_on_passage(&d_sc, &g_sc, &ats_sc[0], &ats_sc, &elig_sc).0);
        // Flipping `active_port_index` to the other same-channel port (X) or clearing it MUST fail!
        let mut tree_wrong = tree_1.clone();
        tree_wrong.active_port_index = Some(1 - tree_1.active_port_index.unwrap());
        assert!(!tree_wrong.verify_conditions_on_passage(&d_sc, &g_sc, &ats_sc[0], &ats_sc, &elig_sc).0);
        tree_wrong.active_port_index = None;
        assert!(!tree_wrong.verify_conditions_on_passage(&d_sc, &g_sc, &ats_sc[0], &ats_sc, &elig_sc).0);
        Ok(())
    }

    #[test]
    fn no_learn_probe_r3_second_port_tier6_recursion_and_order_invariance() -> Result<()> {
        let run = |g2_stronger: bool| -> Result<explore::ExplorationReport> {
            let (w_a, w_c) = if g2_stronger { (6.0, 9.0) } else { (9.0, 6.0) };
            let mut d = empty_dual();
            d.m1.insert((1, 2), [scale3(X, w_a), [0.; 3], [0.; 3]]); // R -> A
            d.m1.insert((1, 3), [scale3(Y, w_c), [0.; 3], [0.; 3]]); // R -> C
            d.m1.insert((1, 4), [scale3(Z, 5.0), [0.; 3], [0.; 3]]); // R -> H
            d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]); // A -> B => G1 (ch 6)
            d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]); // C -> D => G2 (ch 7)
            // ONLY Port B (ch 7 -> G2) connects to L (ch 8) => M!
            d.m2.insert((7, 8), [[0.; 3], scale3(X, 8.0), [0.; 3]]);
            d.m2.insert((4, 9), [[0.; 3], [0.; 3], scale3(Z, 8.0)]); // H -> I => M2 (ch 9)
            d.m2.insert((8, 10), [scale3(X, 7.0), [0.; 3], [0.; 3]]); // N(ch 8) -> J(ch 10) => P!
            let atoms = [
                Atom { row: None, at: 0, slot: 10_700, channel: 1, vector: X },
                Atom { row: Some(0), at: 0, slot: 10_701, channel: 2, vector: X },
                Atom { row: Some(1), at: 0, slot: 10_702, channel: 3, vector: Y },
                Atom { row: Some(2), at: 0, slot: 10_704, channel: 6, vector: X },
                Atom { row: Some(2), at: 0, slot: 10_705, channel: 7, vector: Y },
                Atom { row: Some(3), at: 0, slot: 10_703, channel: 4, vector: Z },
                Atom { row: Some(4), at: 0, slot: 10_706, channel: 8, vector: X },
                Atom { row: Some(4), at: 0, slot: 10_707, channel: 9, vector: Z },
                Atom { row: Some(5), at: 0, slot: 10_708, channel: 10, vector: X },
            ];
            let (text, reader, cycle, mut g, qe, model, q_vec, s_vecs) = static_fixture(
                &["甲起。", "丙起。", "合点。", "旁起。", "再合。", "终结。"],
                "根？",
                &[],
                &d,
                None,
                &atoms,
                true,
            )?;
            for (slot, v, r_b) in [(10_751, X, 0), (10_752, Y, 1), (10_753, Z, 3)] {
                g.rows[0][0].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            for (slot, v, r_a, r_b) in [
                (10_754, X, 0, 2),
                (10_755, Y, 1, 2),
                (10_756, Y, 2, 4),
                (10_757, Z, 3, 4),
                (10_758, X, 4, 5),
            ] {
                g.rows[r_a][qe + 1].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            let base = [0.20, 0.20, 0.10, 0.20, 0.10, 0.10];
            let disp = vec![false; 6];
            let bank = consolidate::ConsolidatedBank::default();
            let mut stats = reread::Stats::default();
            let (_, rep, _) = explore::run_exploration_with_budget(
                &cycle, &reader, &text, "根？", &g, None, &base, &q_vec, &s_vecs, &base, &atoms,
                &disp, &model, &bank, 10, false, &mut stats,
            )?;
            Ok(rep)
        };
        let rep_a = run(false)?;
        let rep_b = run(true)?;
        for rep in [&rep_a, &rep_b] {
            assert!(rep.descent_verified_total >= 2, "must verify K and N: {rep:?}");
            assert!(rep.gained_independent_path);
            assert_eq!(rep.candidate_causal_only_count, 0);
            assert!(rep.workbench.max_tier >= 5, "max_tier={}", rep.workbench.max_tier);
            assert!(rep.verified_paths.iter().any(|p| p.target.row == Some(5)), "must reach P");
            assert!(rep.recursive_descents.iter().all(|t| t.verified));
            assert_check_accounting(rep);
            assert_no_verified_reentry(rep);
        }
        assert_eq!(rep_a.workbench.max_tier, rep_b.workbench.max_tier);
        assert_eq!(rep_a.descent_verified_total, rep_b.descent_verified_total);
        Ok(())
    }

    #[test]
    fn no_learn_probe_r5_active_subgoal_closed_loop_woken_vs_satisfied() -> Result<()> {
        let shared_slot = blocks::FRONTIER_GROUND_BASE + 50;
        let mut opening = blocks::Opening::empty_static();
        opening.coords.insert("圆".into(), vec![(shared_slot, X)]);

        // Part A: unrelated different-token same-row split ("圆盒" at=0) must NOT falsely wake
        // or satisfy Cand 1 waiting on "亮" (at=1) (R5: "至多唤醒，不标记完成", B62 token-span guard),
        // while the split node still enters Round 2!
        let mut d_a = empty_dual();
        d_a.m1.insert((1, 2), [scale3(X, 4.0), [0.; 3], [0.; 3]]); // R -> 踏
        d_a.m1.insert((1, 4), [scale3(Y, 3.0), [0.; 3], [0.; 3]]); // R -> 圆
        d_a.m2.insert((2, 3), [scale3(X, 4.0), [0.; 3], [0.; 3]]); // 踏 -> 亮 (lacks link)
        d_a.m2.insert((4, 5), [[0.; 3], scale3(X, 3.0), [0.; 3]]); // 圆 -> 圆盒 (splits "圆盒"!)
        let atoms_a = [
            Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },    // 0: 踏
            Atom { row: Some(0), at: 0, slot: 10_001, channel: 2, vector: X }, // 1: 踏
            Atom { row: Some(2), at: 1, slot: 10_002, channel: 3, vector: X }, // 2: 亮
            Atom { row: Some(1), at: 0, slot: 10_003, channel: 4, vector: Y }, // 3: 圆
            Atom { row: Some(2), at: 0, slot: 10_004, channel: 5, vector: X }, // 4: 圆盒
        ];
        let (ta, ra, ca, mut ga, qea, ma, qa, sa) = static_fixture(
            &["踏响。", "圆池。", "圆盒亮。"],
            "踏？",
            &["圆盒"],
            &d_a,
            Some(&opening),
            &atoms_a,
            true,
        )?;
        ga.rows[0][0].grounded.push((shared_slot, X));
        ga.rows[0][qea + 1].grounded.push((shared_slot, X));
        let base_a = [0.2; 3];
        let bank = consolidate::ConsolidatedBank::default();
        let mut sta = reread::Stats::default();
        let (_, rep_a, _) = explore::run_exploration_with_budget(
            &ca, &ra, &ta, "踏？", &ga, Some(&opening), &base_a, &qa, &sa, &base_a, &atoms_a,
            &[false; 3], &ma, &bank, 4, false, &mut sta,
        )?;
        let wba = &rep_a.workbench;
        assert!(wba.reread_split_nodes > 0 && wba.subgoals_created >= 1);
        assert_eq!(wba.subgoals_woken, 0, "unrelated different-token split must not wake: {:?}", wba.subgoals);
        assert_eq!(wba.wakeups_triggered, 0, "{:?}", wba.subgoals);
        assert_eq!(wba.subgoals_satisfied, 0, "unrelated split must NOT satisfy subgoal: {:?}", wba.subgoals);
        assert_eq!(wba.subgoals[0].status, explore::SubGoalStatus::Pending);
        let split_id = wba
            .nodes
            .iter()
            .find(|n| n.source == explore::RelationSource::RereadSplit && n.atom.row.is_some())
            .unwrap()
            .id;
        assert!(rep_a.rounds.len() >= 2 && rep_a.rounds[1].entered_relation_ids.contains(&split_id));

        // Part A2: unrelated-slot split on the SAME target token ("圆盒" at=0) DOES wake the
        // waiting edge (`subgoals_woken >= 1`), fails re-check, keeps `subgoals_satisfied == 0`,
        // and reverts `Woken -> Pending`.
        let mut opening_a2 = blocks::Opening::empty_static();
        opening_a2.coords.insert("圆".into(), vec![(shared_slot + 1, Y)]);
        let atoms_a2 = [
            Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },    // 0: 踏
            Atom { row: Some(0), at: 0, slot: 10_001, channel: 2, vector: X }, // 1: 踏
            Atom { row: Some(2), at: 0, slot: 10_002, channel: 3, vector: X }, // 2: 圆盒 (target at=0)
            Atom { row: Some(1), at: 0, slot: 10_003, channel: 4, vector: Y }, // 3: dormant 圆
        ];
        let mut d_a2 = empty_dual();
        d_a2.m1.insert((1, 2), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
        d_a2.m2.insert((2, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
        d_a2.m2.insert((4, 3), [[0.; 3], scale3(X, 2.0), [0.; 3]]);
        let (ta2, ra2, ca2, mut ga2, qea2, ma2, qa2, sa2) = static_fixture(
            &["踏响。", "圆池。", "圆盒亮。"],
            "踏？",
            &["圆盒"],
            &d_a2,
            Some(&opening_a2),
            &atoms_a2,
            true,
        )?;
        ga2.rows[0][0].grounded.push((shared_slot, X));
        ga2.rows[0][qea2 + 1].grounded.push((shared_slot, X));
        let mut sta2 = reread::Stats::default();
        let (_, rep_a2, _) = explore::run_exploration_with_budget(
            &ca2, &ra2, &ta2, "踏？", &ga2, Some(&opening_a2), &base_a, &qa2, &sa2, &base_a,
            &atoms_a2, &[false; 3], &ma2, &bank, 4, false, &mut sta2,
        )?;
        let wba2 = &rep_a2.workbench;
        assert!(wba2.subgoals_woken >= 1 && wba2.wakeups_triggered >= 1, "{:?}", wba2.subgoals);
        assert_eq!(wba2.subgoals_satisfied, 0, "unrelated-slot same-token split must NOT satisfy: {:?}", wba2.subgoals);
        assert_eq!(wba2.subgoals[0].status, explore::SubGoalStatus::Pending);

        // Part B: ZERO Candidate 2! Active sub-goal solver finds room-adjacent dormant "圆",
        // probes row 2, splits "圆盒" -> wakes waiting edge -> Verified -> Satisfied!
        let mut d_b = empty_dual();
        d_b.m1.insert((1, 2), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
        d_b.m2.insert((2, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
        let atoms_b = [
            Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },    // 0: 踏
            Atom { row: Some(0), at: 0, slot: 10_001, channel: 2, vector: X }, // 1: 踏
            Atom { row: Some(2), at: 0, slot: 10_002, channel: 3, vector: X }, // 2: 圆盒
            Atom { row: Some(1), at: 0, slot: 10_003, channel: 4, vector: Y }, // 3: dormant 圆 (NO M1/M2!)
        ];
        let (tb, rb, cb, mut gb, qeb, mb, qb, sb) = static_fixture(
            &["踏响。", "圆池。", "圆盒亮。"],
            "踏？",
            &["圆盒"],
            &d_b,
            Some(&opening),
            &atoms_b,
            true,
        )?;
        gb.rows[0][0].grounded.push((shared_slot, X));
        gb.rows[0][qeb + 1].grounded.push((shared_slot, X));
        let mut stb = reread::Stats::default();
        let (_, rep_b, _) = explore::run_exploration_with_budget(
            &cb, &rb, &tb, "踏？", &gb, Some(&opening), &base_a, &qb, &sb, &base_a, &atoms_b,
            &[false; 3], &mb, &bank, 4, false, &mut stb,
        )?;
        let wbb = &rep_b.workbench;
        assert!(wbb.active_subgoal_probes >= 1 && wbb.wakeups_triggered >= 1, "{:?}", wbb.subgoals);
        assert_eq!(wbb.subgoals_satisfied, 1);
        assert!(wbb.subgoals.iter().any(|sg| sg.status == explore::SubGoalStatus::Satisfied && sg.satisfied_by_node.is_some()));
        Ok(())
    }

    #[test]
    fn no_learn_probe_r6_full_state_resume_2_plus_6_equals_8_and_weak_root_unlock() -> Result<()> {
        // Part A: 2 + 6 resume equals 8 continuous across EVERY single field of ExplorationState!
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d.m1.insert((1, 5), [scale3(Y, 7.0), [0.; 3], [0.; 3]]);
        d.m2.insert((2, 3), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d.m2.insert((3, 4), [scale3(X, 20.0), [0.; 3], [0.; 3]]);
        d.m2.insert((4, 6), [scale3(X, 10.0), [0.; 3], [0.; 3]]);
        d.m2.insert((5, 7), [[0.; 3], scale3(Y, 6.0), [0.; 3]]);
        d.m2.insert((6, 8), [scale3(Z, 5.0), [0.; 3], [0.; 3]]);
        let atoms = [
            Atom { row: None, at: 0, slot: 10_100, channel: 1, vector: X },
            Atom { row: Some(0), at: 0, slot: 10_101, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 10_102, channel: 3, vector: X },
            Atom { row: Some(2), at: 0, slot: 10_103, channel: 4, vector: X },
            Atom { row: Some(3), at: 0, slot: 10_104, channel: 5, vector: Y },
            Atom { row: Some(4), at: 0, slot: 10_105, channel: 6, vector: X },
            Atom { row: Some(4), at: 0, slot: 10_106, channel: 7, vector: Y },
            Atom { row: Some(5), at: 0, slot: 10_107, channel: 8, vector: Z },
        ];
        let (text, reader, cycle, mut g, qe, model, q_vec, s_vecs) = static_fixture(
            &["甲起。", "乙承。", "丙转。", "戊起。", "丁合。", "庚终。"],
            "根？",
            &[],
            &d,
            None,
            &atoms,
            true,
        )?;
        g.rows[0][0].grounded.push((10_201, X));
        g.rows[0][qe + 1].grounded.push((10_201, X));
        g.rows[0][0].grounded.push((10_202, Y));
        g.rows[3][qe + 1].grounded.push((10_202, Y));
        for (sl, v, ra, rb) in [
            (10_203, X, 0, 1),
            (10_204, X, 1, 2),
            (10_205, X, 2, 4),
            (10_206, Y, 3, 4),
            (10_207, Z, 4, 5),
        ] {
            g.rows[ra][qe + 1].grounded.push((sl, v));
            g.rows[rb][qe + 1].grounded.push((sl, v));
        }
        let base = [0.20, 0.20, 0.20, 0.20, 0.10, 0.10];
        let disp = vec![false; 6];
        let bank = consolidate::ConsolidatedBank::default();

        let mut st_full = explore::start_exploration(&d, &g, &base, &q_vec, &s_vecs, &atoms, &bank);
        let mut rs_full = reread::Stats::default();
        explore::resume_exploration(
            &mut st_full, &cycle, &reader, &text, "根？", &g, None, &base, 8, &mut rs_full,
        )?;
        let (bits_full, rep_full, _) = explore::finalize_exploration(
            &st_full, &cycle, &reader, &text, "根？", &g, &base, &q_vec, &s_vecs, &base, &atoms,
            &disp, &model, false, &mut rs_full,
        )?;

        let mut st_split = explore::start_exploration(&d, &g, &base, &q_vec, &s_vecs, &atoms, &bank);
        let mut rs_split = reread::Stats::default();
        explore::resume_exploration(
            &mut st_split, &cycle, &reader, &text, "根？", &g, None, &base, 2, &mut rs_split,
        )?;
        assert_eq!(st_split.completed_rounds, 2);
        assert_eq!(st_split.termination, explore::TerminationReason::BudgetReached);
        let _ = explore::finalize_exploration(
            &st_split, &cycle, &reader, &text, "根？", &g, &base, &q_vec, &s_vecs, &base, &atoms,
            &disp, &model, false, &mut rs_split,
        )?;
        explore::resume_exploration(
            &mut st_split, &cycle, &reader, &text, "根？", &g, None, &base, 6, &mut rs_split,
        )?;
        let (bits_split, rep_split, _) = explore::finalize_exploration(
            &st_split, &cycle, &reader, &text, "根？", &g, &base, &q_vec, &s_vecs, &base, &atoms,
            &disp, &model, false, &mut rs_split,
        )?;
        assert_exploration_state_eq(&st_full, &st_split);
        assert_eq!(bits_full, bits_split);
        assert_check_accounting(&rep_full);
        assert_check_accounting(&rep_split);
        assert_no_verified_reentry(&rep_split);

        // Part B: Strong-root PV# conflict & direct-hit failure unlock weak root (and bill peek!).
        let pv_slot = 10_900;
        let mut opening = blocks::Opening::empty_static();
        opening.meta.insert(
            pv_slot,
            blocks::RoomInfo {
                slot: pv_slot,
                label: "PV#0".into(),
                dim: "c".into(),
                members: vec!["甲".into(), "乙".into()],
            },
        );
        opening
            .qk_rooms
            .push((pv_slot, static_qk_room("PV#0", &[("甲", X), ("乙", scale3(X, -1.0))])));
        let mut d_w = empty_dual();
        d_w.m1.insert((1, 3), [scale3(X, 8.0), [0.; 3], [0.; 3]]); // strong 甲
        d_w.m1.insert((2, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]); // weak 乙
        d_w.m2.insert((3, 4), [scale3(X, 4.0), [0.; 3], [0.; 3]]); // 乙 -> 丙
        let atoms_w = [
            Atom { row: None, at: 0, slot: pv_slot, channel: 1, vector: X },    // 0: 甲
            Atom { row: None, at: 1, slot: 10_950, channel: 2, vector: X },     // 1: 乙
            Atom { row: Some(0), at: 0, slot: pv_slot, channel: 3, vector: X }, // 2: 乙
            Atom { row: Some(1), at: 0, slot: 10_951, channel: 4, vector: X },  // 3: 丙
        ];
        let (tw, rw, cw, mut gw, qew, mw, qw, sw) = static_fixture(
            &["乙起。", "丙终。"],
            "甲乙？",
            &[],
            &d_w,
            Some(&opening),
            &atoms_w,
            true,
        )?;
        gw.rows[0][qew + 1].grounded.push((10_950, X));
        gw.rows[0][qew + 1].grounded.push((10_951, X));
        let mut rsw = reread::Stats::default();
        let (_, rep_w, _) = explore::run_exploration_with_budget(
            &cw, &rw, &tw, "甲乙？", &gw, Some(&opening), &[0.2, 0.2], &qw, &sw, &[0.2, 0.2],
            &atoms_w, &[false, false], &mw, &bank, 4, false, &mut rsw,
        )?;
        assert!(rep_w.rounds.len() >= 2 && rep_w.falsified_edges_count == 1);
        assert!(rep_w.verified_paths.iter().any(|p| p.root_id == 1 && p.via_id == 2 && p.target_id == 3));
        assert_check_accounting(&rep_w);

        // Direct-hit failure on strong root unlocks weak root on the SAME relation_id.
        let mut d_dir = empty_dual();
        d_dir.m1.insert((1, 3), [scale3(X, 4.0), [0.; 3], [0.; 3]]);
        d_dir.m1.insert((2, 3), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
        let mut cw_dir = cw;
        cw_dir.dual = Some(d_dir.clone());
        let mw_dir = Model {
            ports: d_dir.with_relation_ports(),
            joint: None,
            strength: 1.0,
            consolidated: consolidate::ConsolidatedBank::default(),
        };
        let atoms_dir = &atoms_w[..3];
        let mut sw_dir = sw.clone();
        sw_dir[1] = ActiveDVec::default();
        let mut rsd = reread::Stats::default();
        let (_, rep_dir, _) = explore::run_exploration_with_budget(
            &cw_dir, &rw, &tw, "甲乙？", &gw, Some(&opening), &[0.2, 0.2], &qw, &sw_dir,
            &[0.2, 0.2], atoms_dir, &[false, false], &mw_dir, &bank, 4, false, &mut rsd,
        )?;
        assert!(rep_dir.verified_paths.iter().any(|p| p.is_direct_hop && p.root_id == 1 && p.target_id == 2));
        let round_first_sum: usize = rep_dir.rounds.iter().map(|r| r.first_checks).sum();
        assert!(rep_dir.total_first_checks > round_first_sum, "peek checks must be billed into total_first_checks");
        assert_check_accounting(&rep_dir);

        // Part C (B40): CandidateOnly (symmetric M2 fails role-swap while causal_independent is true)
        // MUST keep `gained_independent_path == false` and count in `candidate_causal_only_count`!
        let mut d_sym = empty_dual();
        d_sym.m1.insert((1, 2), [scale3(X, 6.0), [0.; 3], [0.; 3]]);
        d_sym.m1.insert((1, 3), [scale3(Y, 6.0), [0.; 3], [0.; 3]]);
        d_sym.m2.insert((2, 4), [scale3(X, 6.0), [0.; 3], [0.; 3]]);
        d_sym.m2_bwd.insert((4, 2), [scale3(X, 6.0), [0.; 3], [0.; 3]]); // symmetric!
        d_sym.m2.insert((3, 5), [[0.; 3], scale3(Y, 6.0), [0.; 3]]);
        d_sym.m2_bwd.insert((5, 3), [[0.; 3], scale3(Y, 6.0), [0.; 3]]); // symmetric!
        let atoms_sym = [
            Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },
            Atom { row: Some(0), at: 0, slot: 10_001, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 10_002, channel: 3, vector: Y },
            Atom { row: Some(2), at: 0, slot: 10_003, channel: 4, vector: X },
            Atom { row: Some(2), at: 0, slot: 10_004, channel: 5, vector: Y },
        ];
        let (ts, rs, cs, mut gs, qes, ms, qs, ss) = static_fixture(
            &["甲起。", "乙起。", "丙合。"],
            "根？",
            &[],
            &d_sym,
            None,
            &atoms_sym,
            true,
        )?;
        gs.rows[0][0].grounded.push((10_801, X));
        gs.rows[0][qes + 1].grounded.push((10_801, X));
        gs.rows[0][0].grounded.push((10_802, Y));
        gs.rows[1][qes + 1].grounded.push((10_802, Y));
        gs.rows[0][qes + 1].grounded.push((10_803, X));
        gs.rows[2][qes + 1].grounded.push((10_803, X));
        gs.rows[1][qes + 1].grounded.push((10_804, Y));
        gs.rows[2][qes + 1].grounded.push((10_804, Y));
        let mut rss = reread::Stats::default();
        let (_, rep_sym, _) = explore::run_exploration_with_budget(
            &cs, &rs, &ts, "根？", &gs, None, &[0.2, 0.2, 0.1], &qs, &ss, &[0.2, 0.2, 0.1],
            &atoms_sym, &[false; 3], &ms, &bank, 4, false, &mut rss,
        )?;
        assert_eq!(rep_sym.descent_verified_total, 0);
        assert!(rep_sym.causal_independent_pairs_count >= 1);
        assert_eq!(rep_sym.candidate_causal_only_count, rep_sym.causal_independent_pairs_count);
        assert!(!rep_sym.gained_independent_path, "CandidateOnly must NEVER set gained_independent_path");
        Ok(())
    }

    #[test]
    fn no_learn_probe_r4_third_path_background_cannot_fake_ab_independence() -> Result<()> {
        // R4: Branches A and B have zero M1 activation (base=0 <= tau1), while an unrelated
        // third path C drives a strong positive z2 signal on target row 3.
        // Counterfactual ablation MUST isolate A and B from C and reject `HigherStatus::Verified`!
        let mut d = empty_dual();
        d.m1.insert((1, 6), [scale3(Z, 8.0), [0.; 3], [0.; 3]]); // Path C only!
        d.m2.insert((6, 4), [[0.; 3], [0.; 3], scale3(X, 8.0)]); // C -> target X
        d.m2.insert((2, 4), [scale3(X, 8.0), [0.; 3], [0.; 3]]); // A -> target (no M1!)
        d.m2.insert((3, 5), [[0.; 3], scale3(Y, 8.0), [0.; 3]]); // B -> target (no M1!)
        let atoms = [
            Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },
            Atom { row: Some(0), at: 0, slot: 10_001, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 10_002, channel: 3, vector: Y },
            Atom { row: Some(2), at: 0, slot: 10_003, channel: 6, vector: Z }, // C
            Atom { row: Some(3), at: 0, slot: 10_004, channel: 4, vector: X },
            Atom { row: Some(3), at: 0, slot: 10_005, channel: 5, vector: Y },
        ];
        let (_, _, _, mut g, qe, _, q_vec, s_vecs) = static_fixture(
            &["甲。", "乙。", "丙。", "目标。"],
            "根？",
            &[],
            &d,
            None,
            &atoms,
            true,
        )?;
        g.rows[0][0].grounded.push((10_201, X));
        g.rows[0][qe + 1].grounded.push((10_201, X));
        g.rows[0][qe + 1].grounded.push((10_202, X));
        g.rows[3][qe + 1].grounded.push((10_202, X));
        g.rows[1][qe + 1].grounded.push((10_203, Y));
        g.rows[3][qe + 1].grounded.push((10_203, Y));

        let mk_p = |via_id, tgt_id, via_row, via_sl, via_ch, tgt_sl, tgt_ch, v3| explore::VerifiedPath {
            round: 1,
            root_id: 0,
            via_id,
            target_id: tgt_id,
            root: atoms[0],
            via: Atom { row: Some(via_row), at: 0, slot: via_sl, channel: via_ch, vector: v3 },
            target: Atom { row: Some(3), at: 0, slot: tgt_sl, channel: tgt_ch, vector: v3 },
            root_word: "根".into(),
            via_word: if via_row == 0 { "甲".into() } else { "乙".into() },
            target_word: "目".into(),
            direction: v3,
            gate: 0.5,
            weight: 0.5,
            relation_ids: vec![via_id, tgt_id],
            root_via_evidence: reread::EvidenceSource::SharedPriorBinding,
            via_target_evidence: reread::EvidenceSource::SharedPriorBinding,
            dir_align: 1.0,
            atoms_added_on_binding: 0,
            is_direct_hop: false,
            workbench_node_id: None,
            via_port_child_id: None,
        };
        let p_a = mk_p(1, 4, 0, 10_001, 2, 10_004, 4, X);
        let p_b = mk_p(2, 5, 1, 10_002, 3, 10_005, 5, Y);
        let base = [0.0; 4];
        let qk = reread::Detail::index_qk_rooms(None);
        let (hr_bg, _, _) = explore::verify_convergent_higher(
            0, 1, 0, &p_a, 1, &p_b, &d, &base, &q_vec, &s_vecs, &g, &qk,
        )
        .expect("pair should be evaluated");
        assert!(hr_bg.verification.background_z2 > 0.0, "Path C must supply background signal");
        assert!(!hr_bg.verification.without_a_survives && !hr_bg.verification.without_b_survives);
        assert!(!hr_bg.verification.causal_independent());
        assert_eq!(hr_bg.status, explore::HigherStatus::CandidateOnly);

        // Positive control: enable M1 for A and B -> both independently survive above background C!
        let mut d_ok = d.clone();
        d_ok.m1.insert((1, 2), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d_ok.m1.insert((1, 3), [scale3(Y, 8.0), [0.; 3], [0.; 3]]);
        let (hr_ok, _, _) = explore::verify_convergent_higher(
            1, 1, 0, &p_a, 1, &p_b, &d_ok, &base, &q_vec, &s_vecs, &g, &qk,
        )
        .expect("pair should be evaluated");
        assert!(hr_ok.verification.causal_independent(), "{:?}", hr_ok.verification);
        assert_eq!(hr_ok.status, explore::HigherStatus::Verified, "{:?}", hr_ok.verification);
        Ok(())
    }

    #[test]
    fn no_learn_probe_turn12_multi_proof_dual_root_and_resumable_recall() -> Result<()> {
        let base = [0.20, 0.20, 0.20, 0.20, 0.10];
        let disp = vec![false; 5];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let (t1, r1, c1, g1, _, m1, q1, s1, a1) =
            build_static_4tier_passage(&["风起。", "云涌。", "雨落。", "雷鸣。", "润土。"])?;
        let mut st1 = reread::Stats::default();
        let (_, rep1, _) = explore::run_exploration_with_budget(
            &c1, &r1, &t1, "根？", &g1, None, &base, &q1, &s1, &base, &a1, &disp, &m1, &empty_bank,
            8, false, &mut st1,
        )?;
        let (t2, r2, c2, g2, _, m2, q2, s2, a2) =
            build_static_4tier_passage(&["春暖。", "冰融。", "溪涨。", "燕归。", "草青。"])?;
        let mut st2 = reread::Stats::default();
        let (_, rep2, _) = explore::run_exploration_with_budget(
            &c2, &r2, &t2, "根？", &g2, None, &base, &q2, &s2, &base, &a2, &disp, &m2, &empty_bank,
            8, false, &mut st2,
        )?;
        let mut witnesses = Vec::new();
        for (title, rep) in [("篇甲", &rep1), ("篇乙", &rep2)] {
            for hr in &rep.higher_relations {
                if let Some(w) = consolidate::LearningWitness::from_higher_with_workbench(
                    title, hr, &rep.workbench.nodes,
                ) {
                    witnesses.push(w);
                }
            }
        }
        let bank = consolidate::ConsolidatedBank::consolidate(&witnesses);
        assert_eq!(bank.len(), 1);
        let entry = &bank.entries[0];

        let (t3, r3, c3, g3, d3, _, q3, s3, a3) =
            build_static_4tier_passage(&["火起。", "水沸。", "汽升。", "盖动。", "壶响。"])?;
        let elig3: BTreeSet<usize> = (1..a3.len()).collect();

        // --- Subtest A (Turn-12 #2 / B37): Same-channel dual-root [0, 1] replay consistency ---
        let r_a = Atom { row: None, at: 0, slot: 10_100, channel: 1, vector: X };
        let r_b = Atom { row: None, at: 0, slot: 10_300, channel: 1, vector: Y };
        let mut d_dual = d3.clone();
        // M1(1, 5) responds strictly to Y (row 1), never X (row 0).
        d_dual.m1.insert((1, 5), [[0.; 3], scale3(Y, 7.0), [0.; 3]]);
        let mut a_dual = vec![r_a, r_b];
        a_dual.extend_from_slice(&a3[1..]);
        let (_, _, _, mut g_dual, qe_d, _, q_dual, s_dual) = static_fixture(
            &["火起。", "水沸。", "汽升。", "盖动。", "壶响。"],
            "根？", &[], &d_dual, None, &a_dual, true,
        )?;
        attach_4tier_bindings(&mut g_dual, qe_d, 0);
        let st_dual = explore::start_exploration(&d_dual, &g_dual, &base, &q_dual, &s_dual, &a_dual, &bank);
        assert_eq!(st_dual.consolidated_hits.len(), 1);
        assert_eq!(st_dual.consolidated_hits[0].root_ids, [0, 1]);
        let cd_id = st_dual.wb.nodes.iter()
            .find(|n| n.source == explore::RelationSource::Consolidated)
            .unwrap()
            .id;
        assert!(st_dual.wb.verify_recursive_descent(cd_id, &d_dual, &g_dual, None).verified);
        let rep_ok_a = st_dual.wb.evaluate_dag_node(
            cd_id, &d_dual, &base, &q_dual.lex_seq, st_dual.wb.nodes[cd_id].premise_root, &BTreeSet::new(),
        );
        assert!(
            rep_ok_a.nomination_matches_forward && rep_ok_a.nomination_weight > 0.0 && rep_ok_a.causal_activation > 0.0,
            "same-channel dual-root replay with premise_root must match forward: {rep_ok_a:?}"
        );
        let rep_ok_b = st_dual.wb.evaluate_dag_node(
            cd_id, &d_dual, &base, &q_dual.lex_seq, Some(r_b), &BTreeSet::new(),
        );
        assert!(rep_ok_b.nomination_matches_forward, "replay with r_b must match forward: {rep_ok_b:?}");
        // Separate per-root-ID ablations collapse to 0 even when base_scores > tau1!
        for ablated_rid in [0usize, 1usize] {
            let r_abl = st_dual.wb.evaluate_dag_node(
                cd_id, &d_dual, &[0.6; 5], &q_dual.lex_seq, Some(r_a), &BTreeSet::from([ablated_rid]),
            );
            assert_eq!((r_abl.nomination_weight, r_abl.causal_activation), (0.0, 0.0), "ablate root {ablated_rid}");
        }
        // Explicit per-root-ID overrides: replacing 0 with Y, 1 with X, reversing either, or setting None -> 0!
        let mut rev_a = r_a;
        rev_a.vector = scale3(X, -1.0);
        let mut rev_b = r_b;
        rev_b.vector = scale3(Y, -1.0);
        for ov in [
            BTreeMap::from([(0, Some(r_b))]),
            BTreeMap::from([(1, Some(r_a))]),
            BTreeMap::from([(0, Some(rev_a))]),
            BTreeMap::from([(1, Some(rev_b))]),
            BTreeMap::from([(0, None)]),
            BTreeMap::from([(1, None)]),
        ] {
            let r_ov = st_dual.wb.evaluate_dag_node_with_root_overrides(
                cd_id, &d_dual, &[0.6; 5], &q_dual.lex_seq, None, &ov, &BTreeSet::new(),
            );
            assert_eq!((r_ov.nomination_weight, r_ov.causal_activation), (0.0, 0.0), "override {ov:?}");
        }
        // Single-atom `active_root` reversal matched by unique `(row, at, slot)` also collapses to 0!
        for rev in [rev_a, rev_b] {
            let r_rev = st_dual.wb.evaluate_dag_node(
                cd_id, &d_dual, &[0.6; 5], &q_dual.lex_seq, Some(rev), &BTreeSet::new(),
            );
            assert_eq!((r_rev.nomination_weight, r_rev.causal_activation), (0.0, 0.0));
        }

        // --- Subtest B (Turn-12 #3 / B39): Multi-valid-root order invariance ---
        let r_strong = Atom { row: None, at: 0, slot: 10_100, channel: 1, vector: X };
        let r_weak = Atom { row: None, at: 0, slot: 10_300, channel: 1, vector: [0.6, 0.8, 0.0] };
        let mut d_mv = d3.clone();
        d_mv.m2.insert((6, 8), [scale3(X, 2.0), [0.; 3], [0.; 3]]); // successor port F(ch6) -> Z(ch8)
        let z_atom = Atom { row: Some(5), at: 0, slot: 10_108, channel: 8, vector: X };
        let run_mv = |weak_first: bool| -> Result<(Vec<(usize, usize, u64)>, f64, f64)> {
            let mut a_mv = if weak_first { vec![r_weak, r_strong] } else { vec![r_strong, r_weak] };
            a_mv.extend_from_slice(&a3[1..]);
            a_mv.push(z_atom);
            let (_, _, _, mut g_mv, qe_mv, _, q_mv, s_mv) = static_fixture(
                &["火起。", "水沸。", "汽升。", "盖动。", "壶响。", "客来。"],
                "根？", &[], &d_mv, None, &a_mv, true,
            )?;
            attach_4tier_bindings(&mut g_mv, qe_mv, 0);
            let mut st_mv = explore::start_exploration(&d_mv, &g_mv, &base, &q_mv, &s_mv, &a_mv, &bank);
            let mut sigs: Vec<(usize, usize, u64)> = st_mv.wb.nodes.iter()
                .filter(|n| n.source == explore::RelationSource::Consolidated)
                .map(|n| {
                    let p = n.consolidated_proof.as_ref().unwrap();
                    (p.root_a.slot, p.root_b.slot, n.premise_weight.to_bits())
                })
                .collect();
            sigs.sort();
            let rp_all = explore::propose_from_workbench(&d_mv, &q_mv, &st_mv.wb, &BTreeSet::new());
            let top_w = rp_all.proposals.iter()
                .filter(|p| p.target.slot == 10_108)
                .map(|p| p.weight())
                .fold(0.0f64, f64::max);
            // Revoke all consolidated nodes using the strong root -> weak-only node MUST remain active!
            let strong_cids: Vec<usize> = st_mv.wb.nodes.iter()
                .filter(|n| {
                    n.source == explore::RelationSource::Consolidated
                        && n.consolidated_proof.as_ref().is_some_and(|p| p.root_a.slot == 10_100 || p.root_b.slot == 10_100)
                })
                .map(|n| n.id)
                .collect();
            for cid in strong_cids {
                st_mv.wb.revoke_consolidated_node(cid);
            }
            let rp_weak = explore::propose_from_workbench(&d_mv, &q_mv, &st_mv.wb, &BTreeSet::new());
            let weak_w = rp_weak.proposals.iter()
                .filter(|p| p.target.slot == 10_108)
                .map(|p| p.weight())
                .fold(0.0f64, f64::max);
            Ok((sigs, top_w, weak_w))
        };
        let (sigs_w, top_w, weak_after_w) = run_mv(true)?;
        let (sigs_s, top_s, weak_after_s) = run_mv(false)?;
        assert_eq!(sigs_w.len(), 4, "all 4 distinct (root_a, root_b) bindings must be preserved");
        assert_eq!(sigs_w, sigs_s, "bound-root weight multiset must be invariant to root enumeration order");
        assert_eq!(top_w.to_bits(), top_s.to_bits(), "top nominated successor weight must be order-invariant");
        assert_eq!(weak_after_w.to_bits(), weak_after_s.to_bits(), "surviving weak-root weight must be order-invariant");
        assert!(top_w > weak_after_w * 1.2 && weak_after_w > 0.0, "strong={top_w} weak={weak_after_w}");

        // --- Subtest C (Turn-12 #4A / B39/R6): Exact-progress memoized recall (10 vs 9 vs 1) ---
        let (h10, st10) = bank.recall_on_passage_with_budget(
            &d3, &g3, &a3, &elig3, 10, &mut consolidate::RecallCursor::default(),
        );
        assert_eq!(h10.len(), 1);
        assert_eq!(st10.checks, 10);
        assert!(!st10.budget_exhausted);

        let mut cur9 = consolidate::RecallCursor::default();
        let (h9_1, s9_1) = bank.recall_on_passage_with_budget(&d3, &g3, &a3, &elig3, 9, &mut cur9);
        assert!(h9_1.is_empty() && s9_1.checks == 9 && s9_1.budget_exhausted && s9_1.incomplete_entry_ids == vec![entry.id]);
        let (h9_2, s9_2) = bank.recall_on_passage_with_budget(&d3, &g3, &a3, &elig3, 9, &mut cur9);
        assert_eq!(h9_2.len(), 1, "second budget=9 call must finish cleanly without looping");
        assert_eq!(s9_2.checks, 1, "already-checked 9 interactions must not be re-charged");
        assert!(!s9_2.budget_exhausted && s9_2.incomplete_entry_ids.is_empty());

        let mut cur1 = consolidate::RecallCursor::default();
        let mut hits1 = 0usize;
        let mut checks1 = 0usize;
        let mut calls1 = 0usize;
        loop {
            let (hc, sc) = bank.recall_on_passage_with_budget(&d3, &g3, &a3, &elig3, 1, &mut cur1);
            hits1 += hc.len();
            checks1 += sc.checks;
            calls1 += 1;
            if !sc.budget_exhausted || calls1 > 20 {
                break;
            }
        }
        assert_eq!((calls1, checks1, hits1), (10, 10, 1), "even budget=1 must advance strictly 1 check/call");

        // --- Subtest D (Turn-12 #4B / R6): ExplorationState cursor resume (48x48 copies + tight budget) ---
        let mut a_dup = a3.clone();
        for k in 0..48 {
            a_dup.push(Atom { row: Some(0), at: 0, slot: 20_000 + k, channel: 2, vector: X });
            a_dup.push(Atom { row: Some(1), at: 0, slot: 21_000 + k, channel: 3, vector: X });
        }
        let (t_dup, r_dup, c_dup, mut g_dup, qe_dup, _, q_dup, s_dup) = static_fixture(
            &["火起。", "水沸。", "汽升。", "盖动。", "壶响。"],
            "根？", &[], &d3, None, &a_dup, true,
        )?;
        attach_4tier_bindings(&mut g_dup, qe_dup, 0);
        let mut st_res = explore::start_exploration(&d3, &g_dup, &base, &q_dup, &s_dup, &a_dup, &bank);
        assert!(st_res.recall_budget_exhausted && st_res.incomplete_recall_entry_ids == vec![entry.id]);
        assert_eq!(st_res.consolidated_hits.len(), 1);
        let checks_start = st_res.consolidation_recall_checks;
        let mut sr_res = reread::Stats::default();
        explore::resume_exploration(&mut st_res, &c_dup, &r_dup, &t_dup, "根？", &g_dup, None, &base, 4, &mut sr_res)?;
        assert!(!st_res.recall_budget_exhausted && st_res.incomplete_recall_entry_ids.is_empty(), "resume_exploration must drain saved recall cursor");
        assert!(st_res.consolidation_recall_checks > checks_start, "recall checks must advance past {checks_start}");
        let st_full = explore::start_exploration_with_recall_budget(&d3, &g_dup, &base, &q_dup, &s_dup, &a_dup, &bank, 100_000);
        assert!(!st_full.recall_budget_exhausted);
        assert_eq!(st_res.consolidated_hits.len(), st_full.consolidated_hits.len());
        assert_eq!(st_res.consolidation_recall_checks, st_full.consolidation_recall_checks);

        // Tight chunk budget on clean Passage 3 resumes and lands the hit inside round 1.
        let mut st_tight = explore::start_exploration_with_recall_budget(&d3, &g3, &base, &q3, &s3, &a3, &bank, 6);
        assert!(st_tight.consolidated_hits.is_empty() && st_tight.recall_budget_exhausted);
        let mut sr_tight = reread::Stats::default();
        explore::resume_exploration(&mut st_tight, &c3, &r3, &t3, "根？", &g3, None, &base, 2, &mut sr_tight)?;
        assert!(!st_tight.recall_budget_exhausted && st_tight.consolidated_hits.len() == 1);
        assert_eq!(st_tight.consolidation_recall_checks, 16, "10 recall checks + 6 weight-replay checks");

        // --- Subtest E (Turn-12 #5 / B39/R7): Shared-coverage revocation in BOTH orders ---
        let mut a_cov = a3.clone();
        a_cov.push(Atom { row: Some(4), at: 1, slot: 10_115, channel: 6, vector: X }); // F2
        a_cov.push(Atom { row: Some(4), at: 1, slot: 10_116, channel: 7, vector: Y }); // I2
        let (_, _, _, mut g_cov, qe_cov, _, q_cov, s_cov) = static_fixture(
            &["火起。", "水沸。", "汽升。", "盖动。", "壶响。"],
            "根？", &[], &d3, None, &a_cov, true,
        )?;
        attach_4tier_bindings(&mut g_cov, qe_cov, 0);
        // Distinct shared bindings for F2/I2 at row 4 offset 1 (without aliasing offset 0).
        g_cov.rows[2][qe_cov + 1].grounded.push((10_215, X));
        g_cov.rows[4][qe_cov + 2].grounded.push((10_215, X));
        g_cov.rows[3][qe_cov + 1].grounded.push((10_216, Y));
        g_cov.rows[4][qe_cov + 2].grounded.push((10_216, Y));
        let st_cov = explore::start_exploration(&d3, &g_cov, &base, &q_cov, &s_cov, &a_cov, &bank);
        let cids: Vec<usize> = st_cov.wb.nodes.iter()
            .filter(|n| n.source == explore::RelationSource::Consolidated)
            .map(|n| n.id)
            .collect();
        assert_eq!(cids.len(), 2, "expected 2 consolidated nodes sharing lower dependencies: {cids:?}");
        for (first, second) in [(cids[0], cids[1]), (cids[1], cids[0])] {
            let mut wb_c = st_cov.wb.clone();
            let cov1: BTreeSet<usize> = wb_c.nodes[first].premises.iter().copied().collect();
            let cov2: BTreeSet<usize> = wb_c.nodes[second].premises.iter().copied().collect();
            let shared: BTreeSet<usize> = cov1.intersection(&cov2).copied().collect();
            let only1: BTreeSet<usize> = cov1.difference(&cov2).copied().collect();
            let only2: BTreeSet<usize> = cov2.difference(&cov1).copied().collect();
            assert!(!shared.is_empty() && !only1.is_empty() && !only2.is_empty());

            let r1_ids: BTreeSet<usize> = wb_c.revoke_consolidated_node(first).into_iter().collect();
            assert_eq!(r1_ids, only1, "revoking {first} must release ONLY its exclusive nodes");
            assert!(!wb_c.nodes[first].can_serve_as_premise && wb_c.nodes[second].can_serve_as_premise);
            for &sid in shared.iter().chain(only2.iter()) {
                assert!(!wb_c.nodes[sid].can_compete, "shared/other node {sid} must stay covered while {second} is active");
            }
            for &eid in &only1 {
                assert!(wb_c.nodes[eid].can_compete, "exclusive node {eid} must return to competition");
            }
            // Double revoke is a safe no-op!
            assert!(wb_c.revoke_consolidated_node(first).is_empty());
            // Remaining consolidated node still replays cleanly!
            assert!(wb_c.evaluate_dag_node(second, &d3, &base, &q_cov.lex_seq, Some(a_cov[0]), &BTreeSet::new()).nomination_matches_forward);

            let r2_ids: BTreeSet<usize> = wb_c.revoke_consolidated_node(second).into_iter().collect();
            let expected_r2: BTreeSet<usize> = shared.union(&only2).copied().collect();
            assert_eq!(r2_ids, expected_r2, "revoking last coverer {second} must release shared + its exclusive nodes");
            for &nid in &expected_r2 {
                assert!(wb_c.nodes[nid].can_compete);
            }
        }
        Ok(())
    }

    #[test]
    fn no_learn_probe_turn13_proof_lifecycle_revocation_and_witness_invariance() -> Result<()> {
        let base5 = [0.20, 0.20, 0.20, 0.20, 0.10];
        let disp5 = vec![false; 5];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let (t1, r1, c1, g1, _, m1, q1, s1, a1) =
            build_static_4tier_passage(&["风起。", "云涌。", "雨落。", "雷鸣。", "润土。"])?;
        let mut st1 = reread::Stats::default();
        let (_, rep1, _) = explore::run_exploration_with_budget(
            &c1, &r1, &t1, "根？", &g1, None, &base5, &q1, &s1, &base5, &a1, &disp5, &m1,
            &empty_bank, 8, false, &mut st1,
        )?;
        let (t2, r2, c2, g2, _, m2, q2, s2, a2) =
            build_static_4tier_passage(&["春暖。", "冰融。", "溪涨。", "燕归。", "草青。"])?;
        let mut st2 = reread::Stats::default();
        let (_, rep2, _) = explore::run_exploration_with_budget(
            &c2, &r2, &t2, "根？", &g2, None, &base5, &q2, &s2, &base5, &a2, &disp5, &m2,
            &empty_bank, 8, false, &mut st2,
        )?;
        let mut witnesses = Vec::new();
        for (title, rep) in [("篇甲", &rep1), ("篇乙", &rep2)] {
            for hr in &rep.higher_relations {
                if let Some(w) = consolidate::LearningWitness::from_higher_with_workbench(
                    title, hr, &rep.workbench.nodes,
                ) {
                    witnesses.push(w);
                }
            }
        }
        let bank = consolidate::ConsolidatedBank::consolidate(&witnesses);
        assert_eq!(bank.len(), 1);
        let (_, _, _, _, d3, _, _, _, a3) =
            build_static_4tier_passage(&["火起。", "水沸。", "汽升。", "盖动。", "壶响。"])?;

        // Helper matching Turn-13 #1 & #2 fixture: K -> Z ("客来。", row 5, ch 8) and K -> W ("雾散。", row 6, ch 9).
        let build_zw = |w_z: f64, w_w: f64, pv_mode: u8, add_alt_p: bool| {
            // pv_mode: 0 = none, 1 = RootTarget ("根" vs "雾") on slot 10_109, 2 = RootVia ("根" vs "壶") on slot 10_109
            let mut dd = d3.clone();
            dd.m2.insert((6, 8), [scale3(X, w_z), [0.; 3], [0.; 3]]);
            dd.m2.insert((6, 9), [scale3(X, w_w), [0.; 3], [0.; 3]]);
            if add_alt_p {
                dd.m1.insert((1, 10), [scale3(X, 1.0), [0.; 3], [0.; 3]]);
                dd.m2.insert((10, 8), [scale3(X, 1.0), [0.; 3], [0.; 3]]);
            }
            let mut ats = a3.clone();
            let z_id = ats.len();
            ats.push(Atom { row: Some(5), at: 0, slot: 10_108, channel: 8, vector: X }); // Z: 客
            let w_id = ats.len();
            ats.push(Atom { row: Some(6), at: 0, slot: 10_109, channel: 9, vector: X }); // W: 雾
            if add_alt_p {
                ats.push(Atom { row: Some(0), at: 1, slot: 10_400, channel: 10, vector: X }); // P: 起
            }
            let mut op = blocks::Opening::empty_static();
            if pv_mode == 1 {
                op.meta.insert(10_109, blocks::RoomInfo { slot: 10_109, label: "PV#W".into(), dim: "c".into(), members: vec!["根".into(), "雾".into()] });
                op.qk_rooms.push((10_109, static_qk_room("PV#W", &[("根", X), ("雾", scale3(X, -1.0))])));
            } else if pv_mode == 2 {
                op.meta.insert(10_109, blocks::RoomInfo { slot: 10_109, label: "PV#K".into(), dim: "c".into(), members: vec!["根".into(), "壶".into()] });
                op.qk_rooms.push((10_109, static_qk_room("PV#K", &[("根", X), ("壶", scale3(X, -1.0))])));
            }
            let lns = ["火起。", "水沸。", "汽升。", "盖动。", "壶响。", "客来。", "雾散。"];
            let (tx, rd, cy, mut gg, qe, mut mm, qv, sv) =
                static_fixture(&lns, "根？", &[], &dd, Some(&op), &ats, true).unwrap();
            attach_4tier_bindings(&mut gg, qe, 0);
            // Shared room binding K ("壶", row 4 at=0) <-> Z ("客", row 5 at=0).
            gg.rows[4][qe + 1].grounded.push((10_301, X));
            gg.rows[5][qe + 1].grounded.push((10_301, X));
            if add_alt_p {
                gg.rows[0][0].grounded.push((10_401, X));
                gg.rows[0][qe + 2].grounded.push((10_401, X));
                gg.rows[0][qe + 2].grounded.push((10_402, X));
                gg.rows[5][qe + 1].grounded.push((10_402, X));
            }
            // Port lifting verified Z message channel (2 * 8 + 1 = 17).
            mm.ports.m1.insert((2, 17), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
            let base = [0.20, 0.20, 0.20, 0.20, 0.10, 0.25, 0.10];
            (tx, rd, cy, gg, op, dd, mm, qv, sv, ats, base, z_id, w_id)
        };

        // --- Subtest 1 (Turn-13 #1 / B36/B39): Sideline RootTarget conflict K -> W must NOT revoke intact K ---
        for (w_z, w_w) in [(4.0, 2.0), (2.0, 4.0)] {
            let (tx, rd, cy, gg, op, dd, mm, qv, sv, ats, base, z_id, _w_id) = build_zw(w_z, w_w, 1, false);
            let mut st = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &bank);
            let k_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap().id;
            let mut rs = reread::Stats::default();
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, Some(&op), &base, 1, &mut rs)?;
            assert_eq!(st.wb.nodes[k_id].status, explore::RelationLifecycle::Consolidated, "sideline RootTarget conflict must keep intact K active ({w_z},{w_w})");
            assert!(st.wb.is_node_currently_active(k_id));
            assert!(st.falsified_edges.len() >= 1, "conflicting edge K -> W must still be falsified");
            let z_der = st.wb.nodes.iter().find(|n| {
                n.source == explore::RelationSource::DerivedRelation
                    && n.derivation.as_ref().is_some_and(|d| d.target_node_id == z_id)
            });
            assert!(z_der.is_some_and(|n| n.status == explore::RelationLifecycle::Verified && n.can_serve_as_premise), "K -> Z must stay Verified ({w_z},{w_w})");
            let (acc, rep, vrep) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
            )?;
            // B51: 4 equivalent bound branch messages from active 4-tier K + 1 message from K -> Z.
            assert_eq!(vrep.messages.len(), 5);
            assert!(acc[5], "valid K -> Z must be accepted despite sideline W conflict ({w_z},{w_w})");
            assert_check_accounting(&rep);
        }

        // --- Subtest 2A (Turn-13 #2): Genuine RootVia conflict revokes K; within-batch order (4,2) vs (2,4) is invariant ---
        for (w_z, w_w) in [(4.0, 2.0), (2.0, 4.0)] {
            let (tx, rd, cy, gg, op, dd, mm, qv, sv, ats, base, z_id, _w_id) = build_zw(w_z, w_w, 2, false);
            let mut st = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &bank);
            let k_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap().id;
            let mut rs = reread::Stats::default();
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, Some(&op), &base, 1, &mut rs)?;
            assert_eq!(st.wb.nodes[k_id].status, explore::RelationLifecycle::Falsified, "RootVia must revoke K ({w_z},{w_w})");
            assert!(!st.wb.nodes[k_id].can_serve_as_premise);
            assert!(!st.wb.is_node_currently_active(k_id));
            let active_z = st.wb.nodes.iter().any(|n| {
                n.source == explore::RelationSource::DerivedRelation
                    && n.derivation.as_ref().is_some_and(|d| d.target_node_id == z_id)
                    && (n.status == explore::RelationLifecycle::Verified || n.can_serve_as_premise)
            });
            assert!(!active_z, "revoked K must NOT leak an active Verified K -> Z in either order ({w_z},{w_w})");
            assert!(st.wb.nodes[z_id].can_compete, "unverified Z leaf must remain eligible for other premises ({w_z},{w_w})");
            let (acc, rep, vrep) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
            )?;
            // B52: Because `PV#K` ("根" vs "壶") is attached to `gg` before round 1, `K` is revoked
            // up front and leaves 0 `K` / `K->Z` / `->壶(row 4)` messages (only the innocent
            // released leaf edge `A(10101)->B(10102)` on rows 0->1 may verify in round 1).
            let k_or_z_msgs: Vec<_> = vrep
                .messages
                .iter()
                .map(|&i| &vrep.proposals[i])
                .filter(|p| p.via.row == Some(4) || p.target.row == Some(4) || p.target.row == Some(5))
                .map(|p| (p.via.row, p.via.slot, p.target.row, p.target.slot))
                .collect();
            assert!(k_or_z_msgs.is_empty(), "revoked K must leave 0 K/Z messages ({w_z},{w_w}): {k_or_z_msgs:?}");
            assert!(rep.verified_paths.iter().all(|p| p.via_id != k_id && p.target_id != z_id && p.target.row != Some(4)));
            assert!(!acc[5] && (rep.after[5] - 0.25).abs() <= 1e-9, "Z must stay at base 0.25 ({w_z},{w_w})");
            assert_check_accounting(&rep);
        }

        // --- Subtest 2B (Turn-13 #2): Post-verification revocation blocks finalize_exploration (disputed & undisputed),
        // preserves historical audit trail, marks DagReplay/descent inactive, and spares Z if independent P -> Z exists ---
        {
            let (tx, rd, cy, gg, op, dd, mm, qv, sv, ats, base, z_id, _) = build_zw(4.0, 0.0, 0, false);
            let mut st = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &bank);
            let k_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap().id;
            let mut rs = reread::Stats::default();
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, Some(&op), &base, 1, &mut rs)?;
            let (acc_before, rep_before, vrep_before) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
            )?;
            assert!(acc_before[5] && rep_before.after[5] > 0.5 && vrep_before.messages.len() == 5);

            // Directly revoke K on the workbench (without running another round!).
            st.wb.revoke_consolidated_node(k_id);
            let d_z = st.wb.nodes.iter().find(|n| {
                n.source == explore::RelationSource::DerivedRelation
                    && n.derivation.as_ref().is_some_and(|d| d.target_node_id == z_id)
            }).unwrap();
            assert_eq!(d_z.status, explore::RelationLifecycle::Falsified);
            assert!(!d_z.can_serve_as_premise);
            assert!(st.wb.nodes[z_id].can_compete, "sole-proof target Z must return to competition");
            // Historical operator replay still reports K's weight, while `currently_active` is false!
            let rep_k = st.wb.evaluate_dag_node(k_id, &dd, &base, &qv.lex_seq, Some(ats[0]), &BTreeSet::new());
            assert!(rep_k.nomination_weight > 0.0 && !rep_k.currently_active);
            let desc_k = st.wb.verify_recursive_descent(k_id, &dd, &gg, None);
            assert!(!desc_k.currently_active && !desc_k.verified);

            for disp in [[true; 7], [false; 7]] {
                let (acc_after, rep_after, vrep_after) = explore::finalize_exploration(
                    &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &disp, &mm, false, &mut rs,
                )?;
                assert!(vrep_after.messages.is_empty(), "revoked path must not emit report messages (disp={})", disp[0]);
                assert!(rep_after.verified_paths.is_empty());
                assert_eq!(rep_after.historical_verified_paths.len(), 1, "audit trail must remain intact");
                assert!(!acc_after[5] && (rep_after.after[5] - 0.25).abs() <= 1e-9);
                assert!(rep_after.recursive_descents.iter().all(|t| !t.verified));
                assert_check_accounting(&rep_after);
            }
        }
        // Independent alternative proof P -> Z survives when K is revoked!
        {
            let (tx, rd, cy, gg, op, dd, mm, qv, sv, ats, base, z_id, _) = build_zw(4.0, 0.0, 0, true);
            let mut st = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &bank);
            let k_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap().id;
            let mut rs = reread::Stats::default();
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, Some(&op), &base, 4, &mut rs)?;
            st.revoke_consolidated(k_id);
            let active_z_derivs: Vec<_> = st.wb.nodes.iter().filter(|n| {
                n.source == explore::RelationSource::DerivedRelation
                    && n.derivation.as_ref().is_some_and(|d| d.target_node_id == z_id)
                    && st.wb.is_node_currently_active(n.id)
            }).collect();
            assert_eq!(active_z_derivs.len(), 1, "independent P -> Z must remain active after revoking K");
            assert!(!st.wb.nodes[z_id].can_compete, "Z must stay retired while P -> Z still justifies it");
            let (acc_alt, rep_alt, vrep_alt) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
            )?;
            assert!(acc_alt[5] && !vrep_alt.messages.is_empty(), "Z must stay accepted via independent P -> Z");
            assert!(rep_alt.higher_relations.iter().all(|h| h.status != explore::HigherStatus::Verified), "any ConvergentHigher relying on K must be Revoked");
            assert_eq!(rep_alt.descent_verified_total, 0);
            assert!(!rep_alt.gained_independent_path);
            assert_check_accounting(&rep_alt);
        }

        // --- Subtest 3 (Turn-13 #3 / B39): Same-root intermediate alternative witnesses A vs A' ---
        let mut d_alt = d3.clone();
        d_alt.m2.insert((6, 8), [scale3(X, 2.0), [0.; 3], [0.; 3]]);
        let z_atom = Atom { row: Some(5), at: 0, slot: 10_108, channel: 8, vector: X };
        let lns6 = ["火起。", "水沸。", "汽升。", "盖动。", "壶响。", "客来。"];
        let eval_a_cfg = |a_slot: Option<usize>, ap_slot: Option<usize>| -> Result<(Vec<u64>, f64, explore::ExplorationState, ActiveDVec)> {
            let mut ats = vec![a3[0]]; // R
            if let Some(sl) = a_slot {
                ats.push(Atom { row: Some(0), at: 0, slot: sl, channel: 2, vector: X });
            }
            if let Some(sl) = ap_slot {
                ats.push(Atom { row: Some(0), at: 0, slot: sl, channel: 2, vector: [0.6, 0.8, 0.0] });
            }
            ats.extend_from_slice(&a3[2..]); // B, D, H, F, I
            ats.push(z_atom);
            let (_, _, _, mut gg, qe_alt, _, qv, sv) = static_fixture(&lns6, "根？", &[], &d_alt, None, &ats, true)?;
            attach_4tier_bindings(&mut gg, qe_alt, 0);
            let st = explore::start_exploration(&d_alt, &gg, &base5, &qv, &sv, &ats, &bank);
            let weights_bits: Vec<u64> = st.wb.nodes.iter()
                .filter(|n| n.source == explore::RelationSource::Consolidated)
                .map(|n| n.premise_weight.to_bits())
                .collect();
            let rp = explore::propose_from_workbench(&d_alt, &qv, &st.wb, &BTreeSet::new());
            let top_z = rp.proposals.iter()
                .filter(|p| p.target.slot == 10_108)
                .map(|p| p.weight())
                .fold(0.0f64, f64::max);
            Ok((weights_bits, top_z, st, qv))
        };
        let (ws_only_a, tz_a, _, _) = eval_a_cfg(Some(10_101), None)?;
        let (ws_only_ap, tz_ap, _, _) = eval_a_cfg(None, Some(10_001))?;
        assert_eq!(ws_only_a.len(), 1);
        assert_eq!(ws_only_ap.len(), 1);
        assert!(f64::from_bits(ws_only_a[0]) > f64::from_bits(ws_only_ap[0]) * 3.0);

        let (ws_small, tz_small, mut st_both, qv_both) = eval_a_cfg(Some(10_101), Some(10_001))?;
        let (ws_large, tz_large, _, _) = eval_a_cfg(Some(10_101), Some(20_001))?;
        let (ws_renum, tz_renum, _, _) = eval_a_cfg(Some(90_002), Some(90_001))?;
        assert_eq!(ws_small.len(), 2, "both A and A' witnesses must coexist");
        assert_eq!(ws_small, ws_large, "hit order and weights must be invariant to slot renumbering (10001 vs 20001)");
        assert_eq!(ws_small, ws_renum, "hit order and weights must be invariant to consistent slot renumbering");
        assert_eq!(tz_small.to_bits(), tz_a.to_bits(), "strong A weight must govern top successor nomination");
        assert_eq!(tz_large.to_bits(), tz_a.to_bits());
        assert_eq!(tz_renum.to_bits(), tz_a.to_bits());

        // Revoke strong K_A -> weak K_A' takes over immediately; shared leaves stay covered until K_A' is revoked!
        let k_strong = st_both.wb.nodes.iter()
            .find(|n| n.source == explore::RelationSource::Consolidated && n.premise_weight.to_bits() == ws_only_a[0])
            .unwrap().id;
        let k_weak = st_both.wb.nodes.iter()
            .find(|n| n.source == explore::RelationSource::Consolidated && n.premise_weight.to_bits() == ws_only_ap[0])
            .unwrap().id;
        let cov_s: BTreeSet<usize> = st_both.wb.nodes[k_strong].premises.iter().copied().collect();
        let cov_w: BTreeSet<usize> = st_both.wb.nodes[k_weak].premises.iter().copied().collect();
        let rel_1: BTreeSet<usize> = st_both.revoke_consolidated(k_strong).into_iter().collect();
        assert_eq!(rel_1, cov_s.difference(&cov_w).copied().collect(), "only A released on revoking K_A");
        let rp_after_s = explore::propose_from_workbench(&d_alt, &qv_both, &st_both.wb, &BTreeSet::new());
        let tz_after_s = rp_after_s.proposals.iter().filter(|p| p.target.slot == 10_108).map(|p| p.weight()).fold(0.0f64, f64::max);
        assert_eq!(tz_after_s.to_bits(), tz_ap.to_bits(), "revoking K_A must fall back cleanly to K_A'");
        let rel_2: BTreeSet<usize> = st_both.revoke_consolidated(k_weak).into_iter().collect();
        assert_eq!(rel_2, cov_w, "revoking last witness K_A' must release A' and all shared leaves");
        let rp_after_both = explore::propose_from_workbench(&d_alt, &qv_both, &st_both.wb, &BTreeSet::new());
        let tz_after_both = rp_after_both.proposals.iter().filter(|p| p.target.slot == 10_108).map(|p| p.weight()).fold(0.0f64, f64::max);
        assert_eq!(tz_after_both, 0.0);

        // Identical-geometry sibling A_1 & A_2 (both vec=X): initially 1 hit; revoking K_A1 recovers K_A2 via warm cache!
        let mut ats_sib = a3.clone();
        let a2_id = ats_sib.len();
        ats_sib.push(Atom { row: Some(0), at: 0, slot: 20_101, channel: 2, vector: X });
        let (ts, rs_r, cs, mut gs, qe_s, _, qs, ss) = static_fixture(
            &["火起。", "水沸。", "汽升。", "盖动。", "壶响。"],
            "根？", &[], &d3, None, &ats_sib, true,
        )?;
        attach_4tier_bindings(&mut gs, qe_s, 0);
        let mut st_sib = explore::start_exploration(&d3, &gs, &base5, &qs, &ss, &ats_sib, &bank);
        assert_eq!(st_sib.consolidated_hits.len(), 1);
        let k_a1 = st_sib.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap().id;
        let checks_before_rev = st_sib.consolidation_recall_checks;
        st_sib.revoke_consolidated(k_a1);
        assert!(st_sib.recall_budget_exhausted, "revoking K_A1 with identical-geometry sibling A_2 must queue warm re-probe");
        let mut rstat = reread::Stats::default();
        explore::resume_exploration(&mut st_sib, &cs, &rs_r, &ts, "根？", &gs, None, &base5, 1, &mut rstat)?;
        assert!(!st_sib.recall_budget_exhausted);
        let k_a2 = st_sib.wb.nodes.iter().find(|n| {
            n.source == explore::RelationSource::Consolidated
                && n.id != k_a1
                && st_sib.wb.is_node_currently_active(n.id)
        }).expect("warm re-probe must recover sibling K_A2");
        assert!(k_a2.premises.contains(&a2_id) && !k_a2.premises.contains(&1));
        assert_eq!(st_sib.consolidation_recall_checks - checks_before_rev, 6, "0 new M1/M2 recall checks + 6 weight-replay checks");
        Ok(())
    }

    #[test]
    fn no_learn_probe_turn14_full_lifecycle_takeover_multiroots_and_reactivation() -> Result<()> {
        let base5 = [0.20, 0.20, 0.20, 0.20, 0.10];
        let disp5 = vec![false; 5];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let (t1, r1, c1, g1, _, m1, q1, s1, a1) =
            build_static_4tier_passage(&["风起。", "云涌。", "雨落。", "雷鸣。", "润土。"])?;
        let mut st1 = reread::Stats::default();
        let (_, rep1, _) = explore::run_exploration_with_budget(
            &c1, &r1, &t1, "根？", &g1, None, &base5, &q1, &s1, &base5, &a1, &disp5, &m1,
            &empty_bank, 8, false, &mut st1,
        )?;
        let (t2, r2, c2, g2, _, m2, q2, s2, a2) =
            build_static_4tier_passage(&["春暖。", "冰融。", "溪涨。", "燕归。", "草青。"])?;
        let mut st2 = reread::Stats::default();
        let (_, rep2, _) = explore::run_exploration_with_budget(
            &c2, &r2, &t2, "根？", &g2, None, &base5, &q2, &s2, &base5, &a2, &disp5, &m2,
            &empty_bank, 8, false, &mut st2,
        )?;
        let mut witnesses = Vec::new();
        for (title, rep) in [("篇甲", &rep1), ("篇乙", &rep2)] {
            for hr in &rep.higher_relations {
                if let Some(w) = consolidate::LearningWitness::from_higher_with_workbench(
                    title, hr, &rep.workbench.nodes,
                ) {
                    witnesses.push(w);
                }
            }
        }
        let bank = consolidate::ConsolidatedBank::consolidate(&witnesses);
        assert_eq!(bank.len(), 1);
        let (_, _, _, _, d3, _, _, _, a3) =
            build_static_4tier_passage(&["火起。", "水沸。", "汽升。", "盖动。", "壶响。"])?;

        // --- Subtest 1 (Turn-14 #1 / B36/B38): Revoking K1 removes ONLY K1->Z's dedup signature
        // (preserving unrelated P->Q's signature) and releases K2->Z so alternative proof (both
        // same-geometry X and weak [0.6,0.8,0]) actually verifies AND wins acceptance of Z! ---
        for a2_vec in [X, [0.6, 0.8, 0.0]] {
            let mut dd = d3.clone();
            dd.m2.insert((6, 8), [scale3(X, 4.0), [0.; 3], [0.; 3]]); // K -> Z
            dd.m1.insert((1, 10), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // R -> P
            dd.m2.insert((10, 11), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // P -> Q (unrelated)
            let mut ats = a3.clone();
            ats.push(Atom { row: Some(0), at: 0, slot: 20_101, channel: 2, vector: a2_vec }); // A2
            let z_id = ats.len();
            ats.push(Atom { row: Some(5), at: 0, slot: 10_108, channel: 8, vector: X }); // Z: 客
            let p_id = ats.len();
            ats.push(Atom { row: Some(0), at: 1, slot: 10_400, channel: 10, vector: X }); // P: 起
            let q_id = ats.len();
            ats.push(Atom { row: Some(6), at: 0, slot: 10_401, channel: 11, vector: X }); // Q: 雾
            let lns = ["火起。", "水沸。", "汽升。", "盖动。", "壶响。", "客来。", "雾散。"];
            let (tx, rd, cy, mut gg, qe, mut mm, qv, sv) =
                static_fixture(&lns, "根？", &[], &dd, None, &ats, true)?;
            attach_4tier_bindings(&mut gg, qe, 0);
            gg.rows[4][qe + 1].grounded.push((10_301, X));
            gg.rows[5][qe + 1].grounded.push((10_301, X));
            gg.rows[0][0].grounded.push((10_410, X));
            gg.rows[0][qe + 2].grounded.push((10_410, X));
            gg.rows[0][qe + 2].grounded.push((10_411, X));
            gg.rows[6][qe + 1].grounded.push((10_411, X));
            mm.ports.m1.insert((2, 17), [scale3(X, 25.0), [0.; 3], [0.; 3]]); // lifts Z (2*8+1=17)
            let base = [0.20, 0.20, 0.20, 0.20, 0.10, 0.25, 0.10];

            let mut st = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &bank);
            let k1_id = st.wb.nodes.iter()
                .filter(|n| n.source == explore::RelationSource::Consolidated)
                .max_by(|a, b| a.premise_weight.total_cmp(&b.premise_weight))
                .unwrap().id;
            let mut rs = reread::Stats::default();
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 1, &mut rs)?;
            let (acc1, rep1_z, _) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
            )?;
            assert!(acc1[5] && rep1_z.after[5] > 0.5, "initial K1 -> Z must be accepted (a2={a2_vec:?})");
            assert_eq!(st.verified_sigs.len(), 2, "both K1->Z and unrelated P->Q sigs present");
            let idx_k1_z = st.verified_paths.iter().position(|p| p.target_id == z_id && p.via_id == k1_id).unwrap();
            let idx_p_q = st.verified_paths.iter().position(|p| p.target_id == q_id && p.via_id == p_id).unwrap();
            // Simulate a duplicate edge blocked by K1->Z vs one blocked by unrelated P->Q.
            let dup_by_k1: explore::EdgeKey = (0, 999, Some(5), z_id);
            let dup_by_pq: explore::EdgeKey = (0, 998, None, q_id);
            st.duplicate_edges.insert(dup_by_k1);
            st.duplicate_edge_origins.insert(dup_by_k1, idx_k1_z);
            st.evaluated_edges.insert(dup_by_k1);
            st.duplicate_edges.insert(dup_by_pq);
            st.duplicate_edge_origins.insert(dup_by_pq, idx_p_q);
            st.evaluated_edges.insert(dup_by_pq);

            st.revoke_consolidated(k1_id);
            assert_eq!(st.verified_sigs.len(), 1, "only revoked K1->Z sig dropped; unrelated P->Q sig preserved");
            assert_eq!(st.verified_sigs[0].target_row, 6);
            assert!(!st.duplicate_edges.contains(&dup_by_k1) && !st.evaluated_edges.contains(&dup_by_k1), "duplicate blocked by K1->Z must be released");
            assert!(st.duplicate_edges.contains(&dup_by_pq) && st.evaluated_edges.contains(&dup_by_pq), "duplicate blocked by active P->Q must stay blocked");

            // Resume 8 rounds -> K2 takes over K2->Z (NOT blocked as Duplicate!) and Z is accepted!
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
            let active_ks = st.wb.nodes.iter().filter(|n| {
                n.source == explore::RelationSource::Consolidated && st.wb.is_node_currently_active(n.id)
            }).count();
            assert_eq!(active_ks, 1, "exactly 1 active K2 (a2={a2_vec:?})");
            assert!(!st.duplicate_edges.iter().any(|e| e.3 == z_id), "K2->Z must NOT be marked Duplicate (a2={a2_vec:?})");
            let (acc2, rep2_z, vrep2_z) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
            )?;
            assert!(vrep2_z.messages.iter().any(|&i| vrep2_z.proposals[i].target.row == Some(5)));
            assert!(acc2[5] && rep2_z.after[5] > 0.5, "Z must be re-accepted via K2 (a2={a2_vec:?})");
            assert_check_accounting(&rep2_z);
        }

        // --- Subtest 2 (Turn-14 #2 / B39): 4 root pairs + identical-geometry sibling A2;
        // revoking 1 root pair yields 4 -> 3 -> 4 (NOT 7!), leaving other 3 pairs untouched! ---
        {
            let mut ats = a3.clone();
            let a2_id = ats.len();
            ats.push(Atom { row: Some(0), at: 0, slot: 20_101, channel: 2, vector: X }); // A2
            let r2_id = ats.len();
            ats.push(Atom { row: None, at: 0, slot: 10_300, channel: 1, vector: [0.6, 0.8, 0.0] }); // R2
            let (tx, rd, cy, mut gg, qe_mr, _, qv, sv) = static_fixture(
                &["火起。", "水沸。", "汽升。", "盖动。", "壶响。"],
                "根？", &[], &d3, None, &ats, true,
            )?;
            attach_4tier_bindings(&mut gg, qe_mr, 0);
            let mut st = explore::start_exploration(&d3, &gg, &base5, &qv, &sv, &ats, &bank);
            let active_k_ids = |s: &explore::ExplorationState| -> Vec<usize> {
                s.wb.nodes.iter()
                    .filter(|n| n.source == explore::RelationSource::Consolidated && s.wb.is_node_currently_active(n.id))
                    .map(|n| n.id)
                    .collect()
            };
            let before = active_k_ids(&st);
            assert_eq!(before.len(), 4, "4 root pairs expected");
            let k_r2_r2 = *before.iter().find(|&&id| {
                let p = st.wb.nodes[id].consolidated_proof.as_ref().unwrap();
                p.root_id_a == r2_id && p.root_id_b == r2_id
            }).unwrap();
            let others: BTreeSet<usize> = before.iter().copied().filter(|&id| id != k_r2_r2).collect();
            st.revoke_consolidated(k_r2_r2);
            assert_eq!(active_k_ids(&st).len(), 3);
            let mut rs = reread::Stats::default();
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base5, 1, &mut rs)?;
            let after: BTreeSet<usize> = active_k_ids(&st).into_iter().collect();
            assert!(!st.recall_budget_exhausted);
            assert_eq!(after.len(), 4, "revoking 1 root pair must stay at 4 active K nodes, not 7: {after:?}");
            assert!(others.is_subset(&after), "the 3 unrevoked root pairs must remain untouched");
            for &oid in &others {
                assert!(st.wb.nodes[oid].premises.contains(&1) && !st.wb.nodes[oid].premises.contains(&a2_id));
            }
            let &recovered = after.difference(&others).next().unwrap();
            let rp = st.wb.nodes[recovered].consolidated_proof.as_ref().unwrap();
            assert_eq!((rp.root_id_a, rp.root_id_b), (r2_id, r2_id));
            assert!(st.wb.nodes[recovered].premises.contains(&a2_id) && !st.wb.nodes[recovered].premises.contains(&1));
        }

        // --- Subtest 3 & 4 (Turn-14 #3 + Full Lifecycle + #4 JSON trace + P1 2x2 contract matrix):
        // Natural stop -> idempotent resume -> full `{same_geom, diff_geom} x {revoke_consolidated,
        // bare wb.revoke_consolidated_node}` matrix -> reactivate & check takeover contract ->
        // revoke P2 (when present) -> Z reverts -> inject new valid evidence & reactivate -> Z accepted! ---
        for (a2_vec, is_same_geom) in [(X, true), ([0.6, 0.8, 0.0], false)] {
            for use_bare_wb_revoke in [false, true] {
                let mut dd = d3.clone();
                dd.m2.insert((6, 8), [scale3(X, 4.0), [0.; 3], [0.; 3]]); // K -> Z
                dd.m1.insert((1, 10), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // R -> E_new
                dd.m2.insert((10, 8), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // E_new -> Z
                let mut ats = a3.clone();
                ats.push(Atom { row: Some(0), at: 0, slot: 20_101, channel: 2, vector: a2_vec }); // A2
                ats.push(Atom { row: Some(5), at: 0, slot: 10_108, channel: 8, vector: X }); // Z
                let lns = ["火起。", "水沸。", "汽升。", "盖动。", "壶响。", "客来。", "雾散。"];
                let (tx, rd, cy, mut gg, qe, mut mm, qv, sv) =
                    static_fixture(&lns, "根？", &[], &dd, None, &ats, true)?;
                attach_4tier_bindings(&mut gg, qe, 0);
                gg.rows[4][qe + 1].grounded.push((10_301, X));
                gg.rows[5][qe + 1].grounded.push((10_301, X));
                gg.rows[0][0].grounded.push((10_420, X));
                gg.rows[0][qe + 2].grounded.push((10_400, X));
                gg.rows[0][qe + 2].grounded.push((10_420, X));
                gg.rows[0][qe + 2].grounded.push((10_421, X));
                gg.rows[5][qe + 1].grounded.push((10_421, X));
                mm.ports.m1.insert((2, 17), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
                let base = [0.20, 0.20, 0.20, 0.20, 0.10, 0.25, 0.10];

                let mut st = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &bank);
                let mut rs = reread::Stats::default();
                explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
                assert_ne!(st.termination, explore::TerminationReason::BudgetReached, "must reach natural stop");
                let stopped_rounds = st.completed_rounds;
                // Idempotent when idle with no intervention!
                explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
                assert_eq!(st.completed_rounds, stopped_rounds, "idle resume without revocation must be a no-op");

                let (acc_init, _, _) = explore::finalize_exploration(
                    &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
                )?;
                assert!(acc_init[5]);

                // Stage 1: revoke P1 (strongest K) AFTER natural stop.
                let k1 = st.wb.nodes.iter()
                    .filter(|n| n.source == explore::RelationSource::Consolidated && st.wb.is_node_currently_active(n.id))
                    .max_by(|a, b| a.premise_weight.total_cmp(&b.premise_weight))
                    .unwrap().id;
                let expect_takeover = !(is_same_geom && use_bare_wb_revoke);
                if use_bare_wb_revoke {
                    st.wb.revoke_consolidated_node(k1);
                    // Workbench-only contract: never reopens `recall_cursor` or `incomplete_recall_entry_ids`.
                    assert!(!st.recall_budget_exhausted, "bare wb revoke must not reopen recall cursor");
                    assert!(st.incomplete_recall_entry_ids.is_empty());
                } else {
                    st.revoke_consolidated(k1);
                    assert_eq!(st.termination, explore::TerminationReason::BudgetReached);
                    assert_eq!(
                        st.recall_budget_exhausted, is_same_geom,
                        "only same-geometry sibling needs warm-cache cursor reopen (same={is_same_geom})"
                    );
                }
                explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
                assert!(!st.recall_budget_exhausted);
                let active_ks: Vec<usize> = st.wb.nodes.iter()
                    .filter(|n| n.source == explore::RelationSource::Consolidated && st.wb.is_node_currently_active(n.id))
                    .map(|n| n.id)
                    .collect();
                let (acc_p2, rep_p2, _) = explore::finalize_exploration(
                    &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
                )?;
                if expect_takeover {
                    assert!(st.completed_rounds > stopped_rounds, "scheduler must restart after post-stop revocation (same={is_same_geom}, bare={use_bare_wb_revoke})");
                    assert_eq!(active_ks.len(), 1, "expected exactly 1 active P2 shortcut (same={is_same_geom}, bare={use_bare_wb_revoke})");
                    assert!(acc_p2[5] && rep_p2.after[5] > 0.5, "P2 must take over and accept Z (same={is_same_geom}, bare={use_bare_wb_revoke})");
                } else {
                    // Only `(same_geom, bare wb revoke)` intentionally skips cursor recovery (`active_ks` stays empty,
                    // no K2 Consolidated hit recalled). Because B52 requires intact grounded bindings on `gg`, running
                    // 8 rounds lets the restored lower leaves re-derive the 4-tier proof from scratch (instead of
                    // hitting a Consolidated shortcut), so verify Z is NOT derived via any active Consolidated node.
                    assert!(active_ks.is_empty(), "bare wb revoke must not recall identical-geometry sibling K2");
                    assert!(
                        !st.active_verified_paths().iter().any(|p| p.target.row == Some(5) && st.wb.nodes[p.via_id].source == explore::RelationSource::Consolidated),
                        "without K2 recall Z must not come from a Consolidated shortcut"
                    );
                    assert!(
                        st.wb.nodes.iter().any(|n| n.source == explore::RelationSource::ConvergentHigher && st.wb.is_node_currently_active(n.id)),
                        "restored grounded leaves re-derive ConvergentHigher from scratch when cursor is not reopened"
                    );
                    assert!(acc_p2[5] && rep_p2.after[5] > 0.5);
                }

                // Check serialized JSON of revoked trace carries `currently_active: false, verified: false`!
                let traces_json = serde_json::to_value(&rep_p2.recursive_descents).unwrap();
                let rev_trace = traces_json.as_array().unwrap().iter()
                    .find(|t| t["start_node_id"] == k1)
                    .expect("revoked K1 trace must be serialized");
                assert_eq!(rev_trace["acyclic"], true);
                assert_eq!(rev_trace["all_so3_valid"], true);
                assert_eq!(rev_trace["currently_active"], false);
                assert_eq!(rev_trace["verified"], false);
                assert_check_accounting(&rep_p2);

                // Stage 2: when P2 took over, revoke P2 -> K exhausted -> Z reverts to base 0.25!
                if let Some(&k2) = active_ks.first() {
                    st.revoke_consolidated(k2);
                    let (acc_none, rep_none, _) = explore::finalize_exploration(
                        &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
                    )?;
                    assert!(!acc_none[5] && (rep_none.after[5] - 0.25).abs() <= 1e-9, "Z must revert when all K proofs revoked");
                }

                // Stage 3: inject fresh valid evidence E_new & reactivate -> Z accepted again!
                let next_round = st.completed_rounds + 1;
                let e_id = st.wb.inject_reread_split_atom(next_round, Some(0), 3, 6, 1, 10_400, 0, 10, X).unwrap();
                st.all_split_evidence.push_static_for_test(Some(0), 3, 6, 10_400, 0, 10, X);
                st.ss_work[0].push(10, X);
                assert_eq!(st.wb.nodes[e_id].source, explore::RelationSource::RereadSplit);
                st.reactivate_for_new_evidence();
                explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
                let (acc_reborn, rep_reborn, _) = explore::finalize_exploration(
                    &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[true; 7], &mm, false, &mut rs,
                )?;
                assert!(acc_reborn[5] && rep_reborn.after[5] > 0.5, "Z must be re-accepted after injecting valid new evidence (same={is_same_geom}, bare={use_bare_wb_revoke})");
                assert_check_accounting(&rep_reborn);
            }
        }
        Ok(())
    }

    #[test]
    fn no_learn_probe_turn15_round_invariant_acceptance_and_downstream_chain() -> Result<()> {
        let base5 = [0.20, 0.20, 0.20, 0.20, 0.10];
        let disp5 = vec![false; 5];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let (t1, r1, c1, g1, _, m1, q1, s1, a1) =
            build_static_4tier_passage(&["风起。", "云涌。", "雨落。", "雷鸣。", "润土。"])?;
        let mut st1 = reread::Stats::default();
        let (_, rep1, _) = explore::run_exploration_with_budget(
            &c1, &r1, &t1, "根？", &g1, None, &base5, &q1, &s1, &base5, &a1, &disp5, &m1,
            &empty_bank, 8, false, &mut st1,
        )?;
        let (t2, r2, c2, g2, _, m2, q2, s2, a2) =
            build_static_4tier_passage(&["春暖。", "冰融。", "溪涨。", "燕归。", "草青。"])?;
        let mut st2 = reread::Stats::default();
        let (_, rep2, _) = explore::run_exploration_with_budget(
            &c2, &r2, &t2, "根？", &g2, None, &base5, &q2, &s2, &base5, &a2, &disp5, &m2,
            &empty_bank, 8, false, &mut st2,
        )?;
        let mut witnesses = Vec::new();
        for (title, rep) in [("篇甲", &rep1), ("篇乙", &rep2)] {
            for hr in &rep.higher_relations {
                if let Some(w) = consolidate::LearningWitness::from_higher_with_workbench(
                    title, hr, &rep.workbench.nodes,
                ) {
                    witnesses.push(w);
                }
            }
        }
        let bank = consolidate::ConsolidatedBank::consolidate(&witnesses);
        assert_eq!(bank.len(), 1);
        let (_, _, _, _, d3, _, _, _, a3) =
            build_static_4tier_passage(&["火起。", "水沸。", "汽升。", "盖动。", "壶响。"])?;
        let lns = ["火起。", "水沸。", "汽升。", "盖动。", "壶响。", "客来。", "雾散。"];
        let bits_vec = |xs: &[f64]| xs.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();

        // --- Subtest A (B36 / R1 / R4): Exact 6th-review repro + round perturbation invariance ---
        // Under `disputed = [false; 7]` with non-empty initial `forward_passage` scores:
        // K2 -> Z later-round takeover (round 2 or 3) MUST NOT flip unrelated Round-1 `P -> Q`,
        // and mutating only `round` on verified paths MUST preserve `accepted_bits`, `half`, and
        // `after` bit-for-bit (both with `P -> Q` present and with `P -> Q` absent as control).
        for (a2_vec, expected_takeover_round, w_kz, enable_z_port, enable_pq) in [
            (X, 3usize, 4.0f64, false, true),
            ([0.6, 0.8, 0.0], 2usize, 4.0f64, false, true),
            (X, 3usize, 4.0f64, false, false),
            (X, 3usize, 0.01f64, true, true),
            ([0.6, 0.8, 0.0], 2usize, 0.01f64, true, true),
        ] {
            let mut dd = d3.clone();
            dd.m2.insert((6, 8), [scale3(X, w_kz), [0.; 3], [0.; 3]]); // K -> Z
            dd.m1.insert((1, 10), [scale3(X, 1.0), [0.; 3], [0.; 3]]); // R -> P
            if enable_pq {
                dd.m2.insert((10, 11), [scale3(X, 0.01), [0.; 3], [0.; 3]]); // P -> Q
            }
            let mut ats = a3.clone();
            ats.push(Atom { row: Some(0), at: 0, slot: 20_101, channel: 2, vector: a2_vec }); // A2
            let z_id = ats.len();
            ats.push(Atom { row: Some(5), at: 0, slot: 10_108, channel: 8, vector: X }); // Z: 客
            ats.push(Atom { row: Some(0), at: 1, slot: 10_400, channel: 10, vector: X }); // P: 起
            let q_id = ats.len();
            ats.push(Atom { row: Some(6), at: 0, slot: 10_401, channel: 11, vector: X }); // Q: 雾
            let (tx, rd, cy, mut gg, qe, mut mm, qv, sv) =
                static_fixture(&lns, "根？", &[], &dd, None, &ats, true)?;
            attach_4tier_bindings(&mut gg, qe, 0);
            gg.rows[4][qe + 1].grounded.push((10_301, X));
            gg.rows[5][qe + 1].grounded.push((10_301, X));
            gg.rows[0][0].grounded.push((10_410, X));
            gg.rows[0][qe + 2].grounded.push((10_410, X));
            if enable_pq {
                gg.rows[0][qe + 2].grounded.push((10_411, X));
                gg.rows[6][qe + 1].grounded.push((10_411, X));
            }
            if enable_z_port {
                mm.ports.m1.insert((2, 17), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
            }
            mm.ports.m1.insert((2, 23), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
            let base = [0.20, 0.20, 0.20, 0.20, 0.80, 0.25, 0.10];
            let before = dd.forward_passage(&base, &qv, &sv).3;
            assert!(before.iter().any(|&v| v > 0.5), "initial score must be non-empty: {before:?}");
            assert!(before[6] < 0.5, "Q must start below 0.5: {}", before[6]);
            if enable_z_port {
                assert!(before[5] < 0.5, "Z must start below 0.5 when testing self-round invariance: {}", before[5]);
            } else {
                assert!(before[5] > 0.5, "Z must start above 0.5 in 6th-review fixture: {}", before[5]);
            }

            let mut st = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &bank);
            let k1_id = st.wb.nodes.iter()
                .filter(|n| n.source == explore::RelationSource::Consolidated)
                .max_by(|a, b| a.premise_weight.total_cmp(&b.premise_weight))
                .unwrap().id;
            let mut rs = reread::Stats::default();
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
            assert_ne!(st.termination, explore::TerminationReason::BudgetReached);
            assert!(
                st.active_verified_paths()
                    .iter()
                    .filter(|p| !p.is_direct_hop)
                    .all(|p| p.round == 1),
                "unexpected 2+ hop round before revoke (a2={a2_vec:?}, w_kz={w_kz}, pq={enable_pq}): {:?}",
                st.active_verified_paths()
                    .iter()
                    .map(|p| (p.round, p.is_direct_hop, p.via_id, p.target_id))
                    .collect::<Vec<_>>()
            );
            let (acc_init, rep_init, vrep_init) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &[false; 7], &mm, false, &mut rs,
            )?;
            assert_check_accounting(&rep_init);

            // Revoke K1 without resuming yet: K1 -> Z disappears while unrelated P -> Q is untouched.
            st.revoke_consolidated(k1_id);
            let (acc_mid, rep_mid, _) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &[false; 7], &mm, false, &mut rs,
            )?;
            assert_check_accounting(&rep_mid);

            // Resume 8 rounds: K2 -> Z takes over in round 2 or 3; P -> Q stays unchanged in round 1.
            explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
            let z_path = st.active_verified_paths().into_iter().find(|p| p.target_id == z_id)
                .expect("K2 -> Z must take over");
            if enable_pq {
                assert_eq!(
                    z_path.round, expected_takeover_round,
                    "a2={a2_vec:?} w_kz={w_kz} pq={enable_pq} active={:?}",
                    st.active_verified_paths()
                        .iter()
                        .map(|p| (p.round, p.is_direct_hop, p.via_id, p.target_id))
                        .collect::<Vec<_>>()
                );
            } else {
                assert!(z_path.round >= 2, "expected later-round takeover, got {}", z_path.round);
            }
            if enable_pq {
                let pq_path = st.active_verified_paths().into_iter().find(|p| p.target_id == q_id)
                    .expect("P -> Q must remain active");
                assert_eq!(pq_path.round, 1);
            }
            let (acc_take, rep_take, vrep_take) = explore::finalize_exploration(
                &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &[false; 7], &mm, false, &mut rs,
            )?;
            assert_check_accounting(&rep_take);
            // B51: active 4-tier K emits its 4 equivalent branch messages alongside K->Z (and optional P->Q).
            // B51: active 4-tier K emits its 4 equivalent branch messages alongside K->Z (and optional P->Q);
            // when `a2_vec != X`, both K1 (10101->10102) and K2 (20101->10102) are active initially (+1 edge,
            // while their shared B->D, D->F, H->I edges deduplicate in `verified_report`).
            let expected_take = if enable_pq { 6 } else { 5 };
            let expected_init = expected_take + usize::from(a2_vec != X);
            assert_eq!(vrep_init.messages.len(), expected_init, "init a2={a2_vec:?} pq={enable_pq}");
            assert_eq!(vrep_take.messages.len(), expected_take, "take a2={a2_vec:?} pq={enable_pq}");

            // Unified round-invariant criterion: Q's acceptance bit and score are identical across
            // initial (round 1), post-revoke, and post-takeover (round 2/3) — and false when absent.
            assert_eq!(acc_init[6], enable_pq, "enable_pq={enable_pq} a2={a2_vec:?}");
            assert_eq!(acc_mid[6], enable_pq, "revoking unrelated K1 must not flip Q");
            assert_eq!(acc_take[6], enable_pq, "later-round K2->Z takeover must not flip Q");
            assert_eq!(rep_init.after[6].to_bits(), rep_mid.after[6].to_bits());
            assert_eq!(rep_mid.after[6].to_bits(), rep_take.after[6].to_bits());
            if enable_pq && !enable_z_port {
                let expected_q = if a2_vec == X { 10.3399341115 } else { 10.2806435989624 };
                assert!(
                    (rep_take.after[6] - expected_q).abs() < 1e-6,
                    "expected Q={expected_q}, got {}",
                    rep_take.after[6]
                );
                assert!(
                    (rep_take.after[5] - 1.1575).abs() < 1e-6,
                    "expected Z=1.1575, got {}",
                    rep_take.after[5]
                );
            }
            if !enable_pq {
                assert_eq!(rep_take.after[6].to_bits(), before[6].to_bits());
            }
            // Z is also round-invariant between K1->Z (r1) and K2->Z (r2/3), and drops cleanly in mid when port-driven.
            assert_eq!(acc_init[5], true);
            assert_eq!(acc_take[5], true);
            assert_eq!(rep_init.after[5].to_bits(), rep_take.after[5].to_bits());
            assert_eq!(acc_mid[5], !enable_z_port);
            if enable_z_port {
                assert_eq!(rep_mid.after[5].to_bits(), before[5].to_bits());
            } else {
                assert_eq!(rep_take.after[5].to_bits(), before[5].to_bits());
            }
            assert_eq!(acc_init, acc_take);

            // Mutate ONLY `round` on verified paths (Z -> 1, and Z -> 1 with Q -> 5): output is bit-exact!
            let mut st_r1 = st.clone();
            for vp in &mut st_r1.verified_paths {
                if vp.target_id == z_id {
                    vp.round = 1;
                }
            }
            let (acc_r1, rep_r1, vrep_r1) = explore::finalize_exploration(
                &st_r1, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &[false; 7], &mm, false, &mut rs,
            )?;
            assert_eq!(acc_r1, acc_take, "relabelling Z round -> 1 must not change accepted_bits");
            assert_eq!(bits_vec(&rep_r1.half), bits_vec(&rep_take.half));
            assert_eq!(bits_vec(&rep_r1.after), bits_vec(&rep_take.after));
            assert_eq!(vrep_r1.messages, vrep_take.messages);

            let mut st_swap = st.clone();
            for vp in &mut st_swap.verified_paths {
                vp.round = if vp.target_id == z_id { 1 } else { 5 };
            }
            let (acc_swap, rep_swap, _) = explore::finalize_exploration(
                &st_swap, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &[false; 7], &mm, false, &mut rs,
            )?;
            assert_eq!(acc_swap, acc_take, "swapping path round labels must not change accepted_bits");
            assert_eq!(bits_vec(&rep_swap.after), bits_vec(&rep_take.after));
        }

        // --- Subtest B (positive control): Downstream chain `K -> Z -> W` stays `2 -> 0 -> 2` ---
        // Tested across both sibling geometries, both `disputed = [true; 7]` (base) and
        // `disputed = [false; 7]` (non-empty `forward_passage`), plus round-label perturbation.
        for a2_vec in [X, [0.6, 0.8, 0.0]] {
            for use_undisputed_nonempty in [false, true] {
                let mut dd = d3.clone();
                let w_edge = if use_undisputed_nonempty { 0.01 } else { 4.0 };
                dd.m2.insert((6, 8), [scale3(X, w_edge), [0.; 3], [0.; 3]]); // K -> Z
                dd.m2.insert((8, 9), [scale3(X, w_edge), [0.; 3], [0.; 3]]); // Z -> W
                let mut ats = a3.clone();
                ats.push(Atom { row: Some(0), at: 0, slot: 20_101, channel: 2, vector: a2_vec }); // A2
                ats.push(Atom { row: Some(5), at: 0, slot: 10_108, channel: 8, vector: X }); // Z: 客
                ats.push(Atom { row: Some(6), at: 0, slot: 10_109, channel: 9, vector: X }); // W: 雾
                let (tx, rd, cy, mut gg, qe, mut mm, qv, sv) =
                    static_fixture(&lns, "根？", &[], &dd, None, &ats, true)?;
                attach_4tier_bindings(&mut gg, qe, 0);
                gg.rows[4][qe + 1].grounded.push((10_301, X));
                gg.rows[5][qe + 1].grounded.push((10_301, X));
                gg.rows[5][qe + 1].grounded.push((10_302, X));
                gg.rows[6][qe + 1].grounded.push((10_302, X));
                mm.ports.m1.insert((2, 17), [scale3(X, 25.0), [0.; 3], [0.; 3]]); // Z
                mm.ports.m1.insert((2, 19), [scale3(X, 50.0), [0.; 3], [0.; 3]]); // W
                let base = if use_undisputed_nonempty {
                    [0.20, 0.20, 0.20, 0.20, 0.80, 0.25, 0.10]
                } else {
                    [0.20, 0.20, 0.20, 0.20, 0.10, 0.25, 0.10]
                };
                let before = if use_undisputed_nonempty {
                    dd.forward_passage(&base, &qv, &sv).3
                } else {
                    base.to_vec()
                };
                let disp = if use_undisputed_nonempty { [false; 7] } else { [true; 7] };
                if use_undisputed_nonempty {
                    assert!(before[4] > 0.5 && before[5] < 0.5 && before[6] < 0.5, "{before:?}");
                }

                let mut st = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &bank);
                let k1_id = st.wb.nodes.iter()
                    .filter(|n| n.source == explore::RelationSource::Consolidated)
                    .max_by(|a, b| a.premise_weight.total_cmp(&b.premise_weight))
                    .unwrap().id;
                let mut rs = reread::Stats::default();
                explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
                let (acc0, rep0, vrep0) = explore::finalize_exploration(
                    &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &disp, &mm, false, &mut rs,
                )?;
                let extra_k2 = usize::from(a2_vec != X);
                assert_eq!(vrep0.messages.len(), 6 + extra_k2, "initial 4-tier K1 + Z + W must emit 6 messages (+1 distinct A2 edge when K2 is also active)");
                assert!(acc0[5] && acc0[6], "initial Z and W must both be accepted");
                assert_check_accounting(&rep0);

                // Revoke K1 -> cascades to Z and W (and drops K1's 4 branch messages; when a2_vec != X,
                // independent K2 remains active with its 4 own branch messages, while Z and W drop to 0).
                st.revoke_consolidated(k1_id);
                let (acc_rev, rep_rev, vrep_rev) = explore::finalize_exploration(
                    &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &disp, &mm, false, &mut rs,
                )?;
                assert_eq!(vrep_rev.messages.len(), 4 * extra_k2, "revoking K1 must drop Z, W, and K1's messages");
                assert!(!acc_rev[5] && !acc_rev[6], "revoking K1 must drop both Z and W");
                assert_eq!(rep_rev.after[5].to_bits(), before[5].to_bits());
                assert_eq!(rep_rev.after[6].to_bits(), before[6].to_bits());

                // Resume 8 rounds -> K2 recovers Z and downstream W: 0 -> 2.
                explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &gg, None, &base, 8, &mut rs)?;
                let (acc_rec, rep_rec, vrep_rec) = explore::finalize_exploration(
                    &st, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &disp, &mm, false, &mut rs,
                )?;
                assert_eq!(vrep_rec.messages.len(), 6, "K2 takeover must restore 4-tier K2 + Z + W messages (a2={a2_vec:?}, undisp={use_undisputed_nonempty})");
                assert!(acc_rec[5] && acc_rec[6]);
                assert_eq!(rep_rec.after[5].to_bits(), rep0.after[5].to_bits());
                assert_eq!(rep_rec.after[6].to_bits(), rep0.after[6].to_bits());
                assert_check_accounting(&rep_rec);

                // Relabel all verified paths to round 1 -> bit-exact result.
                let mut st_r1 = st.clone();
                for vp in &mut st_r1.verified_paths {
                    vp.round = 1;
                }
                let (acc_r1, rep_r1, _) = explore::finalize_exploration(
                    &st_r1, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &before, &ats, &disp, &mm, false, &mut rs,
                )?;
                assert_eq!(acc_r1, acc_rec);
                assert_eq!(bits_vec(&rep_r1.after), bits_vec(&rep_rec.after));
            }
        }

        // --- Subtest C: Split evidence placed in `r1_evidence` vs `combined_evidence` is identical ---
        {
            let dd = empty_dual();
            let ats = [
                Atom { row: None, at: 0, slot: 10_000, channel: 1, vector: X },
                Atom { row: Some(0), at: 0, slot: 10_001, channel: 2, vector: X },
                Atom { row: Some(1), at: 0, slot: 10_002, channel: 3, vector: X },
            ];
            let (tx, rd, cy, gg, _, mut mm, qv, sv) =
                static_fixture(&["甲起。", "乙落。"], "根？", &[], &dd, None, &ats, true)?;
            mm.ports.m1.insert((2, 2 * 9 + 1), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
            let base = [0.70, 0.20];
            let mut st_r1 = explore::start_exploration(&dd, &gg, &base, &qv, &sv, &ats, &empty_bank);
            let mut st_r2 = st_r1.clone();
            st_r1.r1_evidence.push_static_for_test(Some(1), 0, 3, 10_555, 0, 9, X);
            st_r2.combined_evidence.push_static_for_test(Some(1), 0, 3, 10_555, 0, 9, X);
            let mut rs = reread::Stats::default();
            let (a1, rep_e1, v1) = explore::finalize_exploration(
                &st_r1, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[false; 2], &mm, false, &mut rs,
            )?;
            let (a2, rep_e2, v2) = explore::finalize_exploration(
                &st_r2, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &ats, &[false; 2], &mm, false, &mut rs,
            )?;
            assert_eq!(a1, vec![true, true]);
            assert_eq!(a1, a2);
            assert_eq!(bits_vec(&rep_e1.after), bits_vec(&rep_e2.after));
            assert!(v1.joint_review && v2.joint_review);
        }
        Ok(())
    }

    #[test]
    fn no_learn_probe_b44_dual_root_convergence_ports_and_replay() -> Result<()> {
        let lines = ["甲起。", "丙起。", "合点。", "旁起。", "再合。", "终结。"];
        let base = [0.20, 0.20, 0.10, 0.20, 0.10, 0.10];
        let high_base = [0.60; 6];
        let disp = vec![false; 6];
        let bank = consolidate::ConsolidatedBank::default();
        let mut results = Vec::new();
        for g2_stronger in [false, true] {
            let (w_a, w_c) = if g2_stronger { (6.0, 9.0) } else { (9.0, 6.0) };
            let mut d = empty_dual();
            d.m1.insert((1, 2), [scale3(X, w_a), [0.; 3], [0.; 3]]); // R_x -> A
            d.m1.insert((1, 3), [[0.; 3], scale3(Y, w_c), [0.; 3]]); // R_y -> C (moved to Y row)
            d.m1.insert((1, 4), [scale3(Z, 5.0), [0.; 3], [0.; 3]]); // R_x -> H
            d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]); // A -> B => G1 (ch 6)
            d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]); // C -> D => G2 (ch 7)
            d.m2.insert((7, 8), [[0.; 3], scale3(X, 8.0), [0.; 3]]); // G2 port (ch 7) -> L => M
            d.m2.insert((4, 9), [[0.; 3], [0.; 3], scale3(Z, 8.0)]); // H -> I => M2 (ch 9)
            d.m2.insert((8, 10), [scale3(X, 7.0), [0.; 3], [0.; 3]]); // N port (ch 8) -> J => P
            let r_x = Atom { row: None, at: 0, slot: 10_700, channel: 1, vector: X };
            let r_y = Atom { row: None, at: 0, slot: 10_709, channel: 1, vector: Y };
            let atoms = [
                r_x,                                                               // 0: R_x
                Atom { row: Some(0), at: 0, slot: 10_701, channel: 2, vector: X }, // 1: A
                Atom { row: Some(1), at: 0, slot: 10_702, channel: 3, vector: Y }, // 2: C
                Atom { row: Some(2), at: 0, slot: 10_704, channel: 6, vector: X }, // 3: B
                Atom { row: Some(2), at: 0, slot: 10_705, channel: 7, vector: Y }, // 4: D
                Atom { row: Some(3), at: 0, slot: 10_703, channel: 4, vector: Z }, // 5: H
                Atom { row: Some(4), at: 0, slot: 10_706, channel: 8, vector: X }, // 6: L
                Atom { row: Some(4), at: 0, slot: 10_707, channel: 9, vector: Z }, // 7: I
                Atom { row: Some(5), at: 0, slot: 10_708, channel: 10, vector: X }, // 8: J
                r_y,                                                               // 9: R_y
            ];
            let (text, reader, cycle, mut g, qe, model, q_vec, s_vecs) =
                static_fixture(&lines, "根？", &[], &d, None, &atoms, true)?;
            for (slot, v, r_b) in [(10_751, X, 0), (10_752, Y, 1), (10_753, Z, 3)] {
                g.rows[0][0].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            for (slot, v, r_a, r_b) in [
                (10_754, X, 0, 2),
                (10_755, Y, 1, 2),
                (10_756, Y, 2, 4),
                (10_757, Z, 3, 4),
                (10_758, X, 4, 5),
            ] {
                g.rows[r_a][qe + 1].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            let mut st = explore::start_exploration(&d, &g, &base, &q_vec, &s_vecs, &atoms, &bank);
            let mut stats = reread::Stats::default();
            let mut checked_k_ports = false;
            for _ in 0..10 {
                explore::resume_exploration(
                    &mut st, &cycle, &reader, &text, "根？", &g, None, &base, 1, &mut stats,
                )?;
                if !checked_k_ports {
                    if let Some(kn) = st.wb.nodes.iter().find(|n| {
                        n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(2)
                    }) {
                        let ports: Vec<_> = st
                            .wb
                            .active_premise_ports()
                            .into_iter()
                            .filter(|p| p.node_id == kn.id)
                            .collect();
                        let p_g1 = ports.iter().find(|p| p.atom.channel == 6).expect("G1 port");
                        let p_g2 = ports.iter().find(|p| p.atom.channel == 7).expect("G2 port");
                        assert_eq!(p_g1.root_id, 0, "G1 port must keep R_x (g2_stronger={g2_stronger})");
                        assert_eq!(p_g1.root.slot, r_x.slot);
                        assert_eq!(p_g2.root_id, 9, "G2 port must keep R_y (g2_stronger={g2_stronger})");
                        assert_eq!(p_g2.root.slot, r_y.slot);
                        checked_k_ports = true;
                    }
                }
            }
            assert!(checked_k_ports, "K must form and expose distinct per-branch roots");
            let (_, rep, _) = explore::finalize_exploration(
                &st, &cycle, &reader, &text, "根？", &g, &base, &q_vec, &s_vecs, &base, &atoms,
                &disp, &model, false, &mut stats,
            )?;
            assert!(rep.descent_verified_total >= 2, "g2_stronger={g2_stronger}: {rep:?}");
            assert_eq!(rep.candidate_causal_only_count, 0, "g2_stronger={g2_stronger}");
            assert!(rep.higher_relations.len() >= 2);
            assert_eq!(rep.higher_relations[0].status, explore::HigherStatus::Verified);
            assert_eq!(rep.higher_relations[1].status, explore::HigherStatus::Verified);
            assert!(rep.workbench.max_tier >= 5);
            assert!(rep.verified_paths.iter().any(|p| p.target.row == Some(5)));
            assert!(rep.recursive_descents.iter().all(|t| t.verified));
            assert_check_accounting(&rep);
            assert_no_verified_reentry(&rep);

            let k_id = st.wb.nodes.iter().find(|n| {
                n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(2)
            }).unwrap().id;
            let m_id = st.wb.nodes.iter().find(|n| {
                n.source == explore::RelationSource::DerivedRelation
                    && n.atom.row == Some(4)
                    && n.derivation.as_ref().is_some_and(|op| op.via_node_id == k_id)
            }).unwrap().id;
            let n_id = st.wb.nodes.iter().find(|n| {
                n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(4)
            }).unwrap().id;

            let empty = BTreeSet::new();
            let rev_x = Atom { vector: [-1.0, 0.0, 0.0], ..r_x };
            let rev_y = Atom { vector: [0.0, -1.0, 0.0], ..r_y };
            let foreign_x = Atom { row: None, at: 0, slot: 99_999, channel: 1, vector: X };
            let foreign_y = Atom { row: None, at: 0, slot: 99_999, channel: 1, vector: Y };
            for nid in [k_id, m_id, n_id] {
                for root in [r_x, r_y] {
                    let ok = st.wb.evaluate_dag_node(nid, &d, &base, &q_vec.lex_seq, Some(root), &empty);
                    assert!(
                        ok.nomination_matches_forward && ok.nomination_weight > 0.0 && ok.causal_activation > 0.0,
                        "intact replay failed for nid={nid}, root={root:?}, g2_stronger={g2_stronger}: {ok:?}"
                    );
                }
                for bad in [rev_x, rev_y, foreign_x, foreign_y] {
                    let rep_bad = st.wb.evaluate_dag_node(nid, &d, &high_base, &q_vec.lex_seq, Some(bad), &empty);
                    assert_eq!(
                        (rep_bad.nomination_weight, rep_bad.causal_activation),
                        (0.0, 0.0),
                        "bad root {bad:?} must collapse nid={nid} even at high base: {rep_bad:?}"
                    );
                    assert!(!rep_bad.nomination_matches_forward);
                }
                for rid in [0usize, 9usize] {
                    let abl: BTreeSet<usize> = [rid].into_iter().collect();
                    let rep_abl = st.wb.evaluate_dag_node(nid, &d, &high_base, &q_vec.lex_seq, Some(r_x), &abl);
                    assert_eq!((rep_abl.nomination_weight, rep_abl.causal_activation), (0.0, 0.0));
                    let ov_none: BTreeMap<usize, Option<Atom>> = [(rid, None)].into_iter().collect();
                    let rep_ov_none = st.wb.evaluate_dag_node_with_root_overrides(
                        nid, &d, &high_base, &q_vec.lex_seq, Some(r_x), &ov_none, &empty,
                    );
                    assert_eq!((rep_ov_none.nomination_weight, rep_ov_none.causal_activation), (0.0, 0.0));
                    let rev = if rid == 0 { rev_x } else { rev_y };
                    let ov_rev: BTreeMap<usize, Option<Atom>> = [(rid, Some(rev))].into_iter().collect();
                    let rep_ov_rev = st.wb.evaluate_dag_node_with_root_overrides(
                        nid, &d, &high_base, &q_vec.lex_seq, Some(r_x), &ov_rev, &empty,
                    );
                    assert_eq!((rep_ov_rev.nomination_weight, rep_ov_rev.causal_activation), (0.0, 0.0));
                }
            }
            results.push((rep.workbench.max_tier, rep.descent_verified_total));
        }
        assert_eq!(results[0], results[1], "branch strength order must preserve tier and verified count");
        Ok(())
    }

    #[test]
    fn no_learn_probe_b43_tier2_recall_enforces_archived_direction() -> Result<()> {
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 9.0), [0.; 3], [0.; 3]]);
        d.m1.insert((1, 3), [scale3(Y, 6.0), [0.; 3], [0.; 3]]);
        d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]);
        d.m2_bwd.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        let base = [0.20, 0.20, 0.10, 0.20];
        let disp = vec![false; 4];
        let empty_bank = consolidate::ConsolidatedBank::default();

        let build_p = |lines: &[&str; 4], a_after_target: bool| {
            let a_row = if a_after_target { 3 } else { 0 };
            let atoms = [
                Atom { row: None, at: 0, slot: 10_800, channel: 1, vector: X },
                Atom { row: Some(a_row), at: 0, slot: 10_801, channel: 2, vector: X },
                Atom { row: Some(1), at: 0, slot: 10_802, channel: 3, vector: Y },
                Atom { row: Some(2), at: 0, slot: 10_804, channel: 6, vector: X },
                Atom { row: Some(2), at: 0, slot: 10_805, channel: 7, vector: Y },
            ];
            let (text, reader, cycle, mut g, qe, model, q_vec, s_vecs) =
                static_fixture(lines, "根？", &[], &d, None, &atoms, true).unwrap();
            for (slot, v, r_b) in [(10_851, X, a_row), (10_852, Y, 1)] {
                g.rows[0][0].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            for (slot, v, r_a, r_b) in [(10_854, X, a_row, 2), (10_855, Y, 1, 2)] {
                g.rows[r_a][qe + 1].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            (text, reader, cycle, g, model, q_vec, s_vecs, atoms)
        };

        let collect_witness = |title: &str, lines: &[&str; 4], a_after: bool| -> Result<consolidate::LearningWitness> {
            let (tx, rd, cy, gg, mm, qv, sv, ats) = build_p(lines, a_after);
            let mut st = reread::Stats::default();
            let (_, rep, _) = explore::run_exploration_with_budget(
                &cy, &rd, &tx, "根？", &gg, None, &base, &qv, &sv, &base, &ats,
                &disp, &mm, &empty_bank, 8, false, &mut st,
            )?;
            let hr = rep.higher_relations.iter().find(|h| h.status == explore::HigherStatus::Verified)
                .expect("verified tier-2 convergence");
            Ok(consolidate::LearningWitness::from_higher_with_workbench(title, hr, &rep.workbench.nodes)
                .expect("witness with proof_tree"))
        };

        let mut fwd = vec![
            collect_witness("篇一", &["甲起。", "丙起。", "合点。", "空句。"], false)?,
            collect_witness("篇二", &["风起。", "云起。", "聚点。", "闲句。"], false)?,
        ];
        let bank_fwd = consolidate::ConsolidatedBank::consolidate(&fwd);
        assert_eq!(bank_fwd.len(), 1);
        let entry = &bank_fwd.entries[0];
        assert_eq!(entry.max_proof_tier, 2);

        // Passage 3 forward: both strict verify and start_exploration recall succeed (1 shortcut, 0 competing).
        let (_, _, _, g3f, _, q3f, s3f, a3f) =
            build_p(&["火起。", "烟起。", "汇点。", "余句。"], false);
        let elig3: BTreeSet<usize> = [1, 2, 3, 4].into_iter().collect();
        assert!(entry.verify_proof_conditions_on_passage(&d, &g3f, &a3f[0], &a3f, &elig3).0);
        let st3f = explore::start_exploration(&d, &g3f, &base, &q3f, &s3f, &a3f, &bank_fwd);
        assert_eq!(st3f.consolidated_hits.len(), 1);
        assert!(st3f.wb.competing_node_ids().is_empty());

        // Passage 3 with A moved after target while B stays before target: both strict verify and recall fail!
        let (_, _, _, g3r, _, q3r, s3r, a3r) =
            build_p(&["余句。", "烟起。", "汇点。", "火起。"], true);
        assert!(!entry.verify_proof_conditions_on_passage(&d, &g3r, &a3r[0], &a3r, &elig3).0);
        let st3r = explore::start_exploration(&d, &g3r, &base, &q3r, &s3r, &a3r, &bank_fwd);
        assert!(st3r.consolidated_hits.is_empty());
        assert_eq!(st3r.wb.competing_node_ids().len(), 4);

        // Mixing 1 forward + 1 backward witness MUST NOT merge into one consolidated entry.
        let wf_mix = collect_witness("篇一", &["甲起。", "丙起。", "合点。", "空句。"], false)?;
        let wb_mix = collect_witness("篇三反", &["余句。", "烟起。", "汇点。", "火起。"], true)?;
        assert!(consolidate::ConsolidatedBank::consolidate(&[wf_mix, wb_mix]).is_empty());
        let wb1 = collect_witness("篇三反", &["余句。", "烟起。", "汇点。", "火起。"], true)?;
        let wb2 = collect_witness("篇四反", &["静句。", "霜起。", "凝点。", "露起。"], true)?;
        let bank_bwd = consolidate::ConsolidatedBank::consolidate(&[wb1, wb2]);
        assert_eq!(bank_bwd.len(), 1);
        assert!(explore::start_exploration(&d, &g3f, &base, &q3f, &s3f, &a3f, &bank_bwd).consolidated_hits.is_empty());
        assert_eq!(explore::start_exploration(&d, &g3r, &base, &q3r, &s3r, &a3r, &bank_bwd).consolidated_hits.len(), 1);

        // Missing proof_tree fails closed both in consolidate and in recall.
        fwd[0].proof_tree = None;
        fwd[1].proof_tree = None;
        assert!(consolidate::ConsolidatedBank::consolidate(&fwd).is_empty());
        let mut bank_none = bank_fwd.clone();
        bank_none.entries[0].proof_tree = None;
        let st_none = explore::start_exploration(&d, &g3f, &base, &q3f, &s3f, &a3f, &bank_none);
        assert!(st_none.consolidated_hits.is_empty());
        assert_eq!(st_none.wb.competing_node_ids().len(), 4);
        Ok(())
    }

    #[test]
    fn no_learn_probe_b42_revoke_sole_consolidated_after_natural_stop_rearms() -> Result<()> {
        let base = [0.20, 0.20, 0.20, 0.20, 0.10];
        let disp = vec![false; 5];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let (t1, r1, c1, g1, _, m1, q1, s1, a1) =
            build_static_4tier_passage(&["风起。", "云涌。", "雨落。", "雷鸣。", "润土。"])?;
        let mut rs = reread::Stats::default();
        let (_, rep1, _) = explore::run_exploration_with_budget(
            &c1, &r1, &t1, "根？", &g1, None, &base, &q1, &s1, &base, &a1,
            &disp, &m1, &empty_bank, 8, false, &mut rs,
        )?;
        let (t2, r2, c2, g2, _, m2, q2, s2, a2) =
            build_static_4tier_passage(&["春暖。", "冰融。", "溪涨。", "燕归。", "草青。"])?;
        let (_, rep2, _) = explore::run_exploration_with_budget(
            &c2, &r2, &t2, "根？", &g2, None, &base, &q2, &s2, &base, &a2,
            &disp, &m2, &empty_bank, 8, false, &mut rs,
        )?;
        let mut witnesses = Vec::new();
        for (title, rep) in [("篇甲", &rep1), ("篇乙", &rep2)] {
            for hr in &rep.higher_relations {
                if let Some(w) = consolidate::LearningWitness::from_higher_with_workbench(
                    title, hr, &rep.workbench.nodes,
                ) {
                    witnesses.push(w);
                }
            }
        }
        let bank = consolidate::ConsolidatedBank::consolidate(&witnesses);
        assert_eq!(bank.len(), 1);

        let (t3, r3, c3, g3, d3, _, q3, s3, a3) =
            build_static_4tier_passage(&["火起。", "水沸。", "汽升。", "盖动。", "壶响。"])?;
        let mut st3 = explore::start_exploration(&d3, &g3, &base, &q3, &s3, &a3, &bank);
        assert_eq!(st3.consolidated_hits.len(), 1);
        let k_id = st3.wb.nodes.iter()
            .find(|n| n.source == explore::RelationSource::Consolidated)
            .expect("sole consolidated node")
            .id;

        explore::resume_exploration(&mut st3, &c3, &r3, &t3, "根？", &g3, None, &base, 8, &mut rs)?;
        assert_eq!(st3.termination, explore::TerminationReason::PoolExhausted);

        // Idle resume after natural stop is a strict no-op.
        let snap_idle = st3.clone();
        explore::resume_exploration(&mut st3, &c3, &r3, &t3, "根？", &g3, None, &base, 8, &mut rs)?;
        assert_exploration_state_eq(&snap_idle, &st3);

        // Revoking the sole consolidated node restores 1..=6 and MUST re-arm BudgetReached.
        let mut restored = st3.revoke_consolidated(k_id);
        restored.sort_unstable();
        assert_eq!(restored, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(st3.termination, explore::TerminationReason::BudgetReached);

        let m1_before = st3.total_first_checks;
        let vp_before = st3.active_verified_paths().len();
        explore::resume_exploration(&mut st3, &c3, &r3, &t3, "根？", &g3, None, &base, 8, &mut rs)?;
        assert_eq!(st3.total_first_checks - m1_before, 9, "restored leaves must execute M1 checks");
        assert!(st3.active_verified_paths().len() >= vp_before + 4);
        assert_ne!(st3.termination, explore::TerminationReason::BudgetReached);

        // Another idle resume is a strict no-op, and double-revoking does not re-arm.
        let snap_done = st3.clone();
        explore::resume_exploration(&mut st3, &c3, &r3, &t3, "根？", &g3, None, &base, 8, &mut rs)?;
        assert_exploration_state_eq(&snap_done, &st3);
        let term_done = st3.termination;
        assert!(st3.revoke_consolidated(k_id).is_empty());
        assert_eq!(st3.termination, term_done);
        Ok(())
    }

    #[test]
    fn no_learn_probe_b41_paused_exploration_and_loop_answer_resume() -> Result<()> {
        // Part A: 10-row chain via run_exploration_outcome_with_budget (8 + 2 == continuous 10).
        let lines = ["甲。", "乙。", "丙。", "丁。", "戊。", "己。", "庚。", "辛。", "壬。", "癸。"];
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        for i in 0..9 {
            d.m2.insert((2 + i, 3 + i), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        }
        let mut atoms = vec![Atom { row: None, at: 0, slot: 10_900, channel: 1, vector: X }];
        for i in 0..10 {
            atoms.push(Atom { row: Some(i), at: 0, slot: 10_901 + i, channel: 2 + i, vector: X });
        }
        let (tx, rd, cy, mut gg, qe, mut mm, qv, sv) =
            static_fixture(&lines, "根？", &[], &d, None, &atoms, true)?;
        mm.ports.m1.insert((2, 23), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
        gg.rows[0][0].grounded.push((10_950, X));
        gg.rows[0][qe + 1].grounded.push((10_950, X));
        for i in 0..9 {
            gg.rows[i][qe + 1].grounded.push((10_951 + i, X));
            gg.rows[i + 1][qe + 1].grounded.push((10_951 + i, X));
        }
        let base = [0.20; 10];
        let disp = vec![false; 10];
        let bank = consolidate::ConsolidatedBank::default();
        let mut rs = reread::Stats::default();
        let out8 = explore::run_exploration_outcome_with_budget(
            &cy, &rd, &tx, "根？", &gg, None, &base, &qv, &sv, &base, &atoms,
            &disp, &mm, &bank, explore::DEFAULT_MAX_EXPLORE_ROUNDS, false, &mut rs,
        )?;
        let (partial8, rep8, mut state8) = match out8 {
            explore::ExplorationOutcome::Paused { partial_bits, report, state, .. } => {
                (partial_bits, report, state)
            }
            explore::ExplorationOutcome::Completed { .. } => panic!("expected Paused at round 8"),
        };
        assert_eq!(rep8.termination, explore::TerminationReason::BudgetReached);
        assert_eq!(rep8.verified_paths.len(), 8);
        assert!(!partial8[9]);
        assert_eq!(state8.completed_rounds, 8);

        let (compat_bits, compat_rep, _) = explore::run_exploration_with_budget(
            &cy, &rd, &tx, "根？", &gg, None, &base, &qv, &sv, &base, &atoms,
            &disp, &mm, &bank, 8, false, &mut rs,
        )?;
        assert_eq!(compat_bits, partial8);
        assert_eq!(compat_rep.termination, explore::TerminationReason::BudgetReached);

        explore::resume_exploration(&mut state8, &cy, &rd, &tx, "根？", &gg, None, &base, 2, &mut rs)?;
        let (acc10, rep10, _) = explore::finalize_exploration(
            &state8, &cy, &rd, &tx, "根？", &gg, &base, &qv, &sv, &base, &atoms,
            &disp, &mm, false, &mut rs,
        )?;
        assert_eq!(rep10.termination, explore::TerminationReason::PoolExhausted);
        assert_eq!(rep10.verified_paths.len(), 9);
        assert!(acc10[9]);
        assert_check_accounting(&rep10);
        assert_no_verified_reentry(&rep10);

        let out_cont = explore::run_exploration_outcome_with_budget(
            &cy, &rd, &tx, "根？", &gg, None, &base, &qv, &sv, &base, &atoms,
            &disp, &mm, &bank, 10, false, &mut rs,
        )?;
        let (acc_cont, rep_cont) = match out_cont {
            explore::ExplorationOutcome::Completed { accepted_bits, report, .. } => (accepted_bits, report),
            explore::ExplorationOutcome::Paused { .. } => panic!("expected Completed at round 10"),
        };
        assert_eq!(acc10, acc_cont);
        assert_eq!(rep10.total_actual_checks, rep_cont.total_actual_checks);
        assert_eq!(rep10.verified_paths.len(), rep_cont.verified_paths.len());

        // Part B: End-to-end zero-corpus Loop::answer_resumable / resume_answer / Loop::answer.
        let chars = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"];
        let text: Vec<String> = lines.iter().map(|s| (*s).to_owned()).collect();
        let prompt = "根？";
        let memory = SlimHippocampus::from_blocks(std::iter::empty::<&str>(), 31, None, None);
        let brain = Brain {
            context: crate::real_recursive_flywheel::self_explanation::ContextIndex::from_memory(&memory),
            rooms: vec![],
            links: vec![],
            paths: BTreeMap::new(),
            biases: vec![],
            changes: vec![],
        };
        let mut book = blocks::Book::new(&memory, &brain, 31);
        book.known.insert("根".into(), vec![(10_900, X), (10_950, X)]);
        for (i, ch) in chars.iter().enumerate() {
            let mut entries = vec![(10_901 + i, X), (10_950 + i, X)];
            if i + 1 < chars.len() {
                entries.push((10_951 + i, X));
            }
            book.known.insert((*ch).to_owned(), entries);
        }
        let book = std::sync::Arc::new(book);
        let mk_rc = |dual: DualDynamicAttn, port_w: Option<(usize, usize)>| {
            let mut model = Model {
                ports: dual.with_relation_ports(),
                joint: None,
                strength: 1.0,
                consolidated: consolidate::ConsolidatedBank::default(),
            };
            if let Some((qc, tc)) = port_w {
                model.ports.m1.insert((qc, tc), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
            }
            let encoder = Encoder {
                book: Some(book.clone()),
                memory: None,
                vocab: Default::default(),
                contexts: Default::default(),
                referents: Default::default(),
                singletons: Default::default(),
                prior: Default::default(),
                inferred: Default::default(),
                seed: 31,
                frozen: Vec::new(),
                relay: false,
            };
            let reader = Reader {
                assemble: false,
                directed_reread: true,
                inference: Some(model),
                silent: None,
                student: None,
                primer: None,
                memory: SlimHippocampus::from_blocks(std::iter::empty::<&str>(), 31, None, None),
                encoder,
                switch: empty_field(),
                cycle: None,
                course: None,
                verbose: false,
                reread: false,
                cross: true,
            };
            let cycle = Loop {
                guards: Vec::new(),
                feedback: false,
                detail: None,
                abstract_bank: chunks::AbstractRelationBank::default(),
                dual: Some(dual),
                upper: empty_field(),
                middle: None,
                before: None,
            };
            (reader, cycle)
        };
        let (r_probe, c_probe) = mk_rc(empty_dual(), None);
        let op_probe = r_probe.open(&text);
        let g_probe = Graph::with_view(&r_probe, &text, prompt, op_probe.as_ref())?;
        let (_, _, packed) = c_probe.pack_atoms(&r_probe, &g_probe, &g_probe.rows);
        let ch_of = |slot: usize| packed.iter().find(|a| a.slot == slot).map(|a| a.channel).unwrap();
        let ch_r = ch_of(10_900);
        let chs: Vec<usize> = (0..10).map(|i| ch_of(10_901 + i)).collect();

        let mut d_e2e = empty_dual();
        d_e2e.m1.insert((ch_r, chs[0]), [scale3(X, 18.0), [0.; 3], [0.; 3]]);
        for i in 0..9 {
            d_e2e.m2.insert((chs[i], chs[i + 1]), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        }
        let (r_e2e, c_e2e) = mk_rc(d_e2e, Some((2 * ch_r, 2 * chs[9] + 1)));

        let mut cost_cont = Cost::default();
        let ans_cont_e2e = match c_e2e.answer_resumable(&r_e2e, &text, prompt, Some(10), &mut cost_cont)? {
            AnswerOutcome::Completed(ans) => ans,
            AnswerOutcome::Paused { .. } => panic!("continuous 10-round answer must complete"),
        };
        assert!(cost_cont.paused.is_none());
        assert!(ans_cont_e2e.contains("癸。"));
        let exp_cont_e2e = cost_cont.route.as_ref().unwrap().exploration.as_ref().unwrap().clone();

        let mut cost_p = Cost::default();
        let (partial_e2e, cp) = match c_e2e.answer_resumable(&r_e2e, &text, prompt, None, &mut cost_p)? {
            AnswerOutcome::Paused { partial, checkpoint } => (partial, checkpoint),
            AnswerOutcome::Completed(_) => panic!("default 8-round answer must pause"),
        };
        assert!(cost_p.paused.is_none());
        assert!(!partial_e2e.contains("癸。"));
        assert_eq!(cp.state().completed_rounds, 8);
        assert_eq!(cost_p.close.changed, 0);
        assert_eq!(
            cost_p.route.as_ref().unwrap().exploration.as_ref().unwrap().termination,
            explore::TerminationReason::BudgetReached
        );

        let ans_resumed = match c_e2e.resume_answer(&r_e2e, *cp, 2, &mut cost_p)? {
            AnswerOutcome::Completed(ans) => ans,
            AnswerOutcome::Paused { .. } => panic!("resuming 2 rounds must complete"),
        };
        assert!(cost_p.paused.is_none());
        assert_eq!(cost_p.close.changed, 1);
        assert_eq!(ans_resumed, ans_cont_e2e);
        let exp_res_e2e = cost_p.route.as_ref().unwrap().exploration.as_ref().unwrap();
        // Inert shared-room atoms from `Book::known` stay in the pool with zero M1/M2 signal, so
        // the end-to-end run naturally stops with `ZeroSignal` once all 9 chain hops finish.
        assert_eq!(exp_res_e2e.termination, exp_cont_e2e.termination);
        assert_eq!(exp_res_e2e.termination, explore::TerminationReason::ZeroSignal);
        assert_eq!(exp_res_e2e.verified_paths.len(), exp_cont_e2e.verified_paths.len());
        assert_eq!(exp_res_e2e.verified_paths.len(), 9);
        assert_eq!(exp_res_e2e.total_actual_checks, exp_cont_e2e.total_actual_checks);
        assert_check_accounting(exp_res_e2e);
        assert_no_verified_reentry(exp_res_e2e);

        // Compatibility Loop::answer preserves paused checkpoint in cost.paused and clears on completion.
        let mut cost_compat = Cost::default();
        let partial_compat = c_e2e.answer(&r_e2e, &text, prompt, &mut cost_compat)?;
        assert!(!partial_compat.contains("癸。"));
        assert_eq!(cost_compat.close.changed, 0);
        let cp_compat = cost_compat.paused.take().expect("Loop::answer must keep checkpoint in cost.paused");
        let ans_compat = match c_e2e.resume_answer(&r_e2e, *cp_compat, 2, &mut cost_compat)? {
            AnswerOutcome::Completed(ans) => ans,
            AnswerOutcome::Paused { .. } => panic!("resuming compat checkpoint must complete"),
        };
        assert_eq!(ans_compat, ans_cont_e2e);
        assert!(cost_compat.paused.is_none());
        let short_text = text[..2].to_vec();
        let _ = c_e2e.answer(&r_e2e, &short_text, prompt, &mut cost_compat)?;
        assert!(cost_compat.paused.is_none());
        Ok(())
    }

    #[test]
    fn no_learn_probe_b45_forward_passage_counted_actual_vs_upper_bound() -> Result<()> {
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 9.0), [0.; 3], [0.; 3]]);
        d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        let base = [0.20, 0.20, 0.10, 0.20, 0.10, 0.10];
        let mut s_vecs = vec![ActiveDVec::default(); 6];
        s_vecs[0].push(2, X);
        s_vecs[2].push(6, X);
        let q_empty = ActiveDVec::default();

        // 1. Unrooted, all alpha1 == 0: 0 actual checks, upper bound 2.
        let (y1, a1, z2, y2, c0) = d.forward_passage_counted(&base, &q_empty, &s_vecs);
        let (ry1, ra1, rz2, ry2) = d.forward_passage(&base, &q_empty, &s_vecs);
        assert_eq!((y1, a1.clone(), z2, y2), (ry1, ra1, rz2, ry2));
        assert!(a1.iter().all(|&v| v == 0.0));
        assert_eq!((c0.m1_checks, c0.m2_checks, c0.actual(), c0.theoretical_upper_bound), (0, 0, 0, 2));

        // 2. Unrooted, base[0] > tau1 -> alpha1[0] > 0: only forward M2(2, 6) runs.
        let base_hi = [0.50, 0.20, 0.10, 0.20, 0.10, 0.10];
        let (_, a1_hi, _, _, c_hi) = d.forward_passage_counted(&base_hi, &q_empty, &s_vecs);
        assert!(a1_hi[0] > 0.0 && a1_hi[2] == 0.0);
        assert_eq!((c_hi.m1_checks, c_hi.m2_checks, c_hi.actual(), c_hi.theoretical_upper_bound), (0, 1, 1, 2));

        // 3. Both alpha1[0] and alpha1[2] > 0, absent m2_bwd(6, 2) still skipped.
        let base_both = [0.50, 0.20, 0.50, 0.20, 0.10, 0.10];
        let (_, _, _, _, c_both) = d.forward_passage_counted(&base_both, &q_empty, &s_vecs);
        assert_eq!((c_both.m1_checks, c_both.m2_checks, c_both.actual(), c_both.theoretical_upper_bound), (0, 1, 1, 2));

        // 4. Rooted at base[0] = 0.20: M1(1, 2) fires (M1(1, 6) absent), M2(2, 6) fires -> 2 actual, 4 upper.
        let mut q_root = ActiveDVec::default();
        q_root.push(1, X);
        let (_, a1_r, _, _, c_r) = d.forward_passage_counted(&base, &q_root, &s_vecs);
        assert!(a1_r[0] > 0.0);
        assert_eq!((c_r.m1_checks, c_r.m2_checks, c_r.actual(), c_r.theoretical_upper_bound), (1, 1, 2, 4));

        // 5. Full exploration report separates upper bound from actual verification_checks / total_actual_checks.
        d.m1.insert((1, 3), [scale3(Y, 6.0), [0.; 3], [0.; 3]]);
        d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]);
        let atoms = [
            Atom { row: None, at: 0, slot: 10_880, channel: 1, vector: X },
            Atom { row: Some(0), at: 0, slot: 10_881, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 10_882, channel: 3, vector: Y },
            Atom { row: Some(2), at: 0, slot: 10_884, channel: 6, vector: X },
            Atom { row: Some(2), at: 0, slot: 10_885, channel: 7, vector: Y },
        ];
        let (tx, rd, cy, mut gg, qe, mm, qv, sv) =
            static_fixture(&["甲起。", "丙起。", "合点。", "空句。", "闲句。", "余句。"], "根？", &[], &d, None, &atoms, true)?;
        for (slot, v, r_b) in [(10_891, X, 0), (10_892, Y, 1)] {
            gg.rows[0][0].grounded.push((slot, v));
            gg.rows[r_b][qe + 1].grounded.push((slot, v));
        }
        for (slot, v, r_a, r_b) in [(10_894, X, 0, 2), (10_895, Y, 1, 2)] {
            gg.rows[r_a][qe + 1].grounded.push((slot, v));
            gg.rows[r_b][qe + 1].grounded.push((slot, v));
        }
        let bank = consolidate::ConsolidatedBank::default();
        let mut rs = reread::Stats::default();
        let (_, rep, _) = explore::run_exploration_with_budget(
            &cy, &rd, &tx, "根？", &gg, None, &base, &qv, &sv, &base, &atoms,
            &[false; 6], &mm, &bank, 8, false, &mut rs,
        )?;
        assert_eq!(rep.descent_verified_total, 1);
        assert!(rep.verification_forward_checks_upper_bound > 0);
        assert!(
            rep.verification_checks < rep.verification_forward_checks_upper_bound,
            "sparse actual checks ({}) should stay below dense upper bound ({})",
            rep.verification_checks,
            rep.verification_forward_checks_upper_bound
        );
        assert_check_accounting(&rep);
        Ok(())
    }

    #[test]
    fn no_learn_probe_b47_causal_activation_gates_takeover_and_convergence() -> Result<()> {
        // Part A: Consolidated takeover must respect current-passage `base_scores` causal gating.
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 9.0), [0.; 3], [0.; 3]]);
        d.m1.insert((1, 3), [scale3(Y, 6.0), [0.; 3], [0.; 3]]);
        d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]);
        let base_ok = [0.20, 0.20, 0.10, 0.20];
        let base_one_dead = [0.20, -10.0, 0.10, 0.20];
        let base_both_dead = [-10.0, -10.0, 0.10, 0.20];
        let disp = vec![false; 4];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let build_p = |lines: &[&str; 4]| {
            let atoms = [
                Atom { row: None, at: 0, slot: 11_000, channel: 1, vector: X },
                Atom { row: Some(0), at: 0, slot: 11_001, channel: 2, vector: X },
                Atom { row: Some(1), at: 0, slot: 11_002, channel: 3, vector: Y },
                Atom { row: Some(2), at: 0, slot: 11_004, channel: 6, vector: X },
                Atom { row: Some(2), at: 0, slot: 11_005, channel: 7, vector: Y },
            ];
            let (tx, rd, cy, mut g, qe, mm, qv, sv) =
                static_fixture(lines, "根？", &[], &d, None, &atoms, true).unwrap();
            for (slot, v, r_b) in [(11_051, X, 0), (11_052, Y, 1)] {
                g.rows[0][0].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            for (slot, v, r_a, r_b) in [(11_054, X, 0, 2), (11_055, Y, 1, 2)] {
                g.rows[r_a][qe + 1].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            (tx, rd, cy, g, mm, qv, sv, atoms)
        };
        let mut witnesses = Vec::new();
        for (title, lns) in [
            ("篇一", &["甲起。", "丙起。", "合点。", "空句。"]),
            ("篇二", &["风起。", "云起。", "聚点。", "闲句。"]),
        ] {
            let (tx, rd, cy, g, mm, qv, sv, ats) = build_p(lns);
            let mut rs = reread::Stats::default();
            let (_, rep, _) = explore::run_exploration_with_budget(
                &cy, &rd, &tx, "根？", &g, None, &base_ok, &qv, &sv, &base_ok, &ats,
                &disp, &mm, &empty_bank, 8, false, &mut rs,
            )?;
            let hr = rep.higher_relations.iter().find(|h| h.status == explore::HigherStatus::Verified).unwrap();
            witnesses.push(consolidate::LearningWitness::from_higher_with_workbench(
                title, hr, &rep.workbench.nodes,
            ).unwrap());
        }
        let bank = consolidate::ConsolidatedBank::consolidate(&witnesses);
        assert_eq!(bank.len(), 1);

        let (tx3, rd3, cy3, g3, mm3, q3, s3, a3) = build_p(&["火起。", "烟起。", "汇点。", "余句。"]);
        let mut rs = reread::Stats::default();
        // Without bank: Verified -> CandidateOnly -> CandidateOnly.
        for (b, expect_verified) in [(base_ok, true), (base_one_dead, false), (base_both_dead, false)] {
            let (_, rep, _) = explore::run_exploration_with_budget(
                &cy3, &rd3, &tx3, "根？", &g3, None, &b, &q3, &s3, &b, &a3,
                &disp, &mm3, &empty_bank, 8, false, &mut rs,
            )?;
            assert_eq!(rep.descent_verified_total == 1, expect_verified, "without bank base={b:?}");
        }
        // With bank: takeover ONLY when both branches are causally active.
        let st_ok = explore::start_exploration(&d, &g3, &base_ok, &q3, &s3, &a3, &bank);
        assert_eq!(st_ok.consolidated_hits.len(), 1);
        assert!(st_ok.wb.competing_node_ids().is_empty());
        let c_id = st_ok.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap().id;
        let rep_ok = st_ok.wb.evaluate_dag_node(c_id, &d, &base_ok, &q3.lex_seq, Some(a3[0]), &BTreeSet::new());
        assert!(rep_ok.nomination_matches_forward && rep_ok.causal_activation > 0.0);
        for b_dead in [base_one_dead, base_both_dead] {
            let st_dead = explore::start_exploration(&d, &g3, &b_dead, &q3, &s3, &a3, &bank);
            assert!(st_dead.consolidated_hits.is_empty(), "inactive base={b_dead:?} must not take over");
            assert_eq!(st_dead.wb.competing_node_ids().len(), 4);
            let rep_dead = st_ok.wb.evaluate_dag_node(c_id, &d, &b_dead, &q3.lex_seq, Some(a3[0]), &BTreeSet::new());
            assert!((rep_dead.nomination_weight - st_ok.wb.nodes[c_id].premise_weight).abs() < 1e-9);
            assert_eq!(rep_dead.causal_activation, 0.0);
        }

        // Part B: Weak G2 with positive nomination but zero activation cannot borrow G1's activation.
        let mut d2 = empty_dual();
        d2.m1.insert((1, 2), [scale3(X, 9.0), [0.; 3], [0.; 3]]);
        d2.m1.insert((1, 3), [[0.; 3], scale3(Y, 6.0), [0.; 3]]);
        d2.m1.insert((1, 4), [scale3(Z, 5.0), [0.; 3], [0.; 3]]);
        d2.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d2.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]);
        d2.m2.insert((7, 8), [[0.; 3], scale3(X, 8.0), [0.; 3]]);
        d2.m2.insert((4, 9), [[0.; 3], [0.; 3], scale3(Z, 8.0)]);
        let r_x = Atom { row: None, at: 0, slot: 11_100, channel: 1, vector: X };
        let r_y = Atom { row: None, at: 0, slot: 11_109, channel: 1, vector: Y };
        let ats2 = [
            r_x,
            Atom { row: Some(0), at: 0, slot: 11_101, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 11_102, channel: 3, vector: Y },
            Atom { row: Some(2), at: 0, slot: 11_104, channel: 6, vector: X },
            Atom { row: Some(2), at: 0, slot: 11_105, channel: 7, vector: Y },
            Atom { row: Some(3), at: 0, slot: 11_103, channel: 4, vector: Z },
            Atom { row: Some(4), at: 0, slot: 11_106, channel: 8, vector: X },
            Atom { row: Some(4), at: 0, slot: 11_107, channel: 9, vector: Z },
            r_y,
        ];
        let (tx, rd, cy, mut g, qe, _, qv, sv) = static_fixture(
            &["甲起。", "丙起。", "合点。", "旁起。", "再合。"],
            "根？", &[], &d2, None, &ats2, true,
        )?;
        for (slot, v, r_b) in [(11_151, X, 0), (11_152, Y, 1), (11_153, Z, 3)] {
            g.rows[0][0].grounded.push((slot, v));
            g.rows[r_b][qe + 1].grounded.push((slot, v));
        }
        for (slot, v, r_a, r_b) in [(11_154, X, 0, 2), (11_155, Y, 1, 2), (11_156, Y, 2, 4), (11_157, Z, 3, 4)] {
            g.rows[r_a][qe + 1].grounded.push((slot, v));
            g.rows[r_b][qe + 1].grounded.push((slot, v));
        }
        let base5 = [0.20, 0.20, 0.10, 0.20, 0.10];
        let mut st = explore::start_exploration(&d2, &g, &base5, &qv, &sv, &ats2, &empty_bank);
        explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &g, None, &base5, 10, &mut rs)?;
        let g2_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::DerivedRelation && n.atom.channel == 7).unwrap().id;
        let k_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(2)).unwrap().id;
        let m_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::DerivedRelation && n.atom.row == Some(4) && n.derivation.as_ref().is_some_and(|op| op.via_node_id == k_id)).unwrap().id;
        let n_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(4)).unwrap().id;
        let weak_ry = Atom { vector: [0.0, 0.01, (0.9999f64).sqrt()], ..r_y };
        let ov_weak: BTreeMap<usize, Option<Atom>> = [(8, Some(weak_ry))].into_iter().collect();
        let empty = BTreeSet::new();
        for nid in [g2_id, k_id, m_id, n_id] {
            let intact = st.wb.evaluate_dag_node(nid, &d2, &base5, &qv.lex_seq, Some(r_y), &empty);
            assert!(intact.nomination_matches_forward && intact.causal_activation > 0.0, "intact nid={nid}");
            let weak = st.wb.evaluate_dag_node_with_root_overrides(nid, &d2, &base5, &qv.lex_seq, Some(r_x), &ov_weak, &empty);
            assert!(weak.nomination_weight > 0.0, "nomination stays positive for nid={nid}");
            assert_eq!(weak.causal_activation, 0.0, "weak G2 must gate causal_activation to 0 for nid={nid}");
        }
        Ok(())
    }

    #[test]
    fn no_learn_probe_b48_multilevel_port_lift_and_nested_dual_root_recall() -> Result<()> {
        b48_cases(|_| Ok(()))
    }

    // Share the exact two-passage proof construction with the M4 successor probe.
    fn b48_cases(mut inspect: impl FnMut(m4::Nested<'_>) -> Result<()>) -> Result<()> {
        let p1_lines = ["甲起。", "丙起。", "合点。", "旁起。", "再合。", "终结。"];
        let p2_lines = ["甲来。", "丙来。", "合流。", "旁来。", "再来。", "终点。"];
        let p3_lines = ["甲生。", "丙生。", "合处。", "旁生。", "再生。", "终处。"];
        let base = [0.20, 0.20, 0.10, 0.20, 0.10, 0.10];
        let high_base = [0.60; 6];
        let disp = vec![false; 6];
        let empty_bank = consolidate::ConsolidatedBank::default();

        for (dual_root, ry_ch) in [(false, 1usize), (true, 1usize), (true, 12usize)] {
            let mut sigs = Vec::new();
            let mut cross_order = Vec::new();
            for g2_stronger in [false, true] {
                let (w_a, w_c) = if g2_stronger { (6.0, 9.0) } else { (9.0, 6.0) };
                let mut d = empty_dual();
                d.m1.insert((1, 2), [scale3(X, w_a), [0.; 3], [0.; 3]]);
                if dual_root {
                    d.m1.insert((ry_ch, 3), [[0.; 3], scale3(Y, w_c), [0.; 3]]);
                } else {
                    d.m1.insert((1, 3), [scale3(Y, w_c), [0.; 3], [0.; 3]]);
                }
                d.m1.insert((1, 4), [scale3(Z, 5.0), [0.; 3], [0.; 3]]);
                d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
                d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]);
                d.m2.insert((7, 8), [[0.; 3], scale3(X, 8.0), [0.; 3]]);
                d.m2.insert((4, 9), [[0.; 3], [0.; 3], scale3(Z, 8.0)]);
                d.m2.insert((8, 10), [scale3(X, 7.0), [0.; 3], [0.; 3]]);
                let r_x = Atom { row: None, at: 0, slot: 11_200, channel: 1, vector: X };
                let r_y = Atom { row: None, at: 0, slot: 11_209, channel: ry_ch, vector: Y };
                let mut atoms = vec![
                    r_x,
                    Atom { row: Some(0), at: 0, slot: 11_201, channel: 2, vector: X },
                    Atom { row: Some(1), at: 0, slot: 11_202, channel: 3, vector: Y },
                    Atom { row: Some(2), at: 0, slot: 11_204, channel: 6, vector: X },
                    Atom { row: Some(2), at: 0, slot: 11_205, channel: 7, vector: Y },
                    Atom { row: Some(3), at: 0, slot: 11_203, channel: 4, vector: Z },
                    Atom { row: Some(4), at: 0, slot: 11_206, channel: 8, vector: X },
                    Atom { row: Some(4), at: 0, slot: 11_207, channel: 9, vector: Z },
                    Atom { row: Some(5), at: 0, slot: 11_208, channel: 10, vector: X },
                ];
                if dual_root {
                    atoms.push(r_y);
                }
                let mk_graph = |lines: &[&str; 6], ats: &[Atom]| {
                    let (tx, rd, cy, mut g, qe, mm, qv, sv) =
                        static_fixture(lines, "根？", &[], &d, None, ats, true).unwrap();
                    for (slot, v, r_b) in [(11_251, X, 0), (11_252, Y, 1), (11_253, Z, 3)] {
                        g.rows[0][0].grounded.push((slot, v));
                        g.rows[r_b][qe + 1].grounded.push((slot, v));
                    }
                    for (slot, v, r_a, r_b) in [
                        (11_254, X, 0, 2),
                        (11_255, Y, 1, 2),
                        (11_256, Y, 2, 4),
                        (11_257, Z, 3, 4),
                        (11_258, X, 4, 5),
                    ] {
                        g.rows[r_a][qe + 1].grounded.push((slot, v));
                        g.rows[r_b][qe + 1].grounded.push((slot, v));
                    }
                    (tx, rd, cy, g, mm, qv, sv)
                };
                let mut n_witnesses = Vec::new();
                for (title, lns) in [("篇一", &p1_lines), ("篇二", &p2_lines)] {
                    let (tx, rd, cy, g, mm, qv, sv) = mk_graph(lns, &atoms);
                    let mut rs = reread::Stats::default();
                    let (_, rep, _) = explore::run_exploration_with_budget(
                        &cy, &rd, &tx, "根？", &g, None, &base, &qv, &sv, &base, &atoms,
                        &disp, &mm, &empty_bank, 10, false, &mut rs,
                    )?;
                    let hr_n = rep.higher_relations.iter()
                        .find(|h| h.status == explore::HigherStatus::Verified && h.shared_target_row == 4)
                        .expect("verified second convergence N");
                    let w_n = consolidate::LearningWitness::from_higher_with_workbench(
                        title, hr_n, &rep.workbench.nodes,
                    ).expect("witness for N");
                    let tree = w_n.proof_tree.as_ref().unwrap();
                    assert_eq!(tree.verify_descent_tree(), (true, 4, 7), "dual={dual_root} ry_ch={ry_ch} g2s={g2_stronger}");
                    n_witnesses.push(w_n);
                }
                sigs.push(n_witnesses[0].proof_tree.as_ref().unwrap().structural_signature());
                let bank_n = consolidate::ConsolidatedBank::consolidate(&n_witnesses);
                assert_eq!(bank_n.len(), 1, "N must consolidate (dual={dual_root} ry_ch={ry_ch} g2s={g2_stronger})");
                assert_eq!(bank_n.entries[0].max_proof_tier, 4);
                cross_order.push(n_witnesses.swap_remove(usize::from(g2_stronger)));

                // Negative control: flip M's active_port_index to wrong port -> verify_descent_tree fails!
                let mut bad_tree = bank_n.entries[0].proof_tree.clone().unwrap();
                let m_node = bad_tree.children.iter_mut()
                    .find(|s| s.child.children.first().is_some_and(|v| v.child.source == explore::RelationSource::ConvergentHigher))
                    .unwrap();
                m_node.child.active_port_index = Some(1 - m_node.child.active_port_index.unwrap());
                assert!(!bad_tree.verify_descent_tree().0);

                // Recall on fresh passage 3 (and original passage 1).
                for lns in [&p1_lines, &p3_lines] {
                    let (tx, rd, cy, g3, mm, q3, s3) = mk_graph(lns, &atoms);
                    if lns == &p3_lines {
                        inspect(m4::Nested {
                            text: &tx, reader: &rd, cycle: &cy, graph: &g3, model: &mm,
                            query: &q3, rows: &s3, base: &base, atoms: &atoms, bank: &bank_n,
                        })?;
                    }
                    let elig: BTreeSet<usize> = (1..=8).collect();
                    let mut cur = consolidate::RecallCursor::default();
                    let (hits, status) = bank_n.recall_on_passage_with_budget(&d, &g3, &atoms, &elig, 4096, &mut cur);
                    assert_eq!(hits.len(), 1, "N must recall (dual={dual_root} ry_ch={ry_ch} g2s={g2_stronger})");
                    assert!(!status.budget_exhausted && status.incomplete_entry_ids.is_empty());
                    assert_eq!(hits[0].bound_root_tuple.len(), 3);
                    if dual_root {
                        assert!(hits[0].bound_root_tuple.contains(&0) && hits[0].bound_root_tuple.contains(&9));
                    }
                    let st = explore::start_exploration(&d, &g3, &base, &q3, &s3, &atoms, &bank_n);
                    assert_eq!(st.consolidated_hits.len(), 1);
                    let n_cons = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap().id;
                    assert!(st.wb.verify_recursive_descent(n_cons, &d, &g3, None).verified);
                    let empty = BTreeSet::new();
                    let ok_x = st.wb.evaluate_dag_node(n_cons, &d, &base, &q3.lex_seq, Some(r_x), &empty);
                    assert!(ok_x.nomination_matches_forward && ok_x.causal_activation > 0.0);
                    if dual_root {
                        let ok_y = st.wb.evaluate_dag_node(n_cons, &d, &base, &q3.lex_seq, Some(r_y), &empty);
                        assert!(ok_y.nomination_matches_forward && ok_y.causal_activation > 0.0);
                        for rid in [0usize, 9usize] {
                            let abl = st.wb.evaluate_dag_node(n_cons, &d, &high_base, &q3.lex_seq, Some(r_x), &BTreeSet::from([rid]));
                            assert_eq!((abl.nomination_weight, abl.causal_activation), (0.0, 0.0));
                        }
                        // Dropping R_y from atoms prevents recall of nested dual-root N.
                        let ats_no_ry = &atoms[..9];
                        let (_, _, _, g_no, _, _, _) = mk_graph(lns, ats_no_ry);
                        assert!(bank_n.recall_on_passage(&d, &g_no, ats_no_ry, &elig).0.is_empty());
                    }
                }
            }
            assert_eq!(sigs[0], sigs[1], "N structural_signature must be invariant to branch strength order");
            assert_eq!(
                consolidate::ConsolidatedBank::consolidate(&cross_order).len(),
                1,
                "opposite branch-strength orders must merge into one entry (dual={dual_root} ry_ch={ry_ch})"
            );
        }
        Ok(())
    }

    #[test]
    fn no_learn_probe_b46_batch_answer_all_and_grade_isolate_paused() -> Result<()> {
        let lines = ["甲。", "乙。", "丙。", "丁。", "戊。", "己。", "庚。", "辛。", "壬。", "癸。"];
        let chars = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"];
        let text: Vec<String> = lines.iter().map(|s| (*s).to_owned()).collect();
        let memory = SlimHippocampus::from_blocks(std::iter::empty::<&str>(), 31, None, None);
        let brain = Brain {
            context: crate::real_recursive_flywheel::self_explanation::ContextIndex::from_memory(&memory),
            rooms: vec![],
            links: vec![],
            paths: BTreeMap::new(),
            biases: vec![],
            changes: vec![],
        };
        let mut book = blocks::Book::new(&memory, &brain, 31);
        book.known.insert("根".into(), vec![(11_300, X), (11_350, X)]);
        for (i, ch) in chars.iter().enumerate() {
            let mut entries = vec![(11_301 + i, X), (11_350 + i, X)];
            if i + 1 < chars.len() {
                entries.push((11_351 + i, X));
            }
            book.known.insert((*ch).to_owned(), entries);
        }
        let book = std::sync::Arc::new(book);
        let mk_reader = |dual: DualDynamicAttn, port_w: Option<(usize, usize)>, assemble: bool, with_student: bool| {
            let mut model = Model {
                ports: dual.with_relation_ports(),
                joint: None,
                strength: 1.0,
                consolidated: consolidate::ConsolidatedBank::default(),
            };
            if let Some((qc, tc)) = port_w {
                model.ports.m1.insert((qc, tc), [scale3(X, 25.0), [0.; 3], [0.; 3]]);
            }
            let cycle = Loop {
                guards: Vec::new(),
                feedback: false,
                detail: None,
                abstract_bank: chunks::AbstractRelationBank::default(),
                dual: Some(dual),
                upper: empty_field(),
                middle: None,
                before: None,
            };
            Reader {
                assemble,
                directed_reread: true,
                inference: Some(model),
                silent: None,
                student: with_student.then(seminar::Student::default),
                primer: None,
                memory: SlimHippocampus::from_blocks(std::iter::empty::<&str>(), 31, None, None),
                encoder: Encoder {
                    book: Some(book.clone()),
                    memory: None,
                    vocab: Default::default(),
                    contexts: Default::default(),
                    referents: Default::default(),
                    singletons: Default::default(),
                    prior: Default::default(),
                    inferred: Default::default(),
                    seed: 31,
                    frozen: Vec::new(),
                    relay: false,
                },
                switch: empty_field(),
                cycle: Some(cycle),
                course: None,
                verbose: false,
                reread: false,
                cross: true,
            }
        };
        let r_probe = mk_reader(empty_dual(), None, false, false);
        let op = r_probe.open(&text);
        let g = Graph::with_view(&r_probe, &text, "根？", op.as_ref())?;
        let (_, _, packed) = r_probe.cycle.as_ref().unwrap().pack_atoms(&r_probe, &g, &g.rows);
        let ch_of = |slot: usize| packed.iter().find(|a| a.slot == slot).map(|a| a.channel).unwrap();
        let ch_r = ch_of(11_300);
        let chs: Vec<usize> = (0..10).map(|i| ch_of(11_301 + i)).collect();
        let mut d = empty_dual();
        d.m1.insert((ch_r, chs[0]), [scale3(X, 18.0), [0.; 3], [0.; 3]]);
        for i in 0..9 {
            d.m2.insert((chs[i], chs[i + 1]), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        }
        let mut lessons = BTreeMap::new();
        lessons.insert("链篇".to_owned(), text.clone());

        // Case A: Both pause at default 8 rounds with assemble=true; answer/swapped stay empty.
        let r_a = mk_reader(d.clone(), Some((2 * ch_r, 2 * chs[9] + 1)), true, false);
        let qs_paused = vec![
            ["链篇".to_owned(), "根？".to_owned()],
            ["链篇".to_owned(), "根？".to_owned()],
        ];
        let mut atts_a = super::super::super::super::answer_all(&r_a, &lessons, &qs_paused)?;
        assert_eq!(atts_a.len(), 2);
        for a in &atts_a {
            assert!(a.paused.is_some());
            assert!(a.answer.is_empty() && a.swapped.is_empty() && !a.rotated);
            assert!(a.original.is_none() && a.silent.is_none());
            let partial = a.partial.as_deref().unwrap();
            assert!(partial.contains("甲。") && !partial.contains("癸。"));
        }
        let key_a = vec![
            ["链篇".to_owned(), "根？".to_owned(), "甲。乙。癸。".to_owned()],
            ["链篇".to_owned(), "根？".to_owned(), "甲。乙。癸。".to_owned()],
        ];
        super::super::super::super::grade("全暂停", &lessons, &qs_paused, &atts_a, &key_a, false)?;
        let cp = atts_a[0].paused.take().unwrap();
        let mut rc = Cost::default();
        match r_a.cycle.as_ref().unwrap().resume_answer(&r_a, *cp, 2, &mut rc)? {
            AnswerOutcome::Completed(ans) => assert!(ans.contains("癸。")),
            AnswerOutcome::Paused { .. } => panic!("resuming 2 rounds must complete"),
        }

        // Case B: Enabling Student::default() (and silent) MUST NOT panic on missing draft.
        let mut r_stu = mk_reader(d.clone(), Some((2 * ch_r, 2 * chs[9] + 1)), true, true);
        r_stu.silent = Some(seminar::Student::default());
        let atts_b = super::super::super::super::answer_all(&r_stu, &lessons, &qs_paused)?;
        assert!(atts_b.iter().all(|a| a.paused.is_some() && a.original.is_none() && a.silent.is_none() && a.answer.is_empty()));

        // Case C: Mixed [paused, completed] on same title -> paused never leaks into completed swapped.
        let r_c = mk_reader(d, Some((2 * ch_r, 2 * chs[9] + 1)), false, true);
        let qs_mix = vec![
            ["链篇".to_owned(), "根？".to_owned()],
            ["链篇".to_owned(), "旁？".to_owned()],
        ];
        let atts_c = super::super::super::super::answer_all(&r_c, &lessons, &qs_mix)?;
        assert!(atts_c[0].paused.is_some() && atts_c[1].paused.is_none());
        assert!(atts_c[0].swapped.is_empty() && atts_c[1].swapped.is_empty());
        assert!(!atts_c[0].rotated && !atts_c[1].rotated);
        let key_c = vec![
            ["链篇".to_owned(), "根？".to_owned(), "甲。乙。癸。".to_owned()],
            ["链篇".to_owned(), "旁？".to_owned(), "甲。".to_owned()],
        ];
        super::super::super::super::grade("混合", &lessons, &qs_mix, &atts_c, &key_c, false)?;

        // Case D: [paused, completed, completed] -> only the 2 completed attempts rotate.
        let qs_mix3 = vec![
            ["链篇".to_owned(), "根？".to_owned()],
            ["链篇".to_owned(), "旁？".to_owned()],
            ["链篇".to_owned(), "止？".to_owned()],
        ];
        let atts_d = super::super::super::super::answer_all(&r_c, &lessons, &qs_mix3)?;
        assert!(atts_d[0].paused.is_some() && !atts_d[0].rotated && atts_d[0].swapped.is_empty());
        assert!(atts_d[1].paused.is_none() && atts_d[1].rotated);
        assert!(atts_d[2].paused.is_none() && atts_d[2].rotated);
        Ok(())
    }

    #[test]
    fn no_learn_probe_b49_unbound_foreign_root_rejected_even_when_dual_projecting() -> Result<()> {
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 9.0), [0.; 3], [0.; 3]]);
        d.m1.insert((1, 3), [[0.; 3], scale3(Y, 6.0), [0.; 3]]);
        d.m1.insert((1, 4), [scale3(Z, 5.0), [0.; 3], [0.; 3]]);
        d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]);
        d.m2.insert((7, 8), [[0.; 3], scale3(X, 8.0), [0.; 3]]);
        d.m2.insert((4, 9), [[0.; 3], [0.; 3], scale3(Z, 8.0)]);
        let r_x = Atom { row: None, at: 0, slot: 11_400, channel: 1, vector: X };
        let r_y = Atom { row: None, at: 0, slot: 11_409, channel: 1, vector: Y };
        let atoms = [
            r_x,
            Atom { row: Some(0), at: 0, slot: 11_401, channel: 2, vector: X },
            Atom { row: Some(1), at: 0, slot: 11_402, channel: 3, vector: Y },
            Atom { row: Some(2), at: 0, slot: 11_404, channel: 6, vector: X },
            Atom { row: Some(2), at: 0, slot: 11_405, channel: 7, vector: Y },
            Atom { row: Some(3), at: 0, slot: 11_403, channel: 4, vector: Z },
            Atom { row: Some(4), at: 0, slot: 11_406, channel: 8, vector: X },
            Atom { row: Some(4), at: 0, slot: 11_407, channel: 9, vector: Z },
            r_y,
        ];
        let (tx, rd, cy, mut g, qe, _, qv, sv) = static_fixture(
            &["甲起。", "丙起。", "合点。", "旁起。", "再合。"],
            "根？", &[], &d, None, &atoms, true,
        )?;
        for (slot, v, r_b) in [(11_451, X, 0), (11_452, Y, 1), (11_453, Z, 3)] {
            g.rows[0][0].grounded.push((slot, v));
            g.rows[r_b][qe + 1].grounded.push((slot, v));
        }
        for (slot, v, r_a, r_b) in [(11_454, X, 0, 2), (11_455, Y, 1, 2), (11_456, Y, 2, 4), (11_457, Z, 3, 4)] {
            g.rows[r_a][qe + 1].grounded.push((slot, v));
            g.rows[r_b][qe + 1].grounded.push((slot, v));
        }
        let base = [0.20, 0.20, 0.10, 0.20, 0.10];
        let high = [0.60; 5];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let mut st = explore::start_exploration(&d, &g, &base, &qv, &sv, &atoms, &empty_bank);
        let mut rs = reread::Stats::default();
        explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &g, None, &base, 10, &mut rs)?;
        let g1_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::DerivedRelation && n.atom.channel == 6).unwrap().id;
        let k_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(2)).unwrap().id;
        let m_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::DerivedRelation && n.atom.row == Some(4) && n.derivation.as_ref().is_some_and(|op| op.via_node_id == k_id)).unwrap().id;
        let n_id = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::ConvergentHigher && n.atom.row == Some(4)).unwrap().id;

        let foreign_diag_unit = Atom { row: None, at: 0, slot: 99_999, channel: 1, vector: unit3([1.0, 1.0, 0.0]) };
        let foreign_diag_raw = Atom { row: None, at: 0, slot: 99_999, channel: 1, vector: [1.0, 1.0, 0.0] };
        let foreign_x = Atom { row: None, at: 0, slot: 99_999, channel: 1, vector: X };
        let empty = BTreeSet::new();
        for nid in [g1_id, k_id, m_id, n_id] {
            for b in [base, high] {
                for bad in [foreign_diag_unit, foreign_diag_raw, foreign_x] {
                    let rep = st.wb.evaluate_dag_node(nid, &d, &b, &qv.lex_seq, Some(bad), &empty);
                    assert_eq!((rep.nomination_weight, rep.causal_activation), (0.0, 0.0), "nid={nid} bad={bad:?}");
                    assert!(!rep.nomination_matches_forward);
                }
            }
        }
        // Bound roots and explicit per-ID overrides continue to work; same-slot scaled root does not spoof exact match.
        assert!(st.wb.evaluate_dag_node(k_id, &d, &base, &qv.lex_seq, Some(r_x), &empty).nomination_matches_forward);
        assert!(st.wb.evaluate_dag_node(k_id, &d, &base, &qv.lex_seq, Some(r_y), &empty).nomination_matches_forward);
        let scaled_x = Atom { vector: [2.0, 0.0, 0.0], ..r_x };
        assert!(!st.wb.evaluate_dag_node(k_id, &d, &base, &qv.lex_seq, Some(scaled_x), &empty).nomination_matches_forward);
        let ov_ok: BTreeMap<usize, Option<Atom>> = [(0, Some(r_x))].into_iter().collect();
        assert!(st.wb.evaluate_dag_node_with_root_overrides(k_id, &d, &base, &qv.lex_seq, None, &ov_ok, &empty).nomination_weight > 0.0);
        let rev_x = Atom { vector: [-1.0, 0.0, 0.0], ..r_x };
        let ov_rev: BTreeMap<usize, Option<Atom>> = [(0, Some(rev_x))].into_iter().collect();
        assert_eq!(st.wb.evaluate_dag_node_with_root_overrides(k_id, &d, &high, &qv.lex_seq, None, &ov_rev, &empty).causal_activation, 0.0);
        Ok(())
    }

    #[test]
    fn no_learn_probe_b50_truncated_proof_tree_and_bound_proof_rejected() -> Result<()> {
        let mut d = empty_dual();
        d.m1.insert((1, 2), [scale3(X, 9.0), [0.; 3], [0.; 3]]);
        d.m1.insert((1, 3), [scale3(Y, 6.0), [0.; 3], [0.; 3]]);
        d.m2.insert((2, 6), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
        d.m2.insert((3, 7), [[0.; 3], scale3(Y, 8.0), [0.; 3]]);
        let base = [0.20, 0.20, 0.10, 0.20];
        let disp = vec![false; 4];
        let empty_bank = consolidate::ConsolidatedBank::default();
        let collect = |title: &str, lns: &[&str; 4]| -> Result<consolidate::LearningWitness> {
            let atoms = [
                Atom { row: None, at: 0, slot: 11_500, channel: 1, vector: X },
                Atom { row: Some(0), at: 0, slot: 11_501, channel: 2, vector: X },
                Atom { row: Some(1), at: 0, slot: 11_502, channel: 3, vector: Y },
                Atom { row: Some(2), at: 0, slot: 11_504, channel: 6, vector: X },
                Atom { row: Some(2), at: 0, slot: 11_505, channel: 7, vector: Y },
            ];
            let (tx, rd, cy, mut g, qe, mm, qv, sv) = static_fixture(lns, "根？", &[], &d, None, &atoms, true)?;
            for (slot, v, r_b) in [(11_551, X, 0), (11_552, Y, 1)] {
                g.rows[0][0].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            for (slot, v, r_a, r_b) in [(11_554, X, 0, 2), (11_555, Y, 1, 2)] {
                g.rows[r_a][qe + 1].grounded.push((slot, v));
                g.rows[r_b][qe + 1].grounded.push((slot, v));
            }
            let mut rs = reread::Stats::default();
            let (_, rep, _) = explore::run_exploration_with_budget(
                &cy, &rd, &tx, "根？", &g, None, &base, &qv, &sv, &base, &atoms,
                &disp, &mm, &empty_bank, 8, false, &mut rs,
            )?;
            let hr = rep.higher_relations.iter().find(|h| h.status == explore::HigherStatus::Verified).unwrap();
            Ok(consolidate::LearningWitness::from_higher_with_workbench(title, hr, &rep.workbench.nodes).unwrap())
        };
        let mut w1 = collect("篇一", &["甲起。", "丙起。", "合点。", "空句。"])?;
        let mut w2 = collect("篇二", &["风起。", "云起。", "聚点。", "闲句。"])?;
        let w1_t = collect("篇一", &["甲起。", "丙起。", "合点。", "空句。"])?;
        let w2_t = collect("篇二", &["风起。", "云起。", "聚点。", "闲句。"])?;
        let bank_ok = consolidate::ConsolidatedBank::consolidate(&[w1_t, w2_t]);
        assert_eq!(bank_ok.len(), 1);

        // Passage with ONLY root and target channels 6, 7 (missing intermediate premises A & C).
        let ats_short = [
            Atom { row: None, at: 0, slot: 11_500, channel: 1, vector: X },
            Atom { row: Some(2), at: 0, slot: 11_504, channel: 6, vector: X },
            Atom { row: Some(2), at: 0, slot: 11_505, channel: 7, vector: Y },
        ];
        let (_, _, _, g_s, _, q_s, s_s) = {
            let (tx, rd, cy, g, _, mm, qv, sv) =
                static_fixture(&["空。", "空。", "合点。", "空。"], "根？", &[], &d, None, &ats_short, true)?;
            (tx, rd, cy, g, mm, qv, sv)
        };
        let elig_s: BTreeSet<usize> = [1, 2].into_iter().collect();
        let st_ok = explore::start_exploration(&d, &g_s, &base, &q_s, &s_s, &ats_short, &bank_ok);
        assert!(st_ok.consolidated_hits.is_empty());
        assert_eq!(st_ok.wb.competing_node_ids().len(), 2);

        // Truncate both DerivedRelation branches (empty children, forward=None / Some(true)).
        for fwd_val in [None, Some(true)] {
            for orc_val in [None, Some(1)] {
                let mut bank_trunc = bank_ok.clone();
                let tree = bank_trunc.entries[0].proof_tree.as_mut().unwrap();
                for step in &mut tree.children {
                    step.child.children.clear();
                    step.child.forward = fwd_val;
                    step.child.origin_root_channel = orc_val;
                }
                assert!(!tree.is_well_formed());
                assert!(!tree.verify_descent_tree().0);
                assert!(!bank_trunc.entries[0].verify_proof_conditions_on_passage(&d, &g_s, &ats_short[0], &ats_short, &elig_s).0);
                let st_t = explore::start_exploration(&d, &g_s, &base, &q_s, &s_s, &ats_short, &bank_trunc);
                assert!(st_t.consolidated_hits.is_empty(), "truncated DerivedRelation must be rejected");
                assert_eq!(st_t.wb.competing_node_ids().len(), 2);
            }
        }
        // ConvergentHigher with raw Original leaves directly as branches is rejected.
        let mut bank_raw = bank_ok.clone();
        for step in &mut bank_raw.entries[0].proof_tree.as_mut().unwrap().children {
            step.child.source = explore::RelationSource::Original;
            step.child.children.clear();
            step.child.forward = None;
            step.child.origin_root_channel = None;
        }
        assert!(!bank_raw.entries[0].proof_tree.as_ref().unwrap().verify_descent_tree().0);
        assert!(explore::start_exploration(&d, &g_s, &base, &q_s, &s_s, &ats_short, &bank_raw).consolidated_hits.is_empty());

        // Truncated witnesses cannot consolidate.
        for w in [&mut w1, &mut w2] {
            for step in &mut w.proof_tree.as_mut().unwrap().children {
                step.child.children.clear();
                step.child.forward = None;
            }
        }
        assert!(consolidate::ConsolidatedBank::consolidate(&[w1, w2]).is_empty());

        // Direct BoundProofNode::Convergent(Leaf, Leaf) is rejected by compute_consolidated_weight.
        let wb = explore::RelationWorkbench::from_initial_atoms(&ats_short);
        let bad_proof = workbench::ConsolidatedNodeProof {
            root_id_a: 0,
            root_a: ats_short[0],
            root_id_b: 0,
            root_b: ats_short[0],
            bound_roots: vec![(0, ats_short[0])],
            root_tuple: vec![0, 0],
            tree: workbench::BoundProofNode::Convergent {
                branch_a: Box::new(workbench::BoundProofNode::Leaf { atom_id: 1, root_id: None }),
                rot_a: ID3,
                branch_b: Box::new(workbench::BoundProofNode::Leaf { atom_id: 2, root_id: None }),
                rot_b: ROT_Y_TO_X,
            },
        };
        let (nom, act, axis, checks) = wb.compute_consolidated_weight(&bad_proof, &d, &base, &q_s.lex_seq);
        assert_eq!((nom, act, checks), (0.0, 0.0, 0));
        assert!(axis.is_none());
        Ok(())
    }
}
