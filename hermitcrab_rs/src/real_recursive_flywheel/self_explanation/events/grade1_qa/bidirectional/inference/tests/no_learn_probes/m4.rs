//! Fixed-fixture M4. All observers run after inference; no teacher feedback or book opening.
use super::*;
use consolidate::ConsolidatedBank as Bank;
use explore::ExplorationReport as Run;

const BASE: [f64; 4] = [0.20, 0.20, 0.10, 0.20];
const THIRD: [&str; 4] = ["火起。", "烟起。", "汇点。", "余句。"];

// B47 geometry, with explicit single-factor interventions on the third passage.
#[derive(Clone, Copy, Default)]
struct Change {
    same_site: bool,
    pv: bool,
    missing: bool,
    feedback: bool,
    remove_root: bool,
    swap_vias: bool,
    flip_first: bool,
    basis: [Matrix; 8],
}

fn control() -> Change {
    Change { basis: [ID3; 8], ..Change::default() }
}

fn mv(m: Matrix, v: Vector) -> Vector {
    m.map(|row| dot3(row, v))
}

// u^T W v: transform each endpoint separately, W' = R_src W R_dst^T.
fn block(u: Vector, v: Vector, gain: f64) -> Matrix {
    u.map(|a| scale3(v, a * gain))
}

struct Case {
    text: Vec<String>,
    reader: Reader,
    cycle: Loop,
    graph: Graph,
    opening: blocks::Opening,
    model: Model,
    query: ActiveDVec,
    rows: Vec<ActiveDVec>,
    atoms: Vec<Atom>,
    before: Vec<f64>,
}

type Output = (Vec<bool>, Run, Report);

impl Case {
    fn new(lines: &[&str; 4], gain: f64, change: Change) -> Result<Self> {
        let rot = |ch: usize, v| mv(change.basis[ch], v);
        let mut d = empty_dual();
        d.m1.insert((1, 2), block(rot(1, X), rot(2, X), 9.));
        d.m1.insert((1, 3), block(rot(1, X), rot(3, Y), 6.));
        d.m2.insert((2, 6), block(rot(2, X), rot(6, X), gain));
        d.m2.insert((3, 7), block(rot(3, Y), rot(7, Y), gain));
        let row = usize::from(!change.same_site);
        let mut atoms = vec![
            Atom { row: None, at: 0, slot: 11000, channel: 1, vector: rot(1, X) },
            Atom { row: Some(0), at: 0, slot: 11001, channel: 2, vector: rot(2, X) },
            Atom { row: Some(row), at: 0, slot: 11002, channel: 3, vector: rot(3, Y) },
            Atom { row: Some(2), at: 0, slot: 11004, channel: 6, vector: rot(6, X) },
            Atom { row: Some(2), at: 0, slot: 11005, channel: 7, vector: rot(7, Y) },
        ];
        if change.flip_first {
            atoms[1].vector = scale3(atoms[1].vector, -1.);
        }
        if change.swap_vias {
            atoms[1].row = Some(1);
            atoms[2].row = Some(0);
        }
        if change.remove_root {
            atoms.remove(0);
        }
        let mut opening = blocks::Opening::empty_static();
        if change.pv {
            opening.meta.insert(11001, blocks::RoomInfo {
                slot: 11001, label: "PV#A".into(), dim: "c".into(),
                members: vec!["根".into(), "火".into()],
            });
            let room = static_qk_room("PV#A", &[("根", X), ("火", scale3(X, -1.))]);
            opening.qk_rooms.push((11001, room));
        }
        let (text, reader, cycle, mut graph, qe, mut model, query, rows) =
            static_fixture(lines, "根？", &[], &d, Some(&opening), &atoms, true)?;
        for (slot, v, r) in [(11051, X, 0), (11052, Y, row)] {
            graph.rows[0][0].grounded.push((slot, v));
            graph.rows[r][qe + 1].grounded.push((slot, v));
        }
        for (slot, v, r) in [(11054, X, 0), (11055, Y, row)] {
            if !(change.missing && slot == 11054) {
                graph.rows[r][qe + 1].grounded.push((slot, v));
                graph.rows[2][qe + 1].grounded.push((slot, v));
            }
        }
        if change.feedback {
            model.ports.m1.insert((2, 13), block(rot(1, X), rot(6, X), 25.));
        }
        let before = d.forward_passage(&BASE, &query, &rows).3;
        Ok(Self { text, reader, cycle, graph, opening, model, query, rows, atoms, before })
    }

    fn run(&self, bank: &Bank, real_scores: bool) -> Result<Output> {
        let before = if real_scores { &self.before[..] } else { &BASE };
        explore::run_exploration_with_budget(
            &self.cycle, &self.reader, &self.text, "根？", &self.graph, Some(&self.opening),
            &BASE, &self.query, &self.rows, before, &self.atoms, &[false; 4], &self.model,
            bank, 8, false, &mut reread::Stats::default(),
        )
    }
}

fn two_passages(gain: f64, real_scores: bool) -> Result<Bank> {
    let mut witnesses = Vec::new();
    for (title, lines) in [
        ("篇一", ["甲起。", "丙起。", "合点。", "空句。"]),
        ("篇二", ["风起。", "云起。", "聚点。", "闲句。"]),
    ] {
        let case = Case::new(&lines, gain, control())?;
        let (_, rep, _) = case.run(&Bank::default(), real_scores)?;
        let k = rep.higher_relations.iter().find(|h| h.status == explore::HigherStatus::Verified).unwrap();
        witnesses.push(consolidate::LearningWitness::from_higher_with_workbench(
            title, k, &rep.workbench.nodes,
        ).unwrap());
    }
    let bank = Bank::consolidate(&witnesses);
    assert_eq!(bank.len(), 1);
    Ok(bank)
}

// Observer consumes immutable outputs only. Serialization is a snapshot, not a replay.
fn observe(out: &Output) -> serde_json::Value {
    let (answer, rep, messages) = out;
    json!({
        "answer": answer,
        "before": rep.before,
        "after": rep.after,
        "paths": rep.verified_paths,
        "higher": rep.higher_relations,
        "hits": rep.consolidated_hits,
        "nodes": rep.workbench.nodes,
        "messages": messages,
        "falsified": rep.falsified_edges_count,
        "suspended": rep.suspended_edges_count,
        "checks": rep.total_actual_checks,
        "termination": format!("{:?}", rep.termination),
    })
}


// Ordered structural comparison: reports the first differing recorded stage,
// not a claim of causal identification. Numeric coordinates are intentionally
// excluded because legitimate SO(3) basis changes rotate them.
fn first_divergence(a: &Output, b: &Output) -> Option<&'static str> {
    let identity = |r: &Run| r.verified_paths.iter().map(|p| {
        (p.root_id, p.via_id, p.target_id, p.via.row, p.target.row,
         p.root.channel, p.via.channel, p.target.channel)
    }).collect::<Vec<_>>();
    if identity(&a.1) != identity(&b.1) { return Some("verified_paths"); }
    if a.1.descent_verified_total != b.1.descent_verified_total { return Some("higher_verdict"); }
    if a.2.messages.len() != b.2.messages.len() { return Some("messages"); }
    if a.0 != b.0 { return Some("answer"); }
    None
}


// Test-only export of actual fixture state and real exploration outputs.
// This does not modify the production workbench, and never opens a Reader.
#[test]
fn m4_actual_equations_and_interventions() -> Result<()> {
    let plain = Case::new(&THIRD, 8., control())?;
    let original = plain.run(&Bank::default(), false)?;
    let captured = observe(&original);
    let again = plain.run(&Bank::default(), false)?;
    assert_eq!(captured, observe(&again), "re-running with observer changed output");

    let root = plain.atoms[0];
    let via = plain.atoms[1];
    let target = plain.atoms[3];
    let dual = plain.cycle.dual.as_ref().unwrap();
    let first = dual.interaction(Hop::First, root.input(), via.input());
    let relay = dual.interaction(Hop::Forward, via.input(), target.input());
    let gate = dual.intent(&plain.query);
    let m1 = *dual.m1.get(&(root.channel, via.channel)).unwrap();
    let m2 = *dual.m2.get(&(via.channel, target.channel)).unwrap();
    assert!(first.is_some() && relay.is_some());
    let bilinear_first = dot3(root.vector, mv(m1, via.vector));
    let bilinear_relay = dot3(via.vector, mv(m2, target.vector));
    assert!((bilinear_first - 9.).abs() < 1e-10);
    assert!((bilinear_relay - 8.).abs() < 1e-10);

    let mut reverse = control();
    reverse.flip_first = true;
    let flipped = Case::new(&THIRD, 8., reverse)?;
    let flipped_result = flipped.run(&Bank::default(), false)?;
    let opposite = flipped.cycle.dual.as_ref().unwrap().interaction(
        Hop::First, flipped.atoms[0].input(), flipped.atoms[1].input(),
    );
    assert!(opposite.is_none());
    assert_eq!(flipped_result.1.verified_paths.len(), 1);

    let mut without = control();
    without.remove_root = true;
    let no_root = Case::new(&THIRD, 8., without)?;
    let no_root_result = no_root.run(&Bank::default(), false)?;
    assert!(no_root_result.1.verified_paths.is_empty());

    // A corruption of the actual M2 relation block is not a coordinate-bridge
    // intervention. It is kept separate, to avoid claiming an untested bridge.
    let mut broken = Case::new(&THIRD, 8., control())?;
    let bad = broken.cycle.dual.as_mut().unwrap().m2.get_mut(&(2, 6)).unwrap();
    for row in bad.iter_mut() {
        for value in row.iter_mut() {
            *value = -*value;
        }
    }
    let broken_result = broken.run(&Bank::default(), false)?;
    let broken_relay = broken.cycle.dual.as_ref().unwrap().interaction(
        Hop::Forward, broken.atoms[1].input(), broken.atoms[3].input(),
    );
    assert!(broken_relay.is_none());

    let trace = json!({
        "description": "single-root, two-branch fixture; post-run immutable snapshot",
        "atoms": plain.atoms,
        "root_to_via_m1": m1,
        "via_to_target_m2": m2,
        "raw_bilinear": [bilinear_first, bilinear_relay],
        "interaction_first": first,
        "interaction_relay": relay,
        "intent_gate": gate,
        "baseline": captured,
        "flip_via": observe(&flipped_result),
        "remove_root": observe(&no_root_result),
        "negate_m2_block": observe(&broken_result),
    });
    println!("M4_EQUATION_TRACE={}", serde_json::to_string(&trace)?);
    println!("M4_EQUATION_SUMMARY raw={bilinear_first}/{bilinear_relay} gate={gate:?} paths={}/{}/{}/{} checks={}/{}",
        original.1.verified_paths.len(), flipped_result.1.verified_paths.len(),
        no_root_result.1.verified_paths.len(), broken_result.1.verified_paths.len(),
        original.1.total_actual_checks, again.1.total_actual_checks);
    Ok(())
}

#[test]
fn b51_feedback_equivalence() -> Result<()> {
    let bank = two_passages(0.001, true)?;
    for enabled in [false, true] {
        let mut opts = control();
        opts.feedback = enabled;
        let c = Case::new(&THIRD, 0.001, opts)?;
        let plain = c.run(&Bank::default(), true)?;
        let recalled = c.run(&bank, true)?;
        let before = observe(&plain);
        let other = observe(&recalled);
        assert_eq!(serde_json::to_value(&plain.0)?, before["answer"]);
        assert_eq!(serde_json::to_value(&recalled.0)?, other["answer"]);
        assert_eq!(recalled.1.consolidated_hits.len(), 1);
        assert_eq!(recalled.2.messages.len(), plain.2.messages.len());
        assert_eq!(recalled.0, plain.0, "feedback={enabled}");
        for (a, b) in plain.2.after.iter().zip(&recalled.2.after) {
            assert!((a - b).abs() < 1e-10, "feedback={enabled} plain={a} recalled={b}");
        }
        println!("B51 feedback={enabled} plain={:?} recalled={:?} messages={}/{} before={:?} after={:?}/{:?}",
            plain.0, recalled.0, plain.2.messages.len(), recalled.2.messages.len(),
            c.before, plain.2.after, recalled.2.after);
    }
    // Revocation control: revoking the consolidated node before finalization drops its messages.
    let mut opts = control();
    opts.feedback = true;
    let c = Case::new(&THIRD, 0.001, opts)?;
    let dual = c.cycle.dual.as_ref().unwrap();
    let mut st = explore::start_exploration(dual, &c.graph, &BASE, &c.query, &c.rows, &c.atoms, &bank);
    let cid = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap().id;
    let (_, _, rep_before_rev) = explore::finalize_exploration(
        &st, &c.cycle, &c.reader, &c.text, "根？", &c.graph, &BASE, &c.query, &c.rows,
        &c.before, &c.atoms, &[false; 4], &c.model, false, &mut reread::Stats::default(),
    )?;
    assert_eq!(rep_before_rev.messages.len(), 2);
    st.revoke_consolidated(cid);
    let (_, _, rep_after_rev) = explore::finalize_exploration(
        &st, &c.cycle, &c.reader, &c.text, "根？", &c.graph, &BASE, &c.query, &c.rows,
        &c.before, &c.atoms, &[false; 4], &c.model, false, &mut reread::Stats::default(),
    )?;
    assert_eq!(rep_after_rev.messages.len(), 0);
    Ok(())
}

#[test]
fn b52_condition_checks_enforced() -> Result<()> {
    let bank = two_passages(8., false)?;
    for mode in 0..4 {
        let mut opts = control();
        opts.same_site = mode == 1;
        opts.pv = mode == 2;
        opts.missing = mode == 3;
        let c = Case::new(&THIRD, 8., opts)?;
        let plain = c.run(&Bank::default(), false)?;
        let recalled = c.run(&bank, false)?;
        match mode {
            0 => {
                assert_eq!(plain.1.descent_verified_total, 1);
                assert_eq!(recalled.1.consolidated_hits.len(), 1);
                assert_eq!(recalled.2.messages.len(), plain.2.messages.len());
            }
            1 => {
                assert_eq!(plain.1.descent_verified_total, 0);
                assert!(recalled.1.consolidated_hits.is_empty(), "same-site must not take over");
                assert_eq!(recalled.1.descent_verified_total, 0);
            }
            2 => {
                assert!(plain.1.falsified_edges_count > 0);
                assert!(recalled.1.consolidated_hits.is_empty(), "PV# conflict must not take over");
                assert_eq!(recalled.1.falsified_edges_count, plain.1.falsified_edges_count);
            }
            3 => {
                assert!(plain.1.suspended_edges_count > 0);
                assert!(recalled.1.consolidated_hits.is_empty(), "missing binding must not take over");
                assert_eq!(recalled.1.suspended_edges_count, plain.1.suspended_edges_count);
            }
            _ => unreachable!(),
        }
        assert_eq!(recalled.0, plain.0, "mode={mode}");
        println!("B52 mode={mode} verified={} falsified={}/{} suspended={}/{} hits={}",
            plain.1.descent_verified_total,
            plain.1.falsified_edges_count, recalled.1.falsified_edges_count,
            plain.1.suspended_edges_count, recalled.1.suspended_edges_count,
            recalled.1.consolidated_hits.len());
    }
    Ok(())
}

pub(super) struct Nested<'a> {
    pub text: &'a [String],
    pub reader: &'a Reader,
    pub cycle: &'a Loop,
    pub graph: &'a Graph,
    pub model: &'a Model,
    pub query: &'a ActiveDVec,
    pub rows: &'a [ActiveDVec],
    pub base: &'a [f64; 6],
    pub atoms: &'a [Atom],
    pub bank: &'a Bank,
}

#[test]
fn b53_nested_recall_active_root() -> Result<()> {
    b48_cases(|c| {
        let run = |bank: &Bank| explore::run_exploration_with_budget(
            c.cycle, c.reader, c.text, "根？", c.graph, None, c.base, c.query, c.rows,
            c.base, c.atoms, &[false; 6], c.model, bank, 10, false,
            &mut reread::Stats::default(),
        );
        let (_, plain, _) = run(&Bank::default())?;
        let (_, recalled, _) = run(c.bank)?;
        let roots = |r: &Run| r.verified_paths.iter()
            .filter(|p| p.via.channel == 8 && p.target.channel == 10)
            .map(|p| (p.root_id, p.root.channel)).collect::<Vec<_>>();
        let original = roots(&plain);
        let shortcut = roots(&recalled);
        let dual = c.atoms.len() == 10;
        assert!(!original.is_empty() && !shortcut.is_empty(), "original={original:?} shortcut={shortcut:?}");
        assert_eq!(shortcut, original, "dual={dual} active root must match empty bank");
        if dual {
            assert_eq!(shortcut[0].0, 9);
            let dual_attn = c.cycle.dual.as_ref().unwrap();
            let st = explore::start_exploration(
                dual_attn, c.graph, c.base, c.query, c.rows, c.atoms, c.bank,
            );
            let cons = st.wb.nodes.iter().find(|n| n.source == explore::RelationSource::Consolidated).unwrap();
            let port8 = cons.descent_links.iter().find(|l| l.local_channel == 8).unwrap();
            let tgt10 = c.atoms.iter().position(|a| a.channel == 10).unwrap();
            let excl0 = BTreeSet::from([(0usize, cons.id, Some(port8.child_node_id), tgt10)]);
            let excl9 = BTreeSet::from([(9usize, cons.id, Some(port8.child_node_id), tgt10)]);
            let rp0 = explore::propose_from_workbench(dual_attn, c.query, &st.wb, &excl0);
            let rp9 = explore::propose_from_workbench(dual_attn, c.query, &st.wb, &excl9);
            assert!(rp0.proposals.iter().any(|p| p.via.channel == 8 && p.target.channel == 10));
            assert!(!rp9.proposals.iter().any(|p| p.via.channel == 8 && p.target.channel == 10));
        }
        println!("B53 dual={dual} original={original:?} shortcut={shortcut:?}");
        Ok(())
    })
}

#[test]
fn m4_trace_counterfactual_and_change_of_basis() -> Result<()> {
    let reference = Case::new(&THIRD, 8., control())?.run(&Bank::default(), false)?;
    let snap = observe(&reference);
    assert_eq!(snap, observe(&reference), "observation must not mutate output");
    let mut removed = control();
    removed.remove_root = true;
    let rootless = Case::new(&THIRD, 8., removed)?.run(&Bank::default(), false)?;
    assert!(rootless.1.verified_paths.len() < reference.1.verified_paths.len());
    let mut swapped = control();
    swapped.swap_vias = true;
    let changed = Case::new(&THIRD, 8., swapped)?.run(&Bank::default(), false)?;
    println!("M4 paths baseline={} no_root={} swapped={} baseline_nodes={} swapped_nodes={}",
        reference.1.verified_paths.len(), rootless.1.verified_paths.len(),
        changed.1.verified_paths.len(), reference.1.workbench.nodes.len(), changed.1.workbench.nodes.len());
    assert_ne!(observe(&reference)["paths"], observe(&changed)["paths"]);
    // Distinct SO(3) bases per channel; gates with lexical weights remain fixed.
    let rz: Matrix = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]];
    let ry: Matrix = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]];
    let mut rotated = control();
    rotated.basis[1] = rz;
    rotated.basis[2] = ry;
    rotated.basis[3] = rz;
    rotated.basis[6] = ry;
    let transformed = Case::new(&THIRD, 8., rotated)?.run(&Bank::default(), false)?;
    println!("M4 basis paths={}/{} higher={}/{} answer={:?}/{:?}",
        reference.1.verified_paths.len(), transformed.1.verified_paths.len(),
        reference.1.descent_verified_total, transformed.1.descent_verified_total,
        reference.0, transformed.0);

    assert_eq!(first_divergence(&reference, &rootless), Some("verified_paths"));
    assert_eq!(first_divergence(&reference, &changed), Some("verified_paths"));
    assert_eq!(first_divergence(&reference, &transformed), None);
    for (a, b) in reference.1.before.iter().zip(&transformed.1.before) {
        assert!((a - b).abs() < 1e-10);
    }
    for (a, b) in reference.1.after.iter().zip(&transformed.1.after) {
        assert!((a - b).abs() < 1e-10);
    }
    // A direction is a vector, not a fact: reorientation of just one operand
    // without changing the relation block is an intervention, not a basis change.
    let mut polarity = control();
    polarity.flip_first = true;
    let opposite = Case::new(&THIRD, 8., polarity)?.run(&Bank::default(), false)?;
    println!("M4 polarity paths={} first={:?}", opposite.1.verified_paths.len(),
        first_divergence(&reference, &opposite));
    assert_eq!(first_divergence(&reference, &opposite), Some("verified_paths"));
    Ok(())
}

#[test]
fn b55_b56_b58_static_guards() -> Result<()> {
    // B56: DerivedRelation slot base must be strictly disjoint from A# (`30_000..40_000`).
    assert_ne!(workbench::DERIVED_GROUND_BASE, chunks::ABSTRACT_GROUND_BASE);
    assert!(chunks::is_abstract_slot(chunks::ABSTRACT_GROUND_BASE));
    assert!(!chunks::is_abstract_slot(workbench::DERIVED_GROUND_BASE));
    assert!(!chunks::is_abstract_slot(explore::HIGHER_GROUND_BASE));

    // B58: `A#` (`30_000`) alone must NOT forge shared-room physical evidence (1-hop, 2-hop, or
    // consolidated bound-edge re-verification), whereas a concrete `10_000+` binding does.
    let mut d = empty_dual();
    d.m1.insert((1, 2), [scale3(X, 6.0), [0.; 3], [0.; 3]]);
    d.m2.insert((2, 3), [scale3(X, 6.0), [0.; 3], [0.; 3]]);
    let a_slot = chunks::ABSTRACT_GROUND_BASE + 2;
    let atoms_abs = [
        Atom { row: None, at: 0, slot: 10_801, channel: 1, vector: X },
        Atom { row: Some(0), at: 0, slot: 10_802, channel: 2, vector: X },
        Atom { row: Some(1), at: 0, slot: 10_803, channel: 3, vector: X },
    ];
    let (tx, rd, cy, mut g, qe, mm, qv, sv) =
        static_fixture(&["甲起。", "乙终。"], "根？", &[], &d, None, &atoms_abs, true)?;
    g.rows[0][0].grounded.push((a_slot, X));
    g.rows[0][qe + 1].grounded.push((a_slot, X));
    g.rows[1][qe + 1].grounded.push((a_slot, X));
    let empty_qk = BTreeMap::new();
    let (ok_abs, _) = reread::verify_bound_edge_no_split(
        &g, &empty_qk, 0, a_slot, 0, 0, a_slot, false, 1, 0, a_slot, X, X,
    );
    assert!(!ok_abs, "abstract A# slot alone must not verify a bound edge");
    let mut rs = reread::Stats::default();
    let (_, rep_abs, _) = explore::run_exploration_with_budget(
        &cy, &rd, &tx, "根？", &g, None, &[0.2, 0.2], &qv, &sv, &[0.2, 0.2],
        &atoms_abs, &[false, false], &mm, &Bank::default(), 4, false, &mut rs,
    )?;
    assert!(rep_abs.verified_paths.is_empty(), "A#-only fixture must verify 0 paths: {:?}", rep_abs.verified_paths);

    // Adding concrete shared bindings (not in A#) allows the exact same 2-hop chain to verify.
    g.rows[0][0].grounded.push((10_850, X));
    g.rows[0][qe + 1].grounded.push((10_850, X));
    g.rows[0][qe + 1].grounded.push((10_851, X));
    g.rows[1][qe + 1].grounded.push((10_851, X));
    let (ok_conc, _) = reread::verify_bound_edge_no_split(
        &g, &empty_qk, 0, 10_801, 0, 0, 10_802, false, 1, 0, 10_803, X, X,
    );
    assert!(ok_conc, "concrete shared bindings must verify the bound edge");

    // B55: Stronger 1-hop `first` must NOT preempt a 2-hop proposal with smaller `first*gate*relay`.
    let mut d55 = empty_dual();
    d55.m1.insert((1, 4), [scale3(X, 10.0), [0.; 3], [0.; 3]]); // dead-end strong 1-hop
    d55.m1.insert((1, 2), [scale3(X, 1.0), [0.; 3], [0.; 3]]);  // weaker 2-hop start
    d55.m2.insert((2, 3), [scale3(X, 1.0), [0.; 3], [0.; 3]]);  // 2-hop relay
    let atoms_55 = [
        Atom { row: None, at: 0, slot: 10_801, channel: 1, vector: X },
        Atom { row: Some(0), at: 0, slot: 10_804, channel: 4, vector: X },
        Atom { row: Some(1), at: 0, slot: 10_802, channel: 2, vector: X },
        Atom { row: Some(2), at: 0, slot: 10_803, channel: 3, vector: X },
    ];
    let (tx2, rd2, cy2, mut g2, qe2, mm2, qv2, sv2) =
        static_fixture(&["直。", "中。", "终。"], "根？", &[], &d55, None, &atoms_55, true)?;
    g2.rows[0][0].grounded.extend([(10_860, X), (10_861, X)]);
    g2.rows[0][qe2 + 1].grounded.push((10_860, X));
    g2.rows[1][qe2 + 1].grounded.extend([(10_861, X), (10_862, X)]);
    g2.rows[2][qe2 + 1].grounded.push((10_862, X));
    let (_, rep_55, _) = explore::run_exploration_with_budget(
        &cy2, &rd2, &tx2, "根？", &g2, None, &[0.2, 0.2, 0.2], &qv2, &sv2, &[0.2, 0.2, 0.2],
        &atoms_55, &[false, false, false], &mm2, &Bank::default(), 1, false, &mut rs,
    )?;
    assert_eq!(rep_55.verified_paths.len(), 1);
    assert!(!rep_55.verified_paths[0].is_direct_hop, "round 1 must not be starved by 1-hop hit");
    assert_eq!(rep_55.verified_paths[0].target_id, 3);
    Ok(())
}

#[test]
fn b62_wakeup_and_dedup_guards() -> Result<()> {
    // 1. Workbench unit guard: `DerivedRelation` on `needed_row` / sharing `w_via` must NOT wake
    //    a `Pending` subgoal; only `RereadSplit` on gap/anchor row or `w_via` itself becoming a
    //    verified premise for `w_root` while `!hop1_verified` may wake it.
    let root0 = Atom { row: None, at: 0, slot: 10_900, channel: 1, vector: X };
    let root1 = Atom { row: None, at: 1, slot: 10_901, channel: 2, vector: Y };
    let via = Atom { row: Some(0), at: 0, slot: 10_902, channel: 3, vector: X };
    let tgt = Atom { row: Some(1), at: 0, slot: 10_903, channel: 4, vector: X };
    let other = Atom { row: Some(1), at: 1, slot: 10_904, channel: 5, vector: X };
    let mut wb = explore::RelationWorkbench::from_initial_atoms(&[root0, root1, via, tgt, other]);
    let wait_r0: explore::EdgeKey = (0, 2, None, 3);
    let wait_r1: explore::EdgeKey = (1, 2, None, 3);
    wb.register_subgoal(1, wait_r0, 0, via.slot, 0, None, root0.slot, 0, false);
    wb.register_subgoal(1, wait_r1, 0, via.slot, 0, None, root1.slot, 1, false);
    assert!(wb.woken_subgoal_edges().is_empty(), "Pending subgoals must not be hoisted as woken");

    // Unrelated DerivedRelation touching `via` and landing on row 1 must NOT wake either subgoal.
    let deriv_id = wb.record_verified_derivation(
        1, 0, root0, 2, None, None, via, 4, other, true, X, 1.0, "d".into(),
    );
    assert!(wb.wake_subgoals_on_new_nodes(1, &[deriv_id]).is_empty());

    // Promoting `via` for `root0` returns true once and wakes ONLY `wait_r0` (not `wait_r1`).
    assert!(wb.promote_via_premise(2, 0, root0, 1.0));
    assert!(!wb.promote_via_premise(2, 0, root0, 1.0));
    let woken = wb.wake_subgoals_on_new_nodes(1, &[2]);
    assert_eq!(woken, vec![wait_r0]);
    assert_eq!(wb.woken_subgoal_edges(), BTreeSet::from([wait_r0]));

    // After reverting `wait_r0` to Pending with `hop1_verified = true`, a new DerivedRelation or
    // re-passing `via` must NOT wake it, whereas a `RereadSplit` on row 1 DOES wake it once.
    wb.register_subgoal(2, wait_r0, 1, tgt.slot, 0, Some(0), via.slot, 0, true);
    assert!(wb.woken_subgoal_edges().is_empty());
    assert!(wb.wake_subgoals_on_new_nodes(2, &[2, deriv_id]).is_empty());
    let split_other_row = wb
        .inject_reread_split_atom(2, Some(2), 0, 3, 0, 10_903, 0, 4, X)
        .unwrap();
    assert!(
        wb.wake_subgoals_on_new_nodes(2, &[split_other_row]).is_empty(),
        "RereadSplit on unrelated row sharing only slot must not wake hop2 gap"
    );
    let split_other_token = wb
        .inject_reread_split_atom(2, Some(1), 3, 6, 1, 10_950, 0, 6, X)
        .unwrap();
    assert!(
        wb.wake_subgoals_on_new_nodes(2, &[split_other_token]).is_empty(),
        "RereadSplit on same row at a different token offset must not wake hop2 gap"
    );
    let split_gap_row = wb
        .inject_reread_split_atom(2, Some(1), 0, 3, 0, 10_950, 0, 6, X)
        .unwrap();
    assert_eq!(wb.wake_subgoals_on_new_nodes(2, &[split_gap_row]), vec![wait_r0]);
    assert!(wb.wake_subgoals_on_new_nodes(3, &[split_gap_row]).is_empty());

    // 2. End-to-end static guard: a suspended edge on row 1 stays suspended (0 wakeups, 1 visit)
    //    when a sibling DerivedRelation is verified on the same row and `via`.
    let mut d = empty_dual();
    d.m1.insert((1, 2), [scale3(X, 6.0), [0.; 3], [0.; 3]]);
    d.m2.insert((2, 3), [scale3(X, 5.0), [0.; 3], [0.; 3]]); // succeeds -> DerivedRelation on row 1
    d.m2.insert((2, 4), [scale3(X, 4.0), [0.; 3], [0.; 3]]); // lacks hop2 -> Insufficient
    let atoms = [
        Atom { row: None, at: 0, slot: 10_910, channel: 1, vector: X },    // 根
        Atom { row: Some(0), at: 0, slot: 10_911, channel: 2, vector: X }, // 甲
        Atom { row: Some(1), at: 0, slot: 10_912, channel: 3, vector: X }, // 乙 (linked)
        Atom { row: Some(1), at: 1, slot: 10_913, channel: 4, vector: X }, // 丙 (unlinked)
    ];
    let (tx, rd, cy, mut g, qe, mm, qv, sv) =
        static_fixture(&["甲起。", "乙丙。"], "根？", &[], &d, None, &atoms, true)?;
    g.rows[0][0].grounded.push((10_920, X));
    g.rows[0][qe + 1].grounded.extend([(10_920, X), (10_921, X)]);
    g.rows[1][qe + 1].grounded.push((10_921, X));
    let mut rs = reread::Stats::default();
    let (_, rep, _) = explore::run_exploration_with_budget(
        &cy, &rd, &tx, "根？", &g, None, &[0.2, 0.2], &qv, &sv, &[0.2, 0.2],
        &atoms, &[false, false], &mm, &Bank::default(), 6, false, &mut rs,
    )?;
    assert_eq!(rep.verified_paths.len(), 1);
    assert_eq!(rep.workbench.wakeups_triggered, 0, "sibling DerivedRelation caused false wakeup: {:?}", rep.workbench.subgoals);
    let dead_visits = rep
        .rounds
        .iter()
        .flat_map(|r| &r.visits)
        .filter(|v| v.visited_row == 1 && v.visited_at == 1)
        .count();
    assert_eq!(dead_visits, 1, "unlinked dead edge must not be re-visited across rounds");

    // 3. Cross-round PV# RootTarget guard: conflict on target token's first slot prunes an
    //    alternate slot arriving on the same token (when PV# is grounded on that token) with 0
    //    extra visits while propagating `conflicted_bindings` for the alternate slot too.
    let pv_slot = blocks::FRONTIER_GROUND_BASE + 930;
    let mut opening = blocks::Opening::empty_static();
    let pv_room = static_qk_room("PV#0", &[("根", X), ("甲", X), ("反", scale3(X, -1.0))]);
    opening.qk_rooms.push((pv_slot, pv_room));
    opening.meta.insert(
        pv_slot,
        blocks::RoomInfo {
            slot: pv_slot,
            label: "PV#0".into(),
            dim: "3x6·斥QK".into(),
            members: vec!["根".into(), "甲".into(), "反".into()],
        },
    );
    let mut dp = empty_dual();
    dp.m1.insert((1, 2), [scale3(X, 6.0), [0.; 3], [0.; 3]]);
    dp.m2.insert((2, 3), [scale3(X, 8.0), [0.; 3], [0.; 3]]);
    dp.m2.insert((2, 4), [scale3(X, 7.0), [0.; 3], [0.; 3]]);
    let atoms_pv = [
        Atom { row: None, at: 0, slot: 10_940, channel: 1, vector: X },    // 根
        Atom { row: Some(0), at: 0, slot: 10_941, channel: 2, vector: X }, // 甲
        Atom { row: Some(1), at: 0, slot: 10_942, channel: 3, vector: X }, // 反 (slot A)
    ];
    let (txp, rdp, cyp, mut gp, qep, _mmp, qvp, svp) =
        static_fixture(&["甲起。", "反。"], "根？", &[], &dp, Some(&opening), &atoms_pv, true)?;
    gp.rows[0][0].grounded.push((pv_slot, X));
    gp.rows[0][qep + 1].grounded.push((pv_slot, X));
    gp.rows[1][qep + 1].grounded.push((pv_slot, scale3(X, -1.0)));
    let mut st_pv = explore::start_exploration(
        &dp, &gp, &[0.2, 0.2], &qvp, &svp, &atoms_pv, &Bank::default(),
    );
    explore::resume_exploration(
        &mut st_pv, &cyp, &rdp, &txp, "根？", &gp, Some(&opening), &[0.2, 0.2], 1, &mut rs,
    )?;
    assert_eq!(st_pv.rounds.len(), 1);
    assert_eq!(st_pv.rounds[0].conflicts, 1);
    // Inject alternate slot B (`10_943`, channel 4) on the exact same conflicted token `(1, 0)`.
    let alt_id = st_pv
        .wb
        .inject_reread_split_atom(1, Some(1), 0, 3, 0, 10_943, 0, 4, X)
        .unwrap();
    st_pv.ss_work[1].push(4, X);
    st_pv.reactivate_for_new_evidence();
    let _ = alt_id;
    explore::resume_exploration(
        &mut st_pv, &cyp, &rdp, &txp, "根？", &gp, Some(&opening), &[0.2, 0.2], 1, &mut rs,
    )?;
    let r2_visits: usize = st_pv.rounds.iter().skip(1).map(|r| r.visits.len()).sum();
    assert_eq!(r2_visits, 0, "alternate slot on PV#-conflicted token must be pruned: {:?}", st_pv.rounds);
    assert!(
        st_pv.conflicted_bindings.iter().any(|&(_, _, tr, ta, ts, _, _)| tr == 1 && ta == 0 && ts == 10_943),
        "pruned alternate slot must still populate conflicted_bindings: {:?}",
        st_pv.conflicted_bindings
    );

    // 4. Reverse-edge demotion guard: `B -> A` is deferred behind fresh `A -> C` even when heavier.
    let mut dr = empty_dual();
    dr.m1.insert((1, 2), [scale3(X, 10.0), [0.; 3], [0.; 3]]); // 根 -> 甲(row 0)
    dr.m1.insert((1, 3), [scale3(X, 9.0), [0.; 3], [0.; 3]]);  // 根 -> 乙(row 1)
    dr.m1.insert((1, 4), [scale3(X, 5.0), [0.; 3], [0.; 3]]);  // 根 -> 丙(row 2)
    dr.m2.insert((2, 3), [scale3(X, 10.0), [0.; 3], [0.; 3]]);     // 甲 -> 乙 (heaviest)
    dr.m2_bwd.insert((3, 2), [scale3(X, 9.0), [0.; 3], [0.; 3]]);  // 乙 -> 甲 (reverse, heavier than 丙 -> 丁)
    dr.m2.insert((4, 5), [scale3(X, 5.0), [0.; 3], [0.; 3]]);      // 丙 -> 丁 (fresh)
    let atoms_r = [
        Atom { row: None, at: 0, slot: 10_960, channel: 1, vector: X },    // 根
        Atom { row: Some(0), at: 0, slot: 10_961, channel: 2, vector: X }, // 甲
        Atom { row: Some(1), at: 0, slot: 10_962, channel: 3, vector: X }, // 乙
        Atom { row: Some(2), at: 0, slot: 10_963, channel: 4, vector: X }, // 丙
        Atom { row: Some(3), at: 0, slot: 10_964, channel: 5, vector: X }, // 丁
    ];
    let (txr, rdr, cyr, gr, _qer, mmr, qvr, svr) =
        static_fixture(&["甲。", "乙。", "丙。", "丁。"], "根？", &[], &dr, None, &atoms_r, true)?;
    let (_, rep_r, _) = explore::run_exploration_with_budget(
        &cyr, &rdr, &txr, "根？", &gr, None, &[0.2; 4], &qvr, &svr, &[0.2; 4],
        &atoms_r, &[false; 4], &mmr, &Bank::default(), 1, false, &mut rs,
    )?;
    let order: Vec<(usize, usize)> = rep_r.rounds[0]
        .visits
        .iter()
        .map(|v| (v.via_row, v.visited_row))
        .collect();
    let pos_fwd = order.iter().position(|&p| p == (0, 1)).expect("A->B");
    let pos_fresh = order.iter().position(|&p| p == (2, 3)).expect("C->D");
    let pos_rev = order.iter().position(|&p| p == (1, 0)).expect("B->A");
    assert!(
        pos_fwd < pos_fresh && pos_fresh < pos_rev,
        "reverse B->A must be deferred behind fresh C->D: order={order:?}"
    );
    Ok(())
}

/// B61 ("关系共享，证明独立") regression guard (strictly zero `Book::open`):
/// 1. Identical `Consolidated` descended ports keep all distinct proof nodes active while sharing
///    one `dual.interaction` / `higher_reused` evaluation per `(PortClass, target)`, preserving
///    exact weight/order tie-breaks, exclusion fallback, revocation fallback, and distinct directions.
/// 2. `active_report_paths` emits one `VerifiedPath` for identical sibling edges and drops it only
///    after all sibling `Consolidated` nodes are revoked.
/// 3. `verify_edges_current_evidence` reuses its per-batch cache (0 extra QK reads) while still
///    checking `falsified_edges` before hitting the cache.
#[test]
fn b61_shared_port_class_and_revocation_guard() -> Result<()> {
    let add_mat = |a: Matrix, b: Matrix| -> Matrix {
        std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
    };
    let mut d = empty_dual();
    d.m2.insert((3, 5), add_mat(block(X, X, 5.0), block(Y, X, 2.0)));
    let atoms = [
        Atom { row: None, at: 0, slot: 10_800, channel: 1, vector: X },    // root 0
        Atom { row: None, at: 0, slot: 10_801, channel: 1, vector: X },    // root 1
        Atom { row: None, at: 0, slot: 10_802, channel: 1, vector: X },    // root 2
        Atom { row: None, at: 0, slot: 10_803, channel: 1, vector: X },    // root 3
        Atom { row: Some(0), at: 0, slot: 10_810, channel: 2, vector: X }, // via 4 (covered)
        Atom { row: Some(1), at: 0, slot: 10_811, channel: 3, vector: X }, // child 5 (covered)
        Atom { row: Some(2), at: 0, slot: 10_812, channel: 5, vector: X }, // target 6 (competing)
    ];
    let p_slot = blocks::FRONTIER_GROUND_BASE + 820;
    let mut opening = blocks::Opening::empty_static();
    opening.qk_rooms.push((p_slot, static_qk_room("P#0", &[("根", X), ("甲", X), ("乙", X)])));
    opening.meta.insert(
        p_slot,
        blocks::RoomInfo {
            slot: p_slot,
            label: "P#0".into(),
            dim: "3x6".into(),
            members: vec!["根".into(), "甲".into(), "乙".into()],
        },
    );
    let (_tx, _rd, _cy, mut g, qe, _mm, qv, sv) =
        static_fixture(&["甲。", "乙。", "丙。"], "根？", &[], &d, Some(&opening), &atoms, true)?;
    g.rows[0][0].grounded.push((p_slot, X));
    g.rows[0][qe + 1].grounded.push((p_slot, X));
    g.rows[1][qe + 1].grounded.push((p_slot, X));

    let mut st =
        explore::start_exploration(&d, &g, &[0.2; 3], &qv, &sv, &atoms, &Bank::default());
    let add_cons = |st: &mut explore::ExplorationState, rid: usize, dir: Vector, w: f64| -> usize {
        let proof = explore::ConsolidatedNodeProof {
            root_id_a: rid,
            root_a: atoms[rid],
            root_id_b: rid,
            root_b: atoms[rid],
            bound_roots: vec![(rid, atoms[rid])],
            root_tuple: vec![rid, rid],
            tree: explore::BoundProofNode::Leaf { atom_id: 4, root_id: Some(rid) },
        };
        let link = explore::DescentLink {
            child_node_id: 5,
            local_slot: atoms[5].slot,
            local_channel: 3,
            rotation_to_parent: ID3,
            local_axis: dir,
            branch_root_id: Some(rid),
            branch_root: Some(atoms[rid]),
        };
        st.wb.record_consolidated_hit(0, 2, rid, atoms[rid], 1, 0, dir, w, &[4, 5], vec![link], Some(proof))
    };
    let n1 = add_cons(&mut st, 0, X, 10.0);
    let n2 = add_cons(&mut st, 1, X, 8.0);
    let n3 = add_cons(&mut st, 2, X, 6.0);
    let n4 = add_cons(&mut st, 3, X, 4.0);
    let ny = add_cons(&mut st, 0, Y, 9.0);
    assert_eq!(st.wb.active_premise_ports().len(), 5, "all 5 proof nodes must remain active");

    let empty = BTreeSet::new();
    let rp = explore::propose_from_workbench(&d, &qv, &st.wb, &empty);
    assert_eq!(rp.relay_checks, 2, "4 identical X ports + 1 Y port must share into 2 M2 checks");
    assert_eq!(rp.higher_reused, 2, "higher_reused must count once per shared (PortClass, target)");
    assert_eq!(rp.proposals.len(), 1);
    assert_eq!((rp.proposals[0].via_id, rp.proposals[0].root_id, rp.proposals[0].target_id), (n1, 0, 6));

    // Excluding strongest `n1` falls back to `n2` without extra relay checks.
    let mut excl = BTreeSet::new();
    excl.insert((0, n1, Some(5), 6));
    let rp_ex = explore::propose_from_workbench(&d, &qv, &st.wb, &excl);
    assert_eq!((rp_ex.relay_checks, rp_ex.higher_reused), (2, 2));
    assert_eq!((rp_ex.proposals[0].via_id, rp_ex.proposals[0].root_id), (n2, 1));

    // Revoking `n1` and `n2` falls back to `n3`; exact tie-break preserves smaller `node_id`.
    let n3_tie = add_cons(&mut st, 3, X, 6.0);
    assert!(st.wb.revoke_consolidated_node(n1).is_empty());
    assert!(st.wb.revoke_consolidated_node(n2).is_empty());
    let rp_rev = explore::propose_from_workbench(&d, &qv, &st.wb, &empty);
    assert_eq!((rp_rev.relay_checks, rp_rev.higher_reused), (2, 2));
    assert_eq!(rp_rev.proposals[0].via_id, n3, "tie must pick smaller node_id");
    excl.clear();
    excl.insert((2, n3, Some(5), 6));
    let rp_tie = explore::propose_from_workbench(&d, &qv, &st.wb, &excl);
    assert_eq!(rp_tie.proposals[0].via_id, n3_tie);

    // Boosting M2 along `Y` lets `ny` win, proving distinct descended directions never merge.
    let mut d_y = d.clone();
    d_y.m2.insert((3, 5), add_mat(block(X, X, 5.0), block(Y, X, 8.0)));
    let rp_y = explore::propose_from_workbench(&d_y, &qv, &st.wb, &empty);
    assert_eq!((rp_y.relay_checks, rp_y.higher_reused), (2, 2));
    assert_eq!(rp_y.proposals[0].via_id, ny);

    // 2. `active_report_paths` dedup + sibling-safe revocation.
    let shared_edge = consolidate::BoundDerivedEdge {
        root_id: 2,
        via_id: 4,
        target_id: 5,
        via_channel: 2,
        target_channel: 3,
        via_vec: X,
        direction: X,
        forward: true,
        first: 3.0,
        relay: 2.0,
        via_is_compound: false,
    };
    st.consolidated_node_edges.insert(n3, vec![shared_edge.clone()]);
    st.consolidated_node_edges.insert(n4, vec![shared_edge.clone()]);
    assert_eq!(st.active_report_paths(&[], &d, &qv, &g).len(), 1);
    assert!(st.wb.revoke_consolidated_node(n3).is_empty());
    assert_eq!(st.active_report_paths(&[], &d, &qv, &g).len(), 1, "active sibling must still emit");
    assert!(st.wb.revoke_consolidated_node(n4).is_empty());
    assert_eq!(st.active_report_paths(&[], &d, &qv, &g).len(), 0, "revoking all siblings must drop");

    // 3. `verify_edges_current_evidence` batch cache + falsified-before-cache guard.
    let qk_index: BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)> = opening
        .qk_rooms
        .iter()
        .filter_map(|(s, r)| opening.meta.get(s).map(|m| (*s, (m, r))))
        .collect();
    let mut cache = BTreeMap::new();
    let (ok1, r1) = explore::verify_edges_current_evidence(
        std::slice::from_ref(&shared_edge), &g, &qk_index, &atoms, None, Some(&mut cache),
    );
    let (ok2, r2) = explore::verify_edges_current_evidence(
        std::slice::from_ref(&shared_edge), &g, &qk_index, &atoms, None, Some(&mut cache),
    );
    assert!(ok1 && r1 > 0, "first verification must read QK room: ok={ok1}, reads={r1}");
    assert!(ok2 && r2 == 0, "cached verification must do 0 QK reads: ok={ok2}, reads={r2}");
    let mut falsified = BTreeSet::new();
    falsified.insert((2, 4, None, 5));
    let (ok3, r3) = explore::verify_edges_current_evidence(
        std::slice::from_ref(&shared_edge), &g, &qk_index, &atoms, Some(&falsified), Some(&mut cache),
    );
    assert!(!ok3 && r3 == 0, "falsified_edges must bypass warm cache: ok={ok3}, reads={r3}");
    Ok(())
}

/// Step 3 (spec §0.2, 2026-12-16) policy, salience-gate, and early-stop guard (zero `Book::open`):
/// 1. `VerifiedAnswerReady` fires in `Answer` mode once initially selected rows are verified with
///    zero authoritative conflicts and no new target row is covered — even when an unprobed
///    distractor `Pending` subgoal was just created and a later-round chain remains — and resume
///    is idempotent until `reactivate_for_new_evidence` or `revoke_consolidated` re-arms it.
/// 2. An authoritative `PV#` `RootTarget` conflict on the initially selected row blocks
///    `VerifiedAnswerReady`; `Learning` mode also never stops via `VerifiedAnswerReady`.
/// 3. Depth-aware salience gate drops a sub-threshold (`< 0.01`) Phase-B hop (`LowResidualStopped`)
///    while preserving a multi-hop `60k` chain whose cumulative `weight()` drops below `0.01 * w1`
///    yet whose local single-hop `relay * gate` stays strong, with `2 + 6 == 8` bit-exact resume.
/// 4. `weak_root_unlock` stays intact under `Learning` mode even when the backup root is `< 0.01`
///    of the falsified strong root (because the gate activates only after >= 1 verified/consolidated row).
/// 5. Counterfactual-masking `LowResidualStopped` fires after `min_stale` when `cf_z2` drops below
///    `0.10 * r1_cf_z2` (honestly billing `forward_passage_counted` checks).
#[test]
fn step3_policy_early_stop_and_salience_guard() -> Result<()> {
    let base = [0.2; 4];
    let before = [0.2, 0.9, 0.2, 0.2]; // row 1 initially selected
    let mut d = empty_dual();
    d.m1.insert((1, 2), block(X, X, 8.0)); // root -> 甲(row 0)
    d.m2.insert((2, 4), block(X, X, 8.0)); // 甲 -> 丙(row 1, verified in r1)
    d.m2.insert((2, 5), block(X, X, 8.0)); // 甲 -> 丁(row 2, ungrounded -> Pending subgoal in r1)
    d.m2.insert((4, 6), block(X, X, 8.0)); // 丙 -> 戊(row 3, would fire in r2)
    let atoms = [
        Atom { row: None, at: 0, slot: 10_700, channel: 1, vector: X },    // 0: 根
        Atom { row: Some(0), at: 0, slot: 10_701, channel: 2, vector: X }, // 1: 甲
        Atom { row: Some(1), at: 0, slot: 10_702, channel: 3, vector: X }, // 2: 乙 (covered by cons)
        Atom { row: Some(1), at: 1, slot: 10_703, channel: 4, vector: X }, // 3: 丙 (verifies row 1 in r1)
        Atom { row: Some(2), at: 0, slot: 10_704, channel: 5, vector: X }, // 4: 丁 (ungrounded)
        Atom { row: Some(3), at: 0, slot: 10_705, channel: 6, vector: X }, // 5: 戊 (linked to 丙)
    ];
    let (tx, rd, cy, mut g, qe, _mm, qv, sv) =
        static_fixture(&["甲。", "乙丙。", "丁。", "戊。"], "根？", &[], &d, None, &atoms, true)?;
    g.rows[0][0].grounded.push((10_710, X));
    g.rows[0][qe + 1].grounded.extend([(10_710, X), (10_711, X)]);
    g.rows[1][qe + 2].grounded.extend([(10_711, X), (10_712, X)]);
    g.rows[3][qe + 1].grounded.push((10_712, X));

    let mk_state = |policy: explore::ExplorationPolicy| -> (explore::ExplorationState, usize) {
        let mut st = explore::start_exploration(&d, &g, &base, &qv, &sv, &atoms, &Bank::default());
        let proof = explore::ConsolidatedNodeProof {
            root_id_a: 0, root_a: atoms[0], root_id_b: 0, root_b: atoms[0],
            bound_roots: vec![(0, atoms[0])], root_tuple: vec![0, 0],
            tree: explore::BoundProofNode::Leaf { atom_id: 2, root_id: Some(0) },
        };
        let link = explore::DescentLink {
            child_node_id: 2, local_slot: atoms[2].slot, local_channel: 3,
            rotation_to_parent: ID3, local_axis: X, branch_root_id: Some(0), branch_root: Some(atoms[0]),
        };
        let cid = st.wb.record_consolidated_hit(0, 2, 0, atoms[0], 1, 0, X, 5.0, &[2], vec![link], Some(proof));
        st.configure_policy(policy, &d, &base, &qv, &sv, &before);
        (st, cid)
    };
    let mut rs = reread::Stats::default();

    // 1. Answer mode stops at round 1 (`VerifiedAnswerReady`) even with unprobed subgoal on row 2.
    let (mut st_ans, cid_ans) = mk_state(explore::ExplorationPolicy::answer());
    explore::resume_exploration(&mut st_ans, &cy, &rd, &tx, "根？", &g, None, &base, 4, &mut rs)?;
    assert_eq!(st_ans.termination, explore::TerminationReason::VerifiedAnswerReady);
    assert_eq!(st_ans.completed_rounds, 1, "must stop after round 1 with row 1 already covered");
    assert!(st_ans.wb.has_unprobed_pending_subgoal(), "unprobed distractor subgoal must be present");
    assert!(!st_ans.verified_paths.iter().any(|p| p.target.row == Some(3)));
    // Idempotent resume while early-stopped.
    explore::resume_exploration(&mut st_ans, &cy, &rd, &tx, "根？", &g, None, &base, 4, &mut rs)?;
    assert_eq!((st_ans.completed_rounds, st_ans.termination), (1, explore::TerminationReason::VerifiedAnswerReady));
    // Revoking the sole covering consolidated node re-arms `BudgetReached`.
    let restored = st_ans.revoke_consolidated(cid_ans);
    assert_eq!(restored, vec![2]);
    assert_eq!(st_ans.termination, explore::TerminationReason::BudgetReached);
    // `reactivate_for_new_evidence` also re-arms from `VerifiedAnswerReady`.
    let (mut st_re, _) = mk_state(explore::ExplorationPolicy::answer());
    explore::resume_exploration(&mut st_re, &cy, &rd, &tx, "根？", &g, None, &base, 4, &mut rs)?;
    st_re.reactivate_for_new_evidence();
    assert_eq!(st_re.termination, explore::TerminationReason::BudgetReached);

    // 2a. Learning mode does NOT stop via `VerifiedAnswerReady` and continues to row 3 in round 2.
    let (mut st_lrn, _) = mk_state(explore::ExplorationPolicy::learning());
    explore::resume_exploration(&mut st_lrn, &cy, &rd, &tx, "根？", &g, None, &base, 4, &mut rs)?;
    assert_ne!(st_lrn.termination, explore::TerminationReason::VerifiedAnswerReady);
    assert!(st_lrn.verified_paths.iter().any(|p| p.target.row == Some(3)));

    // 2b. Authoritative PV# RootTarget conflict on row 1 blocks `VerifiedAnswerReady`.
    let (mut st_conf, _) = mk_state(explore::ExplorationPolicy {
        answer_early_stop: true, salience_gate: false, residual_stop_stale_rounds: None,
    });
    st_conf.conflicted_bindings.insert((1, 0, 1, 1, atoms[3].slot, reread::ConflictScope::RootTarget, true));
    explore::resume_exploration(&mut st_conf, &cy, &rd, &tx, "根？", &g, None, &base, 4, &mut rs)?;
    assert_ne!(st_conf.termination, explore::TerminationReason::VerifiedAnswerReady);
    assert!(st_conf.verified_paths.iter().any(|p| p.target.row == Some(3)));

    // 3. Depth-aware salience gate: sub-threshold Phase-B hop triggers `LowResidualStopped`,
    //    whereas a 4-hop chain with tiny cumulative `weight()` (strong local hop) completes cleanly
    //    and matches `2 + 6 == 8` bit-for-bit.
    let mut ds = empty_dual();
    ds.m1.insert((1, 2), block(X, X, 20.0));
    ds.m2.insert((2, 3), block(X, X, 20.0)); // strong hop1 (relay = 0.3*(20.5^2-0.25) = 126)
    ds.m2.insert((3, 4), block(X, X, 0.01)); // tiny Phase-B hop (relay = 0.3*0.0101 << 0.01*126)
    let ats = [
        Atom { row: None, at: 0, slot: 10_720, channel: 1, vector: X },
        Atom { row: Some(0), at: 0, slot: 10_721, channel: 2, vector: X },
        Atom { row: Some(1), at: 0, slot: 10_722, channel: 3, vector: X },
        Atom { row: Some(2), at: 0, slot: 10_723, channel: 4, vector: X },
    ];
    let (txs, rds, cys, mut gs, qes, _mms, qvs, svs) =
        static_fixture(&["甲。", "乙。", "丙。"], "根？", &[], &ds, None, &ats, true)?;
    gs.rows[0][0].grounded.push((10_730, X));
    gs.rows[0][qes + 1].grounded.extend([(10_730, X), (10_731, X)]);
    gs.rows[1][qes + 1].grounded.extend([(10_731, X), (10_732, X)]);
    gs.rows[2][qes + 1].grounded.push((10_732, X));
    let mut st_sal = explore::start_exploration(&ds, &gs, &[0.2; 3], &qvs, &svs, &ats, &Bank::default());
    st_sal.configure_policy(
        explore::ExplorationPolicy { answer_early_stop: false, salience_gate: true, residual_stop_stale_rounds: None },
        &ds, &[0.2; 3], &qvs, &svs, &[0.2; 3],
    );
    explore::resume_exploration(&mut st_sal, &cys, &rds, &txs, "根？", &gs, None, &[0.2; 3], 4, &mut rs)?;
    assert_eq!(st_sal.termination, explore::TerminationReason::LowResidualStopped);
    assert!(!st_sal.verified_paths.iter().any(|p| p.target.row == Some(2)), "sub-threshold hop must be gated");

    // 4-hop weak-product chain (each hop gain 0.1 -> cumulative product << 0.01*w1, local ratio == 1.0).
    let mut dd = empty_dual();
    dd.m1.insert((1, 2), block(X, X, 0.1));
    dd.m2.insert((2, 3), block(X, X, 0.1));
    dd.m2.insert((3, 4), block(X, X, 0.1));
    dd.m2.insert((4, 5), block(X, X, 0.1));
    let atd = [
        Atom { row: None, at: 0, slot: 10_740, channel: 1, vector: X },
        Atom { row: Some(0), at: 0, slot: 10_741, channel: 2, vector: X },
        Atom { row: Some(1), at: 0, slot: 10_742, channel: 3, vector: X },
        Atom { row: Some(2), at: 0, slot: 10_743, channel: 4, vector: X },
        Atom { row: Some(3), at: 0, slot: 10_744, channel: 5, vector: X },
    ];
    let (txd, rdd, cyd, mut gd, qed, _mmd, qvd, svd) =
        static_fixture(&["甲。", "乙。", "丙。", "丁。"], "根？", &[], &dd, None, &atd, true)?;
    gd.rows[0][0].grounded.push((10_750, X));
    for i in 0..4 {
        gd.rows[i][qed + 1].grounded.push((10_750 + i, X));
        if i + 1 < 4 {
            gd.rows[i][qed + 1].grounded.push((10_751 + i, X));
        }
    }
    let mut st_full = explore::start_exploration(&dd, &gd, &[0.2; 4], &qvd, &svd, &atd, &Bank::default());
    st_full.configure_policy(explore::ExplorationPolicy::learning(), &dd, &[0.2; 4], &qvd, &svd, &[0.2; 4]);
    explore::resume_exploration(&mut st_full, &cyd, &rdd, &txd, "根？", &gd, None, &[0.2; 4], 8, &mut rs)?;
    assert!(st_full.verified_paths.iter().any(|p| p.target.row == Some(3)), "deep chain with ratio=1.0 local hop must survive");
    let w1 = st_full.verified_paths.iter().map(|p| p.weight).fold(0.0, f64::max);
    let w3 = st_full.verified_paths.iter().find(|p| p.target.row == Some(3)).unwrap().weight;
    assert!(w3 < 0.01 * w1, "test requires cumulative product {w3} < 0.01 * {w1}");
    let mut st_sp = explore::start_exploration(&dd, &gd, &[0.2; 4], &qvd, &svd, &atd, &Bank::default());
    st_sp.configure_policy(explore::ExplorationPolicy::learning(), &dd, &[0.2; 4], &qvd, &svd, &[0.2; 4]);
    explore::resume_exploration(&mut st_sp, &cyd, &rdd, &txd, "根？", &gd, None, &[0.2; 4], 2, &mut rs)?;
    assert_eq!(st_sp.termination, explore::TerminationReason::BudgetReached);
    explore::resume_exploration(&mut st_sp, &cyd, &rdd, &txd, "根？", &gd, None, &[0.2; 4], 6, &mut rs)?;
    assert!(st_sp.pruning_state_eq(&st_full));
    assert_eq!((st_sp.termination, st_sp.completed_rounds, st_sp.total_verification_checks, st_sp.verified_paths.len()),
        (st_full.termination, st_full.completed_rounds, st_full.total_verification_checks, st_full.verified_paths.len()));

    // 4. `weak_root_unlock` preserved even when backup root is << 0.01 of falsified strong root.
    let pv_slot = 10_760;
    let mut op = blocks::Opening::empty_static();
    op.meta.insert(pv_slot, blocks::RoomInfo {
        slot: pv_slot, label: "PV#0".into(), dim: "c".into(), members: vec!["甲".into(), "乙".into()],
    });
    op.qk_rooms.push((pv_slot, static_qk_room("PV#0", &[("甲", X), ("乙", scale3(X, -1.0))])));
    let mut dw = empty_dual();
    dw.m1.insert((1, 3), block(X, X, 20.0)); // strong 甲 (conflicts in r1)
    dw.m1.insert((2, 3), block(X, X, 0.02)); // tiny backup 乙 (<< 0.01 of strong!)
    dw.m2.insert((3, 4), block(X, X, 4.0));
    let atw = [
        Atom { row: None, at: 0, slot: pv_slot, channel: 1, vector: X },
        Atom { row: None, at: 1, slot: 10_761, channel: 2, vector: X },
        Atom { row: Some(0), at: 0, slot: pv_slot, channel: 3, vector: X },
        Atom { row: Some(1), at: 0, slot: 10_762, channel: 4, vector: X },
    ];
    let (txw, rdw, cyw, mut gw, qew, _mmw, qvw, svw) =
        static_fixture(&["乙起。", "丙终。"], "甲乙？", &[], &dw, Some(&op), &atw, true)?;
    gw.rows[0][qew + 1].grounded.extend([(10_761, X), (10_762, X)]);
    let mut st_w = explore::start_exploration(&dw, &gw, &[0.2; 2], &qvw, &svw, &atw, &Bank::default());
    st_w.configure_policy(explore::ExplorationPolicy::learning(), &dw, &[0.2; 2], &qvw, &svw, &[0.2; 2]);
    explore::resume_exploration(&mut st_w, &cyw, &rdw, &txw, "甲乙？", &gw, Some(&op), &[0.2; 2], 4, &mut rs)?;
    assert!(st_w.verified_paths.iter().any(|p| p.root_id == 1 && p.via_id == 2 && p.target_id == 3),
        "tiny weak root must still unlock when strong root conflicts before any verified path");

    // 5. Counterfactual-masking `LowResidualStopped`: masking verified atoms drops `cf_z2` from
    //    `r1_cf_z2 >> 1e-3` to `0.0` and honestly records the `forward_passage_counted` call
    //    (with 0 actual `gated_cell` evaluations when no competing atom shares a learned block).
    let (mut st_cf, _) = mk_state(explore::ExplorationPolicy {
        answer_early_stop: false, salience_gate: false, residual_stop_stale_rounds: Some(1),
    });
    let checks_before = st_cf.total_verification_checks;
    let upper_before = st_cf.total_verification_forward_checks_upper_bound;
    assert!(checks_before > 0, "configure_policy must bill initial unmasked forward_passage");
    explore::resume_exploration(&mut st_cf, &cy, &rd, &tx, "根？", &g, None, &base, 4, &mut rs)?;
    assert_eq!(st_cf.termination, explore::TerminationReason::LowResidualStopped);
    assert!(st_cf.total_verification_checks >= checks_before);
    assert!(st_cf.total_verification_forward_checks_upper_bound > upper_before,
        "counterfactual forward_passage_counted must be executed and accounted");
    Ok(())
}

/// B61 adversarial verification (strictly zero `Book::open`):
/// 1. Differential oracle comparing `propose_from_workbench` (shared `PortClass`) bit-for-bit
///    against an ungrouped naive Phase-B scan across distinct roots, distinct witnesses
///    (`ancestor_ids` / `constituent_slots` blocking the strongest member), exact weight ties,
///    `ConvergentHigher` vs `Consolidated` tie-breaks, `-0.0/+0.0` vector normalization,
///    `1e308` product overflow fallback, `INFINITY`/`NAN` weights, `excluded_edges`, and revocations.
/// 2. Authoritative `revoke_consolidated` with shared-coverage siblings, downstream derived
///    cascade, distinct `root_id`/`via_id` in `active_report_paths`, and re-arming from
///    `VerifiedAnswerReady` / `LowResidualStopped`.
/// 3. B52 `resume_exploration` opening recheck with `recheck_cache`: identical failing edges share
///    the warm cache (0 extra QK reads) and both revoke, while distinct `root_id` and distinct `via_id`
///    witnesses miss the cache and survive active.
/// 4. `verify_edges_current_evidence` cache key isolation across `via_is_compound` and `direction`,
///    plus confirmation that `falsified_edges` does not poison the cache for subsequent checks.
#[test]
fn b61_adversarial_roots_witnesses_revocation_and_resume() -> Result<()> {
    let add_mat = |a: Matrix, b: Matrix| -> Matrix {
        std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
    };
    let mut d = empty_dual();
    d.m2.insert((3, 5), add_mat(block(X, X, 6.0), block(Y, X, 2.0)));
    d.m2.insert((3, 6), block(X, X, 4.0));
    d.m2_bwd.insert((3, 5), block(X, X, 3.0));
    let atoms = [
        Atom { row: None, at: 0, slot: 10_850, channel: 1, vector: X },    // 0: root A (甲)
        Atom { row: None, at: 1, slot: 10_851, channel: 1, vector: X },    // 1: root B (乙)
        Atom { row: None, at: 2, slot: 10_852, channel: 1, vector: X },    // 2: root C (丙)
        Atom { row: Some(0), at: 0, slot: 10_860, channel: 2, vector: X }, // 3: via 丁 (row 0)
        Atom { row: Some(0), at: 1, slot: 10_861, channel: 2, vector: X }, // 4: via 戊 (row 0, alt witness)
        Atom { row: Some(1), at: 0, slot: 10_862, channel: 3, vector: X }, // 5: child 己 (row 1)
        Atom { row: Some(2), at: 0, slot: 10_863, channel: 5, vector: X }, // 6: target 庚 (row 2)
        Atom { row: Some(3), at: 0, slot: 10_864, channel: 6, vector: X }, // 7: target 辛 (row 3)
        Atom { row: Some(0), at: 2, slot: 10_865, channel: 5, vector: X }, // 8: backward target 壬 (row 0)
    ];
    let (tx, rd, cy, g, _qe, _mm, qv, sv) = static_fixture(
        &["丁戊壬。", "己。", "庚。", "辛。"],
        "甲乙丙？",
        &[],
        &d,
        None,
        &atoms,
        true,
    )?;
    let mut st =
        explore::start_exploration(&d, &g, &[0.2; 4], &qv, &sv, &atoms, &Bank::default());
    let mk_cons = |st: &mut explore::ExplorationState, rid: usize, dir: Vector, w: f64, cov: &[usize]| -> usize {
        let proof = explore::ConsolidatedNodeProof {
            root_id_a: rid, root_a: atoms[rid], root_id_b: rid, root_b: atoms[rid],
            bound_roots: vec![(rid, atoms[rid])], root_tuple: vec![rid, rid],
            tree: explore::BoundProofNode::Leaf { atom_id: cov[0], root_id: Some(rid) },
        };
        let link = explore::DescentLink {
            child_node_id: 5, local_slot: atoms[5].slot, local_channel: 3,
            rotation_to_parent: ID3, local_axis: dir, branch_root_id: Some(rid), branch_root: Some(atoms[rid]),
        };
        st.wb.record_consolidated_hit(0, 2, rid, atoms[rid], 1, 0, dir, w, cov, vec![link], Some(proof))
    };

    // Place a Consolidated node BEFORE a ConvergentHigher node and another AFTER it (same weight/key).
    let neg_zero_x = [1.0, -0.0, 0.0];
    let n_ovf = mk_cons(&mut st, 0, X, 1e308, &[3, 5]);        // overflows `w * gate * relay` -> +inf
    let n_anc = mk_cons(&mut st, 0, X, 50.0, &[3, 5]);         // ancestor blocks target 6, allows 7 & 8
    st.wb.nodes[n_anc].ancestor_ids.insert(6);
    let n_slot = mk_cons(&mut st, 1, neg_zero_x, 40.0, &[4, 5]); // constituent_slot blocks target 7, allows 6 & 8
    st.wb.nodes[n_slot].constituent_slots.insert(atoms[7].slot);
    let n_tie_lo = mk_cons(&mut st, 1, X, 12.0, &[3, 5]);      // lower node_id than ConvergentHigher tie
    // Create a ConvergentHigher with exact same `(slot=HIGHER_GROUND_BASE+0, ch=3, child=5, ord=0, w=12.0)`.
    let n_ch = st.wb.record_convergent_higher(
        1, 0, 2, atoms[2], 2, atoms[2], 5, 5, 1, 0, X, ID3, ID3, X, X, 12.0,
    );
    st.wb.nodes[n_ch].atom.slot = st.wb.nodes[n_tie_lo].atom.slot;
    let n_tie_hi = mk_cons(&mut st, 2, X, 12.0, &[4, 5]);      // higher node_id than ConvergentHigher tie
    let n_mid = mk_cons(&mut st, 0, neg_zero_x, 9.0, &[4, 5]);
    let n_y = mk_cons(&mut st, 2, Y, 30.0, &[3, 5]);           // distinct descended direction
    let n_inf = mk_cons(&mut st, 0, X, f64::INFINITY, &[3, 5]);
    let n_nan = mk_cons(&mut st, 1, X, f64::NAN, &[4, 5]);
    let _ = (n_ovf, n_inf, n_nan, n_y);

    type PropSig = (usize, usize, Option<usize>, Option<usize>, usize, u64, u64, u64, [u64; 3], bool, bool);
    let sig = |p: &explore::IndexedProposal| -> PropSig {
        let nb = |x: f64| if x == 0.0 { 0.0f64.to_bits() } else { x.to_bits() };
        (
            p.root_id, p.via_id, p.via_port_index, p.via_port_child_id, p.target_id,
            nb(p.first), nb(p.relay), nb(p.gate),
            [nb(p.direction[0]), nb(p.direction[1]), nb(p.direction[2])],
            p.uses_higher, p.via_is_verified_premise,
        )
    };
    let naive_phase_b = |wb: &workbench::RelationWorkbench, excl: &BTreeSet<(usize, usize, Option<usize>, usize)>| -> Vec<PropSig> {
        let intent = d.intent(&qv);
        let competing: Vec<&workbench::RelationNode> = wb.nodes.iter().filter(|n| n.can_compete && wb.is_node_currently_active(n.id)).collect();
        let mut best: BTreeMap<(usize, usize, usize, usize, Option<usize>, usize), (f64, PropSig)> = BTreeMap::new();
        for port in wb.active_premise_ports() {
            let pn = &wb.nodes[port.node_id];
            let via_is_higher = matches!(pn.source, workbench::RelationSource::ConvergentHigher | workbench::RelationSource::Consolidated);
            for &tn in &competing {
                let tid = tn.id;
                let t = tn.atom;
                if t.row == port.atom.row || tid == port.node_id { continue; }
                if pn.ancestor_ids.contains(&tid) || tn.ancestor_ids.contains(&port.node_id) || pn.constituent_slots.contains(&t.slot) { continue; }
                if excl.contains(&(port.root_id, port.node_id, port.port_child_id, tid)) { continue; }
                let fwd = port.atom.row < t.row;
                let map = if fwd { &d.m2 } else { &d.m2_bwd };
                if !map.contains_key(&(port.atom.channel, t.channel)) { continue; }
                let gate = intent[usize::from(!fwd)];
                let Some((relay, dir)) = d.interaction(Hop::relay(fwd), port.atom.input(), t.input()) else { continue; };
                let w = port.premise_weight * gate * relay;
                if !w.is_finite() || w <= 0.0 { continue; }
                let key = (port.atom.row.unwrap(), port.atom.slot, port.atom.channel, pn.ordinal, port.port_child_id, tid);
                let udir = unit3(dir);
                let nb = |x: f64| if x == 0.0 { 0.0f64.to_bits() } else { x.to_bits() };
                let ps = (
                    port.root_id, port.node_id, port.port_index, port.port_child_id, tid,
                    nb(port.premise_weight), nb(relay), nb(gate),
                    [nb(udir[0]), nb(udir[1]), nb(udir[2])],
                    via_is_higher, true,
                );
                if best.get(&key).is_none_or(|&(pw, _)| w > pw) {
                    best.insert(key, (w, ps));
                }
            }
        }
        let mut out: Vec<(f64, PropSig)> = best.into_values().collect();
        out.sort_by(|a, b| b.0.total_cmp(&a.0));
        out.into_iter().map(|(_, s)| s).collect()
    };

    let all_edges = [
        (0, n_anc, Some(5), 7),
        (1, n_slot, Some(5), 6),
        (1, n_tie_lo, Some(5), 6),
        (2, n_ch, Some(5), 6),
        (2, n_tie_hi, Some(5), 6),
        (0, n_mid, Some(5), 6),
    ];
    for mask in 0..(1_usize << all_edges.len()) {
        let mut excl = BTreeSet::new();
        for (bit, &ek) in all_edges.iter().enumerate() {
            if (mask >> bit) & 1 == 1 {
                excl.insert(ek);
            }
        }
        let got: Vec<PropSig> = explore::propose_from_workbench(&d, &qv, &st.wb, &excl)
            .proposals
            .iter()
            .map(sig)
            .collect();
        let want = naive_phase_b(&st.wb, &excl);
        assert_eq!(got, want, "B61 differential oracle mismatch at excl mask={mask:#x}");
    }
    // Verify distinct witness fallback specifically: target 6 skips `n_ovf` (overflow) & `n_anc` (ancestor) -> picks `n_slot` (root 1);
    // target 7 skips `n_ovf` -> picks `n_anc` (root 0, not blocked on 7).
    let rp0 = explore::propose_from_workbench(&d, &qv, &st.wb, &BTreeSet::new());
    let p6 = rp0.proposals.iter().find(|p| p.target_id == 6).expect("target 6");
    let p7 = rp0.proposals.iter().find(|p| p.target_id == 7).expect("target 7");
    assert_eq!((p6.via_id, p6.root_id), (n_slot, 1));
    assert_eq!((p7.via_id, p7.root_id), (n_anc, 0));

    // Verify `ConvergentHigher` vs `Consolidated` exact-weight tie-break across revocations.
    let mut st_tie = explore::start_exploration(&d, &g, &[0.2; 4], &qv, &sv, &atoms, &Bank::default());
    let tl = mk_cons(&mut st_tie, 0, X, 12.0, &[3, 5]);
    let ch = st_tie.wb.record_convergent_higher(1, 0, 1, atoms[1], 1, atoms[1], 5, 5, 1, 0, X, ID3, ID3, X, X, 12.0);
    st_tie.wb.nodes[ch].atom.slot = st_tie.wb.nodes[tl].atom.slot;
    let th = mk_cons(&mut st_tie, 2, X, 12.0, &[4, 5]);
    let empty = BTreeSet::new();
    let pick6 = |s: &explore::ExplorationState| {
        explore::propose_from_workbench(&d, &qv, &s.wb, &empty)
            .proposals.into_iter().find(|p| p.target_id == 6).map(|p| (p.via_id, p.root_id))
    };
    assert_eq!(pick6(&st_tie), Some((tl, 0)), "lower node_id Consolidated must beat equal-weight ConvergentHigher");
    let _ = st_tie.revoke_consolidated(tl);
    assert_eq!(pick6(&st_tie), Some((ch, 1)), "lower node_id ConvergentHigher must beat equal-weight higher Consolidated");
    st_tie.wb.nodes[ch].status = workbench::RelationLifecycle::Falsified;
    st_tie.wb.nodes[ch].can_serve_as_premise = false;
    assert_eq!(pick6(&st_tie), Some((th, 2)), "higher node_id Consolidated takes over after ConvergentHigher revoked");

    // 2. Authoritative `revoke_consolidated` + sibling-preserving cascade + `active_report_paths`
    //    (distinct roots & distinct witnesses) + re-arming from `VerifiedAnswerReady` / `LowResidualStopped`.
    let mut st_rev = explore::start_exploration(&d, &g, &[0.2; 4], &qv, &sv, &atoms, &Bank::default());
    let s1 = mk_cons(&mut st_rev, 0, X, 10.0, &[3, 5]);
    let s2 = mk_cons(&mut st_rev, 0, X, 8.0, &[3, 5]); // same covered atoms & root
    let s3 = mk_cons(&mut st_rev, 1, X, 6.0, &[4, 5]); // different root & witness leaf
    let mk_edge = |rid: usize, vid: usize, dir: Vector, comp: bool| consolidate::BoundDerivedEdge {
        root_id: rid, via_id: vid, target_id: 5, via_channel: 2, target_channel: 3,
        via_vec: X, direction: dir, forward: true, first: 3.0, relay: 2.0, via_is_compound: comp,
    };
    st_rev.consolidated_node_edges.insert(s1, vec![mk_edge(0, 3, X, false)]);
    st_rev.consolidated_node_edges.insert(s2, vec![mk_edge(0, 3, X, false)]);
    st_rev.consolidated_node_edges.insert(s3, vec![mk_edge(1, 3, X, false), mk_edge(0, 4, X, false)]);
    let deriv = st_rev.wb.record_verified_derivation(
        1, 0, atoms[0], s1, Some(0), Some(5), st_rev.wb.nodes[s1].atom, 6, atoms[6], true, X, 5.0, "c".into(),
    );
    st_rev.termination = explore::TerminationReason::VerifiedAnswerReady;
    let rp_before: BTreeSet<(usize, usize, usize)> = st_rev.active_report_paths(&[], &d, &qv, &g)
        .into_iter().map(|p| (p.root_id, p.via_id, p.target_id)).collect();
    assert_eq!(rp_before, BTreeSet::from([(0, 3, 5), (1, 3, 5), (0, 4, 5)]));
    // Revoke `s1`: `s2` keeps atoms [3,5] covered, `deriv` cascades (releasing only atom 6),
    // termination re-arms to `BudgetReached`, and `(0, 3, 5)` remains emitted via `s2`.
    let restored1 = st_rev.revoke_consolidated(s1);
    assert_eq!(restored1, vec![6], "only cascaded atom 6 is released; sibling s2 still covers [3, 5]");
    assert!(!st_rev.wb.nodes[3].can_compete && !st_rev.wb.nodes[5].can_compete);
    assert!(!st_rev.wb.is_node_currently_active(deriv), "dependent derivation of s1 must cascade-revoke");
    assert!(st_rev.wb.nodes[6].can_compete, "atom 6 released by cascaded derivation must compete again");
    assert_eq!(st_rev.termination, explore::TerminationReason::BudgetReached, "must re-arm from VerifiedAnswerReady");
    let rp_mid: BTreeSet<(usize, usize, usize)> = st_rev.active_report_paths(&[], &d, &qv, &g)
        .into_iter().map(|p| (p.root_id, p.via_id, p.target_id)).collect();
    assert_eq!(rp_mid, BTreeSet::from([(0, 3, 5), (1, 3, 5), (0, 4, 5)]));
    // Revoke `s2` from `LowResidualStopped`: leaf 3 restored (5 still covered by s3), `(0, 3, 5)` drops,
    // while distinct root `(1, 3, 5)` and distinct witness `(0, 4, 5)` survive.
    st_rev.termination = explore::TerminationReason::LowResidualStopped;
    let restored2 = st_rev.revoke_consolidated(s2);
    assert_eq!(restored2, vec![3]);
    assert!(st_rev.wb.nodes[3].can_compete && !st_rev.wb.nodes[5].can_compete);
    assert_eq!(st_rev.termination, explore::TerminationReason::BudgetReached, "must re-arm from LowResidualStopped");
    let rp_after: BTreeSet<(usize, usize, usize)> = st_rev.active_report_paths(&[], &d, &qv, &g)
        .into_iter().map(|p| (p.root_id, p.via_id, p.target_id)).collect();
    assert_eq!(rp_after, BTreeSet::from([(1, 3, 5), (0, 4, 5)]));

    // 3. B52 `resume_exploration` opening recheck with `recheck_cache` (distinct roots & witnesses).
    let pv_slot = blocks::FRONTIER_GROUND_BASE + 880;
    let p_slot = blocks::FRONTIER_GROUND_BASE + 881;
    let mut op = blocks::Opening::empty_static();
    // PV#0: root A (甲) opposes target 己 (-X), while root B (乙) agrees (+X) with 丁 & 己.
    op.qk_rooms.push((pv_slot, static_qk_room("PV#0", &[("甲", X), ("乙", [-1.0, 0.0, 0.0]), ("丁", [-1.0, 0.0, 0.0]), ("己", [-1.0, 0.0, 0.0])])));
    op.meta.insert(pv_slot, blocks::RoomInfo { slot: pv_slot, label: "PV#0".into(), dim: "3x6".into(), members: vec!["甲".into(), "乙".into(), "丁".into(), "己".into()] });
    // P#0: connects 甲 <-> 戊 <-> 庚 (clean witness for root A on a separate target).
    op.qk_rooms.push((p_slot, static_qk_room("P#0", &[("甲", X), ("戊", X), ("庚", X)])));
    op.meta.insert(p_slot, blocks::RoomInfo { slot: p_slot, label: "P#0".into(), dim: "3x6".into(), members: vec!["甲".into(), "戊".into(), "庚".into()] });
    let d_empty = empty_dual();
    let (tx_b52, rd_b52, cy_b52, mut g_b52, qe, _mm2, qv_b52, sv_b52) = static_fixture(
        &["丁戊壬。", "己。", "庚。", "辛。"],
        "甲乙丙？",
        &[],
        &d_empty,
        Some(&op),
        &atoms,
        true,
    )?;
    for r in &mut g_b52.rows {
        r[0].grounded.extend([(pv_slot, X), (p_slot, X)]);       // 甲
        r[1].grounded.push((pv_slot, [-1.0, 0.0, 0.0]));         // 乙
    }
    g_b52.rows[0][qe + 1].grounded.push((pv_slot, [-1.0, 0.0, 0.0])); // 丁
    g_b52.rows[0][qe + 2].grounded.push((p_slot, X));                 // 戊
    g_b52.rows[1][qe + 1].grounded.push((pv_slot, [-1.0, 0.0, 0.0])); // 己
    g_b52.rows[2][qe + 1].grounded.push((p_slot, X));                 // 庚
    let _ = (tx, rd, cy);
    let mut st_b52 = explore::start_exploration(&d_empty, &g_b52, &[0.2; 4], &qv_b52, &sv_b52, &atoms, &Bank::default());
    let b1 = mk_cons(&mut st_b52, 0, X, 10.0, &[3]);
    let b2 = mk_cons(&mut st_b52, 0, X, 9.0, &[3]);
    let g_root = mk_cons(&mut st_b52, 1, X, 8.0, &[3]);
    let g_via = mk_cons(&mut st_b52, 0, X, 7.0, &[4]);
    let bad_e = mk_edge(0, 3, X, false);       // 甲 -> 丁 -> 己 (PV#0 conflict)
    let ok_root_e = mk_edge(1, 3, X, false);   // 乙 -> 丁 -> 己 (same pole in PV#0, ok)
    let mut ok_via_e = mk_edge(0, 4, X, false);
    ok_via_e.target_id = 6;                    // 甲 -> 戊 -> 庚 (P#0 ok)
    st_b52.consolidated_node_edges.insert(b1, vec![bad_e.clone()]);
    st_b52.consolidated_node_edges.insert(b2, vec![bad_e.clone()]);
    st_b52.consolidated_node_edges.insert(g_root, vec![ok_root_e.clone()]);
    st_b52.consolidated_node_edges.insert(g_via, vec![ok_via_e.clone()]);
    let qk_index: BTreeMap<usize, (&blocks::RoomInfo, &chunks::QkRoom3x6)> = op.qk_rooms.iter()
        .filter_map(|(s, r)| op.meta.get(s).map(|m| (*s, (m, r)))).collect();
    let (_, reads_bad) = explore::verify_edges_current_evidence(std::slice::from_ref(&bad_e), &g_b52, &qk_index, &atoms, None, None);
    let (ok_r, reads_root) = explore::verify_edges_current_evidence(std::slice::from_ref(&ok_root_e), &g_b52, &qk_index, &atoms, None, None);
    let (ok_v, reads_via) = explore::verify_edges_current_evidence(std::slice::from_ref(&ok_via_e), &g_b52, &qk_index, &atoms, None, None);
    assert!(ok_r && ok_v && reads_bad > 0);
    let mut rs = reread::Stats::default();
    explore::resume_exploration(&mut st_b52, &cy_b52, &rd_b52, &tx_b52, "甲乙丙？", &g_b52, Some(&op), &[0.2; 4], 1, &mut rs)?;
    assert!(!st_b52.wb.is_node_currently_active(b1) && !st_b52.wb.is_node_currently_active(b2));
    assert!(st_b52.wb.is_node_currently_active(g_root), "distinct non-conflicting root must survive cached revocation");
    assert!(st_b52.wb.is_node_currently_active(g_via), "distinct non-conflicting witness must survive cached revocation");
    assert_eq!(st_b52.physical_qk_reads_total, reads_bad + reads_root + reads_via, "b2 must hit warm recheck_cache (0 extra reads)");

    // 4. `verify_edges_current_evidence` cache key isolation (`via_is_compound`, `direction`, no falsified poisoning).
    let mut cache = BTreeMap::new();
    let mut fals = BTreeSet::new();
    fals.insert((1, 3, None, 5));
    let (f_ok, f_reads) = explore::verify_edges_current_evidence(std::slice::from_ref(&ok_root_e), &g_b52, &qk_index, &atoms, Some(&fals), Some(&mut cache));
    assert!(!f_ok && f_reads == 0 && cache.is_empty(), "falsified_edges must not poison warm cache");
    let (c_ok1, c_r1) = explore::verify_edges_current_evidence(std::slice::from_ref(&ok_root_e), &g_b52, &qk_index, &atoms, None, Some(&mut cache));
    let mut diff_dir = ok_root_e.clone();
    diff_dir.direction = Y; // orthogonal to target X -> dir_align = 0 < 0.35 -> false
    let (c_dir_ok, _) = explore::verify_edges_current_evidence(std::slice::from_ref(&diff_dir), &g_b52, &qk_index, &atoms, None, Some(&mut cache));
    let mut diff_comp = ok_root_e.clone();
    diff_comp.via_is_compound = true; // distinct cache key -> must re-read QK (not hit false-compound cache)
    let (c_comp_ok, c_comp_r) = explore::verify_edges_current_evidence(std::slice::from_ref(&diff_comp), &g_b52, &qk_index, &atoms, None, Some(&mut cache));
    assert!(c_ok1 && c_r1 > 0 && !c_dir_ok && c_comp_ok && c_comp_r > 0);
    Ok(())
}

/// B63 + zero-progress §0.2 early-stop + B59 conflict-helper regression guard (strictly zero `Book::open`):
/// 1. When all 16 candidates evaluated in round 1 return `insufficient` (`weak_direction_alignment`,
///    so zero unprobed `Pending` subgoals are created), the post-round `peek` MUST still fire on
///    `insufficient > 0` so the 17th weaker valid candidate is NOT dropped behind premature
///    `InsufficientEvidence`.
/// 2. Unshadowing on the same `(via, target)` pair: strong root (`dir = Y`, `insufficient`) is
///    suspended and round 2 verifies the weaker root (`dir = X`).
/// 3. Zero-progress round (`verified_added == 0`) with an unprobed `Pending` distractor subgoal
///    in `answer()` mode falls through to `VerifiedAnswerReady` once `initial_selected_rows` is
///    already supported and unconflicted.
/// 4. `has_authoritative_conflict_on_bits` ignores `RootVia`/`EdgeDirection` and drops revoked
///    `ViaTarget` while flagging active `RootTarget` / verified `ViaTarget`.
#[test]
fn b63_insufficient_peek_and_zero_progress_early_stop() -> Result<()> {
    // 1. 16 strong weak-direction-alignment `insufficient` targets + 1 weaker valid 17th target.
    let mut d = empty_dual();
    d.m1.insert((1, 2), block(X, X, 8.0));
    let mut lines: Vec<String> = vec!["起。".to_string()];
    let mut atoms = vec![
        Atom { row: None, at: 0, slot: 10_900, channel: 1, vector: X },    // 0: 根
        Atom { row: Some(0), at: 0, slot: 10_901, channel: 2, vector: X }, // 1: 起
    ];
    let chars = ["甲","乙","丙","丁","戊","己","庚","辛","壬","癸","子","丑","寅","卯","辰","巳","午"];
    let weak_dir = unit3([0.2, 0.98, 0.0]);
    for (i, ch) in chars.iter().enumerate() {
        lines.push(format!("{ch}。"));
        let chan = 10 + i;
        atoms.push(Atom { row: Some(1 + i), at: 0, slot: 10_910 + i, channel: chan, vector: X });
        if i < 16 {
            // Positive dot with X (`0.2 * w`), yet `dir_align = 0.2 < 0.35` -> `weak_direction_alignment` -> insufficient, NO subgoal.
            d.m2.insert((2, chan), block(X, weak_dir, 20.0 - 0.5 * i as f64));
        } else {
            // 17th target: weaker weight, aligned X -> X, grounded!
            d.m2.insert((2, chan), block(X, X, 1.5));
        }
    }
    let line_refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    let (tx, rd, cy, mut g, qe, _mm, qv, sv) =
        static_fixture(&line_refs, "根？", &[], &d, None, &atoms, true)?;
    g.rows[0][0].grounded.push((10_950, X));
    g.rows[0][qe + 1].grounded.extend([(10_950, X), (10_951, X)]);
    g.rows[17][qe + 1].grounded.push((10_951, X));
    let base = vec![0.2; 18];
    let mut st = explore::start_exploration(&d, &g, &base, &qv, &sv, &atoms, &Bank::default());
    let mut rs = reread::Stats::default();
    explore::resume_exploration(&mut st, &cy, &rd, &tx, "根？", &g, None, &base, 4, &mut rs)?;
    assert!(
        !st.wb.has_unprobed_pending_subgoal(),
        "weak_direction_alignment must not rely on subgoals to continue"
    );
    assert!(
        st.rounds[0].verified_added == 0 && st.rounds[0].insufficient == 16,
        "round 1 must hit 16 insufficient: {:?}",
        (st.rounds[0].verified_added, st.rounds[0].insufficient)
    );
    assert!(
        st.verified_paths.iter().any(|p| p.target_id == 18 && !p.is_direct_hop),
        "B63: 17th valid target must be verified in round 2 instead of stopping at InsufficientEvidence ({:?})",
        st.termination
    );

    // 2. Unshadowing a weaker root on the same `(via, target)` after `insufficient`.
    let mut du = empty_dual();
    du.m1.insert((1, 3), block(X, X, 15.0)); // strong root 0 -> via
    du.m1.insert((2, 3), block(X, X, 2.0));  // weak root 1 -> via
    du.m2.insert((3, 4), block(X, weak_dir, 10.0));
    let atu = [
        Atom { row: None, at: 0, slot: 10_960, channel: 1, vector: X },    // 0: strong root
        Atom { row: None, at: 1, slot: 10_961, channel: 2, vector: X },    // 1: weak root
        Atom { row: Some(0), at: 0, slot: 10_962, channel: 3, vector: X }, // 2: via
        Atom { row: Some(1), at: 0, slot: 10_963, channel: 4, vector: X }, // 3: target (X)
    ];
    // For weak root 1 to give a verified direct hit when root 0's 2-hop is insufficient, add grounding for root 1 -> via.
    let (txu, rdu, cyu, mut gu, qeu, _mmu, qvu, svu) =
        static_fixture(&["起。", "终。"], "甲乙？", &[], &du, None, &atu, true)?;
    gu.rows[0][1].grounded.push((10_965, X));
    gu.rows[0][qeu + 1].grounded.push((10_965, X));
    let mut stu = explore::start_exploration(&du, &gu, &[0.2; 2], &qvu, &svu, &atu, &Bank::default());
    explore::resume_exploration(&mut stu, &cyu, &rdu, &txu, "甲乙？", &gu, None, &[0.2; 2], 4, &mut rs)?;
    assert_eq!(stu.rounds[0].insufficient, 1);
    assert!(
        stu.completed_rounds >= 2,
        "B63: round 1 insufficient with unshadowed weaker root must continue to round 2 ({:?})",
        stu.termination
    );

    // 3. Zero-progress round (`verified_added == 0`) with unprobed `Pending` distractor subgoal
    //    in `answer()` mode still triggers `VerifiedAnswerReady` when initial row 0 is covered.
    let mut dz = empty_dual();
    dz.m1.insert((1, 2), block(X, X, 6.0));
    dz.m2.insert((2, 3), block(X, X, 6.0));
    let atz = [
        Atom { row: None, at: 0, slot: 10_970, channel: 1, vector: X },    // 0: 根
        Atom { row: Some(0), at: 0, slot: 10_971, channel: 2, vector: X }, // 1: 甲 (covered by cons)
        Atom { row: Some(1), at: 0, slot: 10_972, channel: 2, vector: X }, // 2: 乙 (ungrounded via)
        Atom { row: Some(2), at: 0, slot: 10_973, channel: 3, vector: X }, // 3: 丙 (ungrounded target)
    ];
    let (txz, rdz, cyz, gz, _qez, _mmz, qvz, svz) =
        static_fixture(&["甲。", "乙。", "丙。"], "根？", &[], &dz, None, &atz, true)?;
    let mut stz = explore::start_exploration(&dz, &gz, &[0.2; 3], &qvz, &svz, &atz, &Bank::default());
    let proof = explore::ConsolidatedNodeProof {
        root_id_a: 0, root_a: atz[0], root_id_b: 0, root_b: atz[0],
        bound_roots: vec![(0, atz[0])], root_tuple: vec![0, 0],
        tree: explore::BoundProofNode::Leaf { atom_id: 1, root_id: Some(0) },
    };
    let link = explore::DescentLink {
        child_node_id: 1, local_slot: atz[1].slot, local_channel: 2,
        rotation_to_parent: ID3, local_axis: X, branch_root_id: Some(0), branch_root: Some(atz[0]),
    };
    let cid = stz.wb.record_consolidated_hit(0, 2, 0, atz[0], 0, 0, X, 5.0, &[1], vec![link], Some(proof));
    stz.configure_policy(explore::ExplorationPolicy::answer(), &dz, &[0.2; 3], &qvz, &svz, &[0.9, 0.2, 0.2]);
    explore::resume_exploration(&mut stz, &cyz, &rdz, &txz, "根？", &gz, None, &[0.2; 3], 4, &mut rs)?;
    assert_eq!(stz.rounds[0].verified_added, 0);
    assert!(stz.wb.has_unprobed_pending_subgoal(), "distractor subgoal must exist");
    assert_eq!(
        (stz.completed_rounds, stz.termination),
        (1, explore::TerminationReason::VerifiedAnswerReady),
        "zero-progress round with distractor subgoal must fall through to VerifiedAnswerReady"
    );

    // 4. `has_authoritative_conflict_on_bits` (B59 guard): non-authoritative & revoked ignored.
    stz.conflicted_bindings.insert((2, 1, 0, 0, atz[1].slot, reread::ConflictScope::EdgeDirection, true));
    stz.conflicted_bindings.insert((2, 1, 0, 0, atz[1].slot, reread::ConflictScope::RootVia, true));
    assert!(!stz.has_authoritative_conflict_on_bits(&[true, false, false]));
    stz.conflicted_bindings.insert((cid, 0, 1, 0, atz[2].slot, reread::ConflictScope::ViaTarget, true));
    assert!(stz.has_authoritative_conflict_on_bits(&[false, true, false]));
    let _ = stz.revoke_consolidated(cid);
    assert!(!stz.has_authoritative_conflict_on_bits(&[false, true, false]), "revoked via must clear ViaTarget");
    stz.conflicted_bindings.insert((0, 0, 2, 0, atz[3].slot, reread::ConflictScope::RootTarget, true));
    assert!(stz.has_authoritative_conflict_on_bits(&[false, false, true]));
    Ok(())
}

#[test]
fn b67_merge_inherited_preserves_frozen_entries_and_dedups() -> Result<()> {
    let mut base_entry = two_passages(8.0, false)?.entries.pop().unwrap();
    base_entry.id = 7;
    base_entry.independent_passages = vec!["启蒙甲".into()];
    let inherited = Bank {
        entries: vec![base_entry.clone()],
    };

    let mut dup = base_entry.clone();
    dup.id = 0;
    dup.independent_passages = vec!["一年级重复".into()];

    let mut diff_axis = base_entry.clone();
    diff_axis.id = 1;
    diff_axis.common_axis = [
        -base_entry.common_axis[1],
        base_entry.common_axis[0],
        base_entry.common_axis[2],
    ];
    if crate::math3d::dot3(diff_axis.common_axis, base_entry.common_axis) > 0.99 {
        diff_axis.common_axis = [base_entry.common_axis[0], base_entry.common_axis[2], -base_entry.common_axis[1]];
    }
    diff_axis.independent_passages = vec!["一年级不同轴".into()];

    let mut diff_rot = base_entry.clone();
    diff_rot.id = 2;
    let rot_z90 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    diff_rot.branches[0].rotation_to_common =
        crate::math3d::mat3x3_mul_mat3x3(&rot_z90, &diff_rot.branches[0].rotation_to_common);
    diff_rot.independent_passages = vec!["一年级不同旋转".into()];

    let mut diff_sig = base_entry.clone();
    diff_sig.id = 3;
    diff_sig.signature.0 .2 += 1;
    diff_sig.independent_passages = vec!["一年级新签名".into()];

    let mut diff_tree = base_entry.clone();
    diff_tree.id = 4;
    if let Some(tree) = diff_tree.proof_tree.as_mut() {
        tree.children[0].child.forward = tree.children[0].child.forward.map(|f| !f);
    }
    diff_tree.independent_passages = vec!["一年级新证明树".into()];

    let fresh = Bank {
        entries: vec![dup, diff_axis, diff_rot, diff_sig, diff_tree],
    };
    let (merged, inh_n, added) = Bank::merge_inherited(&inherited, &fresh);
    assert_eq!((inh_n, added, merged.len()), (1, 4, 5));
    assert_eq!(inherited.entries[0].id, 7, "frozen prior-stage bank must not be mutated");
    let ids: Vec<usize> = merged.entries.iter().map(|e| e.id).collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 4], "merged IDs must be contiguous");
    let titles: Vec<&str> = merged
        .entries
        .iter()
        .map(|e| e.independent_passages[0].as_str())
        .collect();
    assert_eq!(
        titles,
        vec!["启蒙甲", "一年级不同轴", "一年级不同旋转", "一年级新签名", "一年级新证明树"]
    );

    let (empty_m, e_inh, e_add) = Bank::merge_inherited(&Bank::default(), &fresh);
    assert_eq!((e_inh, e_add, empty_m.len()), (0, 5, 5));
    Ok(())
}

#[test]
fn b68_dynamic_workbench_and_b69_assembly_narrowing_guards() {
    // B68: DynamicWorkbench has zero hardcoded 27-slot cap.
    let n = 64usize;
    let mut wb = crate::real_recursive_flywheel::DynamicWorkbench::new(n);
    assert_eq!((wb.active_slots, wb.weights.len(), wb.weights[0].len()), (n, n * 3, n * 3));
    let mut h = vec![0.0; n * 3];
    h[45 * 3..45 * 3 + 3].copy_from_slice(&X);
    h[62 * 3..62 * 3 + 3].copy_from_slice(&Y);
    let mut attn = vec![0.0; n];
    attn[62] = 1.0;
    for _ in 0..80 {
        wb.train_frame_with_attention(&h, &[45, 62], &attn, 0.1, 0.0005, false);
    }
    let (edges, comps) = wb.excavate_blocks(0.2);
    assert!(edges.iter().any(|&(dst, src, _, _)| dst == 62 && src == 45));
    assert!(comps.iter().any(|c| c == &[45, 62]));
    assert!(wb.block_norm(45, 62) < 1e-12, "frozen slot 45 (attn=0) must stay untouched");
    wb.reset();
    assert_eq!((wb.step, wb.block_norm(62, 45)), (0, 0.0));
    let wb_big = crate::real_recursive_flywheel::DynamicWorkbench::new(128);
    assert_eq!(wb_big.active_slots, 128);

    // B69: Narrow closed assembly only on non-empty strict subset agreeing with `base_chosen`
    // AND still covering every resolved question root (reusing `assembly`'s root invariant).
    let narrow = crate::real_recursive_flywheel::self_explanation::events::grade1_qa::bidirectional::narrow_closed_assembly;
    let asm = || vec![true, false, true, false];
    assert_eq!(narrow(asm(), &[true, false, false, false], &[true, false, false, false], true), vec![true, false, false, false]);
    assert_eq!(narrow(asm(), &[false, false, true, false], &[false, false, true, false], true), vec![false, false, true, false]);
    // Dropping a 2-hop bridging premise that holds the question root (`covers_roots == false`) keeps full branch.
    assert_eq!(narrow(asm(), &[false, false, true, false], &[false, false, true, false], false), vec![true, false, true, false]);
    // Empty `chosen` (unseen `换位` swap) keeps full closed branch.
    assert_eq!(narrow(asm(), &[false; 4], &[false; 4], true), vec![true, false, true, false]);
    // `M1`-only lift without `base_chosen` agreement (B36 Case C) keeps full closed branch.
    assert_eq!(narrow(asm(), &[true, false, false, false], &[false; 4], true), vec![true, false, true, false]);
    // Rival-branch spill keeps full closed branch (never leaks outside structural branch).
    assert_eq!(narrow(asm(), &[true, true, false, false], &[true, true, false, false], true), vec![true, false, true, false]);
    assert_eq!(narrow(asm(), &[false, true, false, false], &[false, true, false, false], true), vec![true, false, true, false]);
    // Mismatched length fails closed to `asm`.
    assert_eq!(narrow(asm(), &[true, false], &[true, false], true), vec![true, false, true, false]);
}
