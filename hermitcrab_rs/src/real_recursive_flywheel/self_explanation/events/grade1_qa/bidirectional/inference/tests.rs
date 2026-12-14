use super::*;
use serde_json::json;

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
