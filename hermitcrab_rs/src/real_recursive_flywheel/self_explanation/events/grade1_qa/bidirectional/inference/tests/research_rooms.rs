//! Synthetic, in-memory experiment; registered only under Rust tests.
//! A bridge here is an explicit score-level intervention, not learned semantic
//! composition or evidence about natural language.
use super::*;

const RATE: f64 = 0.1;
const STEPS: usize = 200;
const BASE: [f64; 3] = [0.5, 0.5, 0.2];

fn fresh() -> DualDynamicAttn {
    let mut m = DualDynamicAttn::new();
    m.m1.clear();
    m.m2.clear();
    m.m2_bwd.clear();
    m.rel_m1 = [[[0.; 3]; 3]; 5];
    m.q_gate_fwd_w = [0.; 3];
    m.q_gate_fwd_bias = 0.;
    m.q_gate_bwd_w = [0.; 3];
    m.q_gate_bwd_bias = 0.;
    m.tau1 = 0.25;
    m
}

// Both operands are rotated together. This is a nearby vector perturbation,
// not an independently sampled dataset or a claim of rotational invariance.
fn rows(angle: f64) -> Vec<ActiveDVec> {
    let v = [angle.cos(), angle.sin(), 0.];
    assert!((crate::math3d::norm3(v) - 1.).abs() < 1e-12);
    (1..=3).map(|ch| {
        let mut row = ActiveDVec::default();
        row.push(ch, v);
        row
    }).collect()
}

fn pair_step(m: &mut DualDynamicAttn, start: usize, target: [bool; 2]) {
    let r = rows(0.);
    let q = ActiveDVec::default();
    let l = m.step_passage(&[0.5, 0.2], &q, &r[start..start + 2], &target, RATE, 0.);
    assert!(l.is_finite());
}

fn eval(m: &DualDynamicAttn, base: &[f64], r: &[ActiveDVec]) -> Vec<f64> {
    let result = m.forward_passage(base, &ActiveDVec::default(), r);
    for part in [&result.0, &result.1, &result.2, &result.3] {
        assert!(part.iter().all(|x| x.is_finite()));
    }
    result.3
}

fn loss(s: &[f64], truth: &[bool]) -> f64 {
    assert_eq!(s.len(), truth.len());
    let l: f64 = s.iter().zip(truth).map(|(x, y)| {
        let d = x - if *y { 1. } else { 0. };
        0.5 * d * d
    }).sum();
    assert!(l.is_finite());
    l
}

// Room A is evaluated on the 3-row passage; only its change at the shared
// row 1 is injected into B's base score. A wrong-port control injects the
// identical change at row 0. This is external routing, not a model merge.
fn bridge(a: &DualDynamicAttn, b: &DualDynamicAttn, r: &[ActiveDVec], port: usize) -> Vec<f64> {
    let a_out = eval(a, &BASE, r);
    let mut routed = BASE;
    routed[port] += a_out[1] - BASE[1];
    eval(b, &routed, r)
}

#[test]
fn synthetic_isolated_rooms_bridge_conflict_holdout_reverse() {
    let initial = fresh();
    let mut a = initial.clone();
    let mut b = initial.clone();
    let mut pooled = initial.clone();
    let mut conflict = initial.clone();
    let positive = [false, true];
    let opposite = [true, false];
    let pair_rows = rows(0.);
    let baseline = eval(&initial, &[0.5, 0.2], &pair_rows[..2]);
    for _ in 0..STEPS {
        pair_step(&mut a, 0, positive);
        pair_step(&mut b, 1, positive);
        pair_step(&mut conflict, 1, opposite);
        // Equal exposure to each task, no isolation; 2*STEPS updates total.
        pair_step(&mut pooled, 0, positive);
        pair_step(&mut pooled, 1, positive);
    }
    let a_pair = eval(&a, &[0.5, 0.2], &pair_rows[..2]);
    let b_pair = eval(&b, &[0.5, 0.2], &pair_rows[1..]);
    let conflict_pair = eval(&conflict, &[0.5, 0.2], &pair_rows[1..]);
    let frozen_a = a_pair.clone();
    let frozen_b = b_pair.clone();
    let direct = eval(&b, &BASE, &pair_rows);
    let bridged = bridge(&a, &b, &pair_rows, 1);
    let wrong_port = bridge(&a, &b, &pair_rows, 0);
    let conflicting_bridge = bridge(&a, &conflict, &pair_rows, 1);
    let pooled_out = eval(&pooled, &BASE, &pair_rows);
    let initial_out = eval(&initial, &BASE, &pair_rows);
    // A proper change of basis transports both operands and every local matrix.
    // Deliberately using rotated inputs with unrotated weights is the negative control.
    let angle: f64 = 0.7;
    let rotation = [
        [angle.cos(), -angle.sin(), 0.],
        [angle.sin(), angle.cos(), 0.],
        [0., 0., 1.],
    ];
    let transpose = [
        [angle.cos(), angle.sin(), 0.],
        [-angle.sin(), angle.cos(), 0.],
        [0., 0., 1.],
    ];
    let mut rotated_b = b.clone();
    for matrix in rotated_b.m1.values_mut()
        .chain(rotated_b.m2.values_mut())
        .chain(rotated_b.m2_bwd.values_mut())
    {
        let left = crate::math3d::mat3x3_mul_mat3x3(&rotation, matrix);
        *matrix = crate::math3d::mat3x3_mul_mat3x3(&left, &transpose);
    }
    let rotated_rows = rows(angle);
    let basis_correct = eval(&rotated_b, &BASE, &rotated_rows);
    let basis_wrong = eval(&b, &BASE, &rotated_rows);
    let basis_gap = basis_correct.iter().zip(&direct)
        .map(|(x, y)| (x - y).abs()).fold(0.0_f64, f64::max);
    assert!(basis_gap < 1e-12);
    println!("BASIS reference={direct:?} correct={basis_correct:?} wrong={basis_wrong:?} max_gap={basis_gap:e}");

    let heldout_rows = rows(0.15); // never used in training
    let heldout = bridge(&a, &b, &heldout_rows, 1);
    let heldout_direct = eval(&b, &BASE, &heldout_rows);

    // Reverse sentence order AND the corresponding base scores; no retraining.
    // Clear only the backward map on a clone to isolate its causal contribution.
    let reversed: Vec<_> = pair_rows.iter().cloned().rev().collect();
    let reverse_base = [BASE[2], BASE[1], BASE[0]];
    let reverse_full = eval(&b, &reverse_base, &reversed);
    let mut no_backward = b.clone();
    no_backward.m2_bwd.clear();
    let reverse_ablated = eval(&no_backward, &reverse_base, &reversed);
    let reverse_delta: Vec<f64> = reverse_full.iter().zip(&reverse_ablated)
        .map(|(full, ablated)| full - ablated).collect();
    assert!(reverse_delta.iter().all(|x| x.is_finite()));
    assert_eq!(frozen_a, eval(&a, &[0.5, 0.2], &pair_rows[..2]));
    assert_eq!(frozen_b, eval(&b, &[0.5, 0.2], &pair_rows[1..]));

    println!("ROOMS deterministic steps={STEPS} lr={RATE} decay=0; score-level bridge");
    println!("PAIR initial={baseline:?} A={a_pair:?} B={b_pair:?} conflict={conflict_pair:?}");
    println!("PAIR loss initial={:.9} A={:.9} B={:.9} conflict_own={:.9} conflict_vs_B={:.9}",
        loss(&baseline, &positive), loss(&a_pair, &positive), loss(&b_pair, &positive),
        loss(&conflict_pair, &opposite), loss(&conflict_pair, &positive));
    println!("BRIDGE initial={initial_out:?} B_direct={direct:?} routed={bridged:?} wrong_port={wrong_port:?} pooled={pooled_out:?} conflict={conflicting_bridge:?}");
    println!("HOLDOUT angle=0.15 direct={heldout_direct:?} routed={heldout:?}");
    println!("REVERSE base={reverse_base:?} full={reverse_full:?} no_backward={reverse_ablated:?} delta={reverse_delta:?}");
}
