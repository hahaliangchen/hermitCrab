//! Isolated research experiment: real local gradient steps on synthetic vectors.
//! No Book, Reader, corpus, shared model, memory or output files are opened.
use super::*;

fn empty_model() -> DualDynamicAttn {
    let mut model = DualDynamicAttn::new();
    model.m1.clear();
    model.m2.clear();
    model.m2_bwd.clear();
    model.rel_m1 = [[[0.; 3]; 3]; 5];
    model.q_gate_fwd_w = [0.; 3];
    model.q_gate_fwd_bias = 0.;
    model.q_gate_bwd_w = [0.; 3];
    model.q_gate_bwd_bias = 0.;
    model.tau1 = 0.25;
    model
}

fn loss(scores: &[f64], truth: [bool; 2]) -> f64 {
    scores.iter().zip(truth).map(|(value, target)| {
        let delta = value - if target { 1. } else { 0. };
        0.5 * delta * delta
    }).sum()
}

#[test]
fn research_local_learning_opposite_conditions() {
    const STEPS: usize = 40;
    const RATE: f64 = 0.1;
    let base = [0.5, 0.2];
    let q = ActiveDVec::default();
    let mut rows = vec![ActiveDVec::default(); 2];
    rows[0].push(1, X);
    rows[1].push(2, X);
    let old = [false, true];
    let opposite = [true, false];
    let initial = empty_model();
    let scores = |m: &DualDynamicAttn| m.forward_passage(&base, &q, &rows).3;

    // Verify real analytical update against independent finite differences.
    let eps = 1e-6;
    let mut plus = initial.clone();
    let mut minus = initial.clone();
    plus.m2.insert((1, 2), [[eps, 0., 0.], [0.; 3], [0.; 3]]);
    minus.m2.insert((1, 2), [[-eps, 0., 0.], [0.; 3], [0.; 3]]);
    let fd = (loss(&scores(&plus), old) - loss(&scores(&minus), old)) / (2. * eps);
    let mut single = initial.clone();
    let before_loss = single.step_passage(&base, &q, &rows, &old, RATE, 0.);
    let learned = single.m2[&(1, 2)][0][0];
    assert!((before_loss - 0.445).abs() < 1e-12);
    assert!((fd + 0.0075).abs() < 1e-7);
    assert!((learned + RATE * fd).abs() < 1e-8);
    assert!(loss(&scores(&single), old) < before_loss);

    // Same identical inputs with opposing targets are deliberately ambiguous:
    // this tests preservation, not natural-language or semantic generalization.
    let mut old_model = initial.clone();
    for _ in 0..STEPS {
        old_model.step_passage(&base, &q, &rows, &old, RATE, 0.);
    }
    let old_after = scores(&old_model);
    let preserved_model = old_model.clone();
    let mut sequential = old_model.clone();
    let mut isolated = initial.clone();
    for _ in 0..STEPS {
        sequential.step_passage(&base, &q, &rows, &opposite, RATE, 0.);
        isolated.step_passage(&base, &q, &rows, &opposite, RATE, 0.);
    }
    let old_preserved = scores(&preserved_model);
    let old_after_new = scores(&sequential);
    let isolated_new = scores(&isolated);
    assert_eq!(old_after, old_preserved);
    assert!(old_after.iter().chain(&old_after_new).chain(&isolated_new).all(|v| v.is_finite()));
    println!("RESEARCH_LOCAL seed=none steps={STEPS}+{STEPS} lr={RATE} decay=0");
    println!("RESEARCH_GRAD initial_loss={before_loss:.9} finite_difference={fd:.9} actual_step={learned:.9}");
    println!("RESEARCH_OLD scores={old_after:?} old_loss={:.9} opposite_loss={:.9}",
        loss(&old_after, old), loss(&old_after, opposite));
    println!("RESEARCH_SEQUENTIAL scores={old_after_new:?} old_loss={:.9} opposite_loss={:.9}",
        loss(&old_after_new, old), loss(&old_after_new, opposite));
    println!("RESEARCH_ISOLATED old_scores={old_preserved:?} new_scores={isolated_new:?} old_loss={:.9} opposite_loss={:.9}",
        loss(&old_preserved, old), loss(&isolated_new, opposite));
}

fn contextual_question(angle: f64, reversed: bool) -> ActiveDVec {
    let mut q = ActiveDVec::default();
    let sign = if reversed { -1. } else { 1. };
    q.push(1, [sign * angle.cos(), sign * angle.sin(), 0.]);
    q
}

fn contextual_metrics(model: &DualDynamicAttn, angle: f64, reversed: bool) -> (Vec<f64>, bool, f64) {
    let base = [0.49, 0.49];
    let question = contextual_question(angle, reversed);
    let mut rows = vec![ActiveDVec::default(); 2];
    rows[0].push(2, X);
    rows[1].push(4, X);
    let target = if reversed { [false, true] } else { [true, false] };
    let scores = model.forward_passage(&base, &question, &rows).3;
    let correct = scores.iter().zip(target).all(|(v, y)| (*v > 0.5) == y);
    let cost = loss(&scores, target);
    (scores, correct, cost)
}

fn contextual_step(model: &mut DualDynamicAttn, angle: f64, reversed: bool) {
    let base = [0.49, 0.49];
    let q = contextual_question(angle, reversed);
    let mut rows = vec![ActiveDVec::default(); 2];
    rows[0].push(2, X);
    rows[1].push(4, X);
    let target = if reversed { [false, true] } else { [true, false] };
    model.step_passage(&base, &q, &rows, &target, 0.1, 0.);
}

#[test]
fn research_context_learning_and_retention() {
    // Deterministic orientations, not random seeds; held-out angle is never trained.
    let orientations: [f64; 3] = [0., 0.6, 1.2];
    const STEPS: usize = 1000;
    for (case, angle) in orientations.into_iter().enumerate() {
        let mut old = empty_model();
        for _ in 0..STEPS {
            contextual_step(&mut old, angle, false);
        }
        let before = contextual_metrics(&old, angle, false);
        let mut sequential = old.clone();
        let mut alternating = old.clone();
        let mut separate = empty_model();
        for step in 0..STEPS {
            contextual_step(&mut sequential, angle, true);
            contextual_step(&mut alternating, angle, step % 2 == 0);
            contextual_step(&mut separate, angle, true);
        }
        let seq_old = contextual_metrics(&sequential, angle, false);
        let seq_new = contextual_metrics(&sequential, angle, true);
        let alt_old = contextual_metrics(&alternating, angle, false);
        let alt_new = contextual_metrics(&alternating, angle, true);
        let separate_old = contextual_metrics(&old, angle, false);
        let separate_new = contextual_metrics(&separate, angle, true);
        let holdout_old = contextual_metrics(&alternating, angle + 0.15, false);
        let holdout_new = contextual_metrics(&alternating, angle + 0.15, true);
        assert_eq!(before, separate_old);
        let all = [&before, &seq_old, &seq_new, &alt_old, &alt_new,
            &separate_new, &holdout_old, &holdout_new];
        assert!(all.iter().all(|m| m.2.is_finite() && m.0.iter().all(|v| v.is_finite())));
        println!("CTX case={case} angle={angle:.2} holdout={:.2} steps=1000+1000 lr=0.1", angle + 0.15);
        println!("CTX old_before={before:?} seq_old={seq_old:?} seq_new={seq_new:?}");
        println!("CTX alternating_old={alt_old:?} alternating_new={alt_new:?}");
        println!("CTX separate_old={separate_old:?} separate_new={separate_new:?}");
        println!("CTX holdout_old={holdout_old:?} holdout_new={holdout_new:?}");
        let orthogonal_old = contextual_metrics(&alternating, angle + std::f64::consts::FRAC_PI_2, false);
        let orthogonal_new = contextual_metrics(&alternating, angle + std::f64::consts::FRAC_PI_2, true);
        println!("CTX orthogonal_old={orthogonal_old:?} orthogonal_new={orthogonal_new:?}");
    }
}
