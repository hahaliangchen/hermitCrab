//! Negative evidence for already active relation pairs. Only the directed
//! channel pair and its 3x3 bilinear form survive beyond one training item.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Hop {
    First,
    Forward,
    Backward,
}
impl Hop {
    pub(crate) fn relay(forward: bool) -> Self {
        if forward {
            Self::Forward
        } else {
            Self::Backward
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ErrorMemory(BTreeMap<(Hop, usize, usize), Matrix>);

impl ErrorMemory {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
    pub(crate) fn get(&self, h: Hop, r: usize, c: usize) -> Option<&Matrix> {
        self.0.get(&(h, r, c))
    }
    pub(crate) fn record(&mut self, case: &Cause, rate: f64) {
        let w = self.0.entry(case.key).or_insert([[0.; 3]; 3]);
        for (a, &x) in case.u.iter().enumerate() {
            for (b, &y) in case.v.iter().enumerate() {
                w[a][b] += rate * x * y;
            }
        }
    }
}

pub(crate) fn retention(gate: Option<&Matrix>, u: Vector, v: Vector) -> f64 {
    let Some(g) = gate else { return 1. };
    (1. + dot3(u, mat3x3_mul_vec3(g, v)).max(0.)).recip()
}

pub(super) fn gated_cell(
    w: &Matrix,
    keys: &[Vector],
    sources: &[Vector],
    gate: Option<&Matrix>,
) -> f64 {
    if gate.is_none() {
        return cell(w, keys, sources);
    }
    let mut total = 0.;
    for &v in sources {
        let q = mat3x3_mul_vec3(w, v);
        for &u in keys {
            let signal = relu2(OFFSET + dot3(u, q)) - OFFSET * OFFSET;
            total += retention(gate, u, v) * signal;
        }
    }
    total
}

pub(crate) struct Cause {
    pub key: (Hop, usize, usize),
    u: Vector,
    v: Vector,
    pub source: Option<usize>,
    pub contribution: f64,
}
impl Cause {
    pub(crate) fn retained(&self, m: &ErrorMemory) -> f64 {
        let (h, r, c) = self.key;
        retention(m.get(h, r, c), self.u, self.v)
    }
}

// Only stable, aligned pre-reread ground channels have portable meanings.
// W, pure relay signals, transient overflow assignments and fresh atoms
// cannot become the key of a learned inhibition.
fn old_ground(ch: usize) -> bool {
    ch % 2 == 0 && (1..14).contains(&(ch / 2))
}

impl DualDynamicAttn {
    fn map_for(&self, h: Hop) -> &BTreeMap<(usize, usize), Matrix> {
        match h {
            Hop::First => &self.m1,
            Hop::Forward => &self.m2,
            Hop::Backward => &self.m2_bwd,
        }
    }

    pub(super) fn relation_score(&self, h: Hop, src: &ActiveDVec, dst: &ActiveDVec) -> f64 {
        self.relation_score_counted(h, src, dst).0
    }

    pub(super) fn relation_score_counted(
        &self,
        h: Hop,
        src: &ActiveDVec,
        dst: &ActiveDVec,
    ) -> (f64, usize) {
        let first = h == Hop::First;
        evaluate_pairs_counted(
            self.map_for(h),
            src,
            dst,
            if first { DUAL_SCALE_L1 } else { DUAL_SCALE_L2 },
            first,
            (!self.mistakes.is_empty()).then_some((&self.mistakes, h)),
        )
    }

    // Rank local suspects, not labels to invert. The caller replays the
    // full nonlinear path, including relay changes, before accepting any.
    pub(crate) fn suspect(
        &self,
        query: &ActiveDVec,
        ss: &[ActiveDVec],
        alpha: &[f64],
        dest: usize,
        missed: bool,
    ) -> Option<Cause> {
        let mut best: Option<Cause> = None;
        let mut visit = |hop, src: Option<usize>, from: &ActiveDVec, scale: f64| {
            if scale == 0. {
                return;
            }
            for (&r, left) in &from.channels {
                if !old_ground(r) {
                    continue;
                }
                for (&c, right) in &ss[dest].channels {
                    if !old_ground(c) {
                        continue;
                    }
                    let Some(w) = self.map_for(hop).get(&(r, c)) else {
                        continue;
                    };
                    let gate = self.mistakes.get(hop, r, c);
                    for &v in right {
                        let wv = mat3x3_mul_vec3(w, v);
                        for &u in left {
                            let value = scale
                                * retention(gate, u, v)
                                * (relu2(OFFSET + dot3(u, wv)) - OFFSET * OFFSET);
                            if !value.is_finite() || value == 0. || (value < 0.) != missed {
                                continue;
                            }
                            if best
                                .as_ref()
                                .is_none_or(|b| value.abs() > b.contribution.abs())
                            {
                                best = Some(Cause {
                                    key: (hop, r, c),
                                    u,
                                    v,
                                    source: src,
                                    contribution: value,
                                });
                            }
                        }
                    }
                }
            }
        };
        visit(Hop::First, None, query, DUAL_SCALE_L1);
        let f = eval_q_gate(self.q_gate_fwd_w, self.q_gate_fwd_bias, &query.lex_seq);
        let b = eval_q_gate(self.q_gate_bwd_w, self.q_gate_bwd_bias, &query.lex_seq);
        for (i, source) in ss.iter().enumerate() {
            if i == dest || alpha[i] <= 0. {
                continue;
            }
            visit(
                Hop::relay(i < dest),
                Some(i),
                source,
                DUAL_SCALE_L2 * alpha[i] * if i < dest { f } else { b },
            );
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relay_evidence_is_directional_and_folding_keeps_the_same_decision() {
        let mut m = DualDynamicAttn::new().with_relation_ports();
        let q = ActiveDVec::default();
        let x = [1., 0., 0.];
        let mut s = ActiveDVec::default();
        s.push(2, x);
        let ss = [s.clone(), s];
        let base = [1., 0.495];
        let (_, alpha, _, y) = m.forward_passage(&base, &q, &ss);
        assert!(y[1] > 0.5);
        let cause = m.suspect(&q, &ss, &alpha, 1, false).unwrap();
        assert_eq!(cause.key, (Hop::Forward, 2, 2));
        m.mistakes.record(&cause, 1.);
        assert!(m.mistakes.get(Hop::Backward, 2, 2).is_none());
        let next = m.forward_passage(&base, &q, &ss).3;
        assert!(next[1] > base[1] && next[1] < y[1]);
        assert_eq!(next[0], y[0]);
        assert_eq!(m.predict_passage_folded(&base, &q, &ss), vec![true, false]);
    }
}
