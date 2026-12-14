//! Test-only counterfactual query-to-relation readout. The trained M1 and
//! the original lexical, order and M2 paths are never changed.
use super::*;
use crate::math3d::norm3;

type Blocks = BTreeMap<(usize, usize), Matrix>;
#[derive(Default, Clone)]
pub(crate) struct Direction(Blocks);

pub(crate) struct View {
    query: ActiveDVec,
    sentences: Vec<ActiveDVec>,
    y1: Vec<f64>,
    tau: f64,
    // Each incoming directed M2 edge before the source's ReLU² activation.
    relay: Vec<Vec<(usize, f64)>>,
}

pub(crate) fn chosen(y: &[f64]) -> Vec<bool> {
    y.iter().map(|&s| s > 0.5).collect()
}
pub(crate) fn loss(y: &[f64], truth: &[bool]) -> f64 {
    y.iter()
        .zip(truth)
        .map(|(&s, &t)| 0.5 * (s - f64::from(t)).powi(2))
        .sum()
}

impl View {
    pub(crate) fn freeze(
        m: &DualDynamicAttn,
        base: &[f64],
        query: ActiveDVec,
        sentences: Vec<ActiveDVec>,
    ) -> Self {
        let (y1, _, _, original) = m.forward_passage(base, &query, &sentences);
        let f = eval_q_gate(m.q_gate_fwd_w, m.q_gate_fwd_bias, &query.lex_seq);
        let b = eval_q_gate(m.q_gate_bwd_w, m.q_gate_bwd_bias, &query.lex_seq);
        let mut relay = vec![vec![]; sentences.len()];
        for (i, src) in sentences.iter().enumerate() {
            for (j, dst) in sentences.iter().enumerate() {
                if i == j {
                    continue;
                }
                let weight = if i < j { f } else { b };
                let v = weight * m.relation_score(Hop::relay(i < j), src, dst);
                if v != 0. {
                    relay[j].push((i, v));
                }
            }
        }
        let view = Self {
            query,
            sentences,
            y1,
            tau: m.tau1,
            relay,
        };
        let replay = view.score(&Direction::default());
        assert!(replay
            .iter()
            .zip(&original)
            .all(|(a, b)| (a - b).abs() < 1e-9));
        assert_eq!(
            chosen(&replay),
            m.predict_passage_folded(base, &view.query, &view.sentences)
        );
        view
    }
    pub(crate) fn score(&self, d: &Direction) -> Vec<f64> {
        let mut y = self.y1.clone();
        for (s, dst) in y.iter_mut().zip(&self.sentences) {
            if !d.0.is_empty() {
                *s += eval_dual_matrix(&d.0, &self.query, dst, DUAL_SCALE_L1, false);
            }
        }
        let alpha: Vec<_> = y.iter().map(|&s| relu2(s - self.tau)).collect();
        for (s, edges) in y.iter_mut().zip(&self.relay) {
            *s += edges.iter().map(|&(i, k)| alpha[i] * k).sum::<f64>();
        }
        y
    }

    pub(crate) fn contrast(&self, pred: &[bool], truth: &[bool], project: bool) -> Contrast {
        // Only stable 3D room channels in the lifted model, never raw W,
        // relay channels or per-passage overflow addresses.
        let grounded = |c: usize| (1..14).contains(&(c / 2));
        let mut atoms: BTreeMap<usize, [Vec<Vector>; 3]> = BTreeMap::new();
        for ((s, &p), &t) in self.sentences.iter().zip(pred).zip(truth) {
            if !p && !t {
                continue;
            }
            let side = if p && t {
                2
            } else if t {
                0
            } else {
                1
            };
            for (&c, vs) in &s.channels {
                if grounded(c) {
                    atoms.entry(c).or_default()[side].extend_from_slice(vs);
                }
            }
        }
        let mut out = Contrast::default();
        for (c, [mut want, mut wrong, mut common]) in atoms {
            let count = cancel(&mut want, &mut wrong, &mut common);
            out.matches += count;
            let basis = if project { span(&common) } else { vec![] };
            for (side, vs) in [want, wrong].iter().enumerate() {
                for &v in vs {
                    let residual = strip(v, &basis);
                    if norm3(residual) < 1e-9 {
                        continue;
                    }
                    out.remaining[side] += 1;
                    // For a question-side u and answer-side v, u v^T is
                    // the steepest increase of their directed bilinear score.
                    for (&r, qs) in &self.query.channels {
                        if !grounded(r) {
                            continue;
                        }
                        for &u in qs {
                            out.parts[side].outer((r, c), u, residual);
                        }
                    }
                }
            }
        }
        out
    }
}

// Match one occurrence at a time; two identical atoms do not collapse to one.
fn cancel(want: &mut Vec<Vector>, wrong: &mut Vec<Vector>, common: &mut Vec<Vector>) -> usize {
    let n = common.len();
    want.retain(|&v| {
        if let Some(i) = wrong.iter().position(|&w| norm3(sub3(v, w)) <= 1e-9) {
            common.push(wrong.remove(i));
            false
        } else {
            true
        }
    });
    common.len() - n
}

fn strip(mut v: Vector, basis: &[Vector]) -> Vector {
    for &e in basis {
        v = sub3(v, scale3(e, dot3(v, e)));
    }
    v
}

fn span(vectors: &[Vector]) -> Vec<Vector> {
    let mut basis = vec![];
    for &v in vectors {
        let rem = strip(v, &basis);
        let norm = norm3(rem);
        if norm > 1e-9 {
            basis.push(scale3(rem, norm.recip()));
        }
        if basis.len() == 3 {
            break;
        }
    }
    basis
}

#[derive(Default)]
pub(crate) struct Contrast {
    parts: [Direction; 2],
    pub matches: usize,
    pub remaining: [usize; 2],
}

impl Contrast {
    pub(crate) fn direction(&self, positive: f64, negative: f64) -> Direction {
        let mut d = Direction::default();
        d.add(&self.parts[0], positive);
        d.add(&self.parts[1], negative);
        d.bound();
        d
    }
}

impl Direction {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
    fn outer(&mut self, key: (usize, usize), u: Vector, v: Vector) {
        let w = self.0.entry(key).or_default();
        for i in 0..3 {
            for j in 0..3 {
                w[i][j] += u[i] * v[j];
            }
        }
    }
    fn add(&mut self, other: &Self, rate: f64) {
        for (&key, v) in &other.0 {
            let w = self.0.entry(key).or_default();
            for i in 0..3 {
                for j in 0..3 {
                    w[i][j] += rate * v[i][j];
                }
            }
        }
    }
    fn bound(&mut self) {
        // Same per-block radius as the native M1. No count-dependent scaling.
        self.0.retain(|_, w| {
            let n = frobenius(w);
            if n > 0.75 {
                for v in w.iter_mut().flatten() {
                    *v *= 0.75 / n;
                }
            }
            n > 1e-12
        });
    }
    pub(crate) fn advance(&self, step: &Self, rate: f64) -> Self {
        let mut next = self.clone();
        next.add(step, rate);
        next.bound();
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multiplicity_and_shared_subspace_are_distinct() {
        let x = [1., 0., 0.];
        let y = [0., 1., 0.];
        let mut a = vec![x, x];
        let mut b = vec![x, y];
        let mut shared = vec![];
        assert_eq!(cancel(&mut a, &mut b, &mut shared), 1);
        assert_eq!((a, b), (vec![x], vec![y]));
        assert_eq!(strip([1., 1., 0.], &span(&shared)), y);
    }
    #[test]
    fn contrast_rotates_readout_toward_the_missing_side() {
        let x = [1., 0., 0.];
        let y = [0., 1., 0.];
        let z = [0., 0., 1.];
        let mut query = ActiveDVec::default();
        query.push(2, x);
        let mut ss = vec![ActiveDVec::default(); 2];
        for s in &mut ss {
            s.push(4, x);
        }
        ss[0].push(4, y);
        ss[1].push(4, z);
        let m = DualDynamicAttn::new().with_relation_ports();
        let view = View::freeze(&m, &[0.505, 0.49], query, ss);
        let d = view.contrast(&[true, false], &[false, true], true);
        let a = view.score(&Direction::default());
        let b = view.score(&d.direction(1., -1.));
        assert_eq!(d.matches, 1);
        assert!(b[0] < a[0] && b[1] > a[1]);
        assert_eq!(chosen(&b), vec![false, true]);
    }
}
