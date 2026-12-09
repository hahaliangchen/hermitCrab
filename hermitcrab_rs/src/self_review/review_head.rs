//! Shared zero-Softmax local head. Each input slot is an independent 3D key.
use crate::math3d::{dot3, FastRng};

pub(super) type Keys<const S: usize = 4> = [[f64; 3]; S];

#[derive(Clone)]
pub(super) struct LocalHead<const N: usize, const S: usize = 4> {
    query: [Keys<S>; N],
}

impl<const N: usize, const S: usize> LocalHead<N, S> {
    pub fn new(seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        Self {
            query: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| 0.15 * rng.next_normal()))
            }),
        }
    }

    fn pair(q: [f64; 3], k: [f64; 3]) -> f64 {
        let z = dot3(q, k);
        // Two nonnegative ReLU² gates, with a signed residual for the weak-signal regime.
        z + z.max(0.).powi(2) - (-z).max(0.).powi(2)
    }

    pub fn scores(&self, x: &Keys<S>) -> [f64; N] {
        self.query
            .each_ref()
            .map(|qs| qs.iter().zip(x).map(|(&q, &k)| Self::pair(q, k)).sum())
    }

    pub fn predict(&self, x: &Keys<S>) -> usize {
        winner(self.scores(x))
    }

    pub fn gradient(&self, x: &Keys<S>, label: usize) -> (f64, [Keys<S>; N], Keys<S>) {
        let scores = self.scores(x);
        let mut dx = [[0.; 3]; S];
        let mut dq = [[[0.; 3]; S]; N];
        let mut loss = 0.;
        for c in 0..N {
            let sign = if c == label { 1. } else { -1. };
            let margin = sign * scores[c];
            loss += (-margin).max(0.) + (-margin.abs()).exp().ln_1p();
            let ds = -sign / (1. + margin.exp());
            for s in 0..S {
                let dp = ds * (1. + 2. * dot3(self.query[c][s], x[s]).abs());
                for i in 0..3 {
                    dq[c][s][i] = dp * x[s][i];
                    dx[s][i] += dp * self.query[c][s][i];
                }
            }
        }
        (loss, dq, dx)
    }

    pub fn step(&mut self, grad: [Keys<S>; N], rate: f64) {
        for (q, g) in self
            .query
            .iter_mut()
            .flatten()
            .flatten()
            .zip(grad.into_iter().flatten().flatten())
        {
            *q -= rate * g;
        }
    }

    pub fn bits(&self) -> impl Iterator<Item = u64> + '_ {
        self.query.iter().flatten().flatten().map(|p| p.to_bits())
    }

    pub fn gradient_error(&self, x: &Keys<S>, label: usize) -> f64 {
        let (_, dq, dx) = self.gradient(x, label);
        let mut max = 0.0_f64;
        for c in 0..N {
            for s in 0..S {
                for i in 0..3 {
                    let mut plus = self.clone();
                    let mut minus = self.clone();
                    plus.query[c][s][i] += EPS;
                    minus.query[c][s][i] -= EPS;
                    max = max.max(error(
                        dq[c][s][i],
                        plus.gradient(x, label).0,
                        minus.gradient(x, label).0,
                    ));
                }
            }
        }
        for s in 0..S {
            for i in 0..3 {
                let mut plus = *x;
                let mut minus = *x;
                plus[s][i] += EPS;
                minus[s][i] -= EPS;
                max = max.max(error(
                    dx[s][i],
                    self.gradient(&plus, label).0,
                    self.gradient(&minus, label).0,
                ));
            }
        }
        max
    }
}

pub(crate) fn winner<const N: usize>(scores: [f64; N]) -> usize {
    (0..N)
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| b.cmp(&a)))
        .unwrap()
}

pub(super) const EPS: f64 = 1e-6;
pub(super) fn error(analytic: f64, plus: f64, minus: f64) -> f64 {
    let e = (analytic - (plus - minus) / (2. * EPS)).abs();
    if e.is_finite() {
        e
    } else {
        f64::INFINITY
    }
}
