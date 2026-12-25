//! Differentiable `8×8` Subspace Projector Logic Room & Zero-Dilution Unit-Sphere Sparse `ReLU²` Polarity Gate.
//!
//! Turns concepts/keywords from vectors into symmetric idempotent `8×8` projection matrices
//! $\Pi_P = I_8 - (I_8 + B_P B_P^T)^{-1}$ forming a differentiable quantum/Boolean subspace lattice:
//! - **1-hop Implication ($P \to Q$)**: $\Pi_Q \Pi_P = \Pi_P$ (exact subspace inclusion).
//! - **Exact $O(1)$ Keyword Self-Negation ($\neg P$)**: $\Pi_{\neg P} = I_8 - \Pi_P$.
//! - **Zero-Shot Contrapositive Identity**: $\|\Pi_Q \Pi_P - \Pi_P\|_F^2 \equiv \|(I-\Pi_P)(I-\Pi_Q) - (I-\Pi_Q)\|_F^2$
//!   holds to machine precision for arbitrary $k$-hop chains with ZERO negation or contrapositive training!
//! - **Un-Diluted Violation / Compatibility Volume**: raw $\|\Pi_Q \Pi_P - \Pi_P\|_F^2$ and $\|\Pi_Q \Pi_P\|_F^2$
//!   (never divided by background dimensions, strictly honoring `AGENTS.md` Rule #1!).
//! - **Pure Matrix-Subtraction Counterexamples**: $\Pi_Q - \Pi_P$ directly isolates orthogonal sub-causes.
//! - **Zero-Dilution Unit-Sphere `SparsePolarityGate`**: bank of unit-norm (`S^{63}`) sparse `ReLU²` detectors
//!   across contextual word states and character-morphology states (false-positive tail `< 1e-4` on unseen neutral words!).
//! - **Unsupervised Concept & Causal Edge Discovery**: zero hardcoded logic/negation words and zero manual concept lists.

use crate::hippocampus_v2::bootstrap_seg::is_boundary_punct;
use crate::hippocampus_v2::function_gate::WordRoleClass;
use crate::hippocampus_v2::HippocampusV2;
use crate::v2::bridge_qk::DecoupledBridgeQK64;
use crate::v2::converter::WholeSentenceConverter;
use crate::v2::math64::{
    checksum_f64_slice, cos64, dot64, mat8_add, mat8_frob2, mat8_identity, mat8_inner, mat8_inv,
    mat8_mul, mat8_mul_bt, mat8_scale, mat8_sub, mat8_sub_identity, mat8_sym, mat8_trace,
    normalize64, smooth_unit64, smooth_unit64_bwd, Mat8, Rng64, Vec64, D, S,
};
use rustc_hash::{FxHashMap, FxHashSet};

// ============================================================================
// 1. Differentiable `8×8` Cayley-Gram Subspace Projector Algebra
// ============================================================================

/// Differentiable Cayley-Gram soft projector:
///   `Π(B) = I_8 - (I_8 + B B^T)^{-1}`, returning `(Π, K)` where `K = (I_8 + B B^T)^{-1}`.
/// Automatically symmetric with all eigenvalues in `[0, 1)`.
pub fn build_projector(b: &Mat8) -> (Mat8, Mat8) {
    let bbt = mat8_mul_bt(b, b);
    let g = mat8_add(&mat8_identity(), &bbt);
    let k = mat8_inv(&g).expect("I + B B^T is strictly SPD and always invertible");
    let pi = mat8_sub(&mat8_identity(), &k);
    (pi, k)
}

/// Exact analytical gradient `∂L/∂B` through `Π(B) = I_8 - (I_8 + B B^T)^{-1}`:
///   `dΠ = K (dB B^T + B dB^T) K  ==>  ∂L/∂B = 2 (K · sym(G_Π) · K) B`.
pub fn projector_bwd(b: &Mat8, k: &Mat8, g_pi: &Mat8) -> Mat8 {
    let gs = mat8_sym(g_pi);
    let mid = mat8_mul(&mat8_mul(k, &gs), k);
    mat8_scale(&mat8_mul(&mid, b), 2.0)
}

/// Exact $O(1)$ keyword-matrix self-negation: `Π_{¬P} = I_8 - Π_P`.
#[inline]
pub fn negate_proj(pi: &Mat8) -> Mat8 {
    mat8_sub(&mat8_identity(), pi)
}

/// Cubic Newton-Schulz projector crystallizer `3 M^2 - 2 M^3` (3 iterations sharpen eigenvalues
/// near `0` or `1` without underflowing valid `0.95` eigenvalues under alternating projection).
pub fn crystallize_proj(m: &Mat8) -> Mat8 {
    let mut x = mat8_sym(m);
    for _ in 0..3 {
        let x2 = mat8_mul(&x, &x);
        let x3 = mat8_mul(&x2, &x);
        x = mat8_sub(&mat8_scale(&x2, 3.0), &mat8_scale(&x3, 2.0));
    }
    mat8_sym(&x)
}

/// Subspace intersection `P ∧ Q` via von Neumann alternating projection on crystallized projectors.
pub fn intersect_proj(p: &Mat8, q: &Mat8) -> Mat8 {
    let pc = crystallize_proj(p);
    let qc = crystallize_proj(q);
    let mut x = mat8_mul(&mat8_mul(&pc, &qc), &pc);
    for _ in 0..12 {
        x = mat8_mul(&mat8_mul(&pc, &mat8_mul(&qc, &x)), &pc);
    }
    mat8_sym(&x)
}

/// Subspace union `P ∨ Q` via exact De Morgan duality `I_8 - ((I_8 - P) ∧ (I_8 - Q))`.
pub fn union_proj(p: &Mat8, q: &Mat8) -> Mat8 {
    negate_proj(&intersect_proj(&negate_proj(p), &negate_proj(q)))
}

/// Un-diluted implication violation volume `||Π_Q Π_P - Π_P||_F^2` (in subspace dimensions).
/// Strictly `~0.0` iff `P ⊆ Q`; `>= 1.0` whenever `P` overflows `Q` by even 1 counterexample dimension!
#[inline]
pub fn implies_violation(p: &Mat8, q: &Mat8) -> f64 {
    let d = mat8_sub(&mat8_mul(q, p), p);
    mat8_frob2(&d)
}

/// Normalized inclusion ratio `1 - ||Π_Q Π_P - Π_P||_F^2 / ||Π_P||_F^2` (for diagnostic readout).
#[inline]
pub fn inclusion_ratio(p: &Mat8, q: &Mat8) -> f64 {
    let denom = mat8_frob2(p).max(1e-12);
    (1.0 - implies_violation(p, q) / denom).clamp(0.0, 1.0)
}

/// Un-diluted compatibility/intersection volume `||Π_Q Π_P||_F^2` (in subspace dimensions).
/// Strictly `~0.0` iff `P ∧ Q = ∅` (logical contradiction); `>= 1.0` when coexistent!
#[inline]
pub fn compatible_volume(p: &Mat8, q: &Mat8) -> f64 {
    mat8_frob2(&mat8_mul(q, p))
}

// ============================================================================
// 2. Independent `8×8` Subspace Logic Room (`0-bit` Freezable)
// ============================================================================

/// An independent `8×8` subspace projector logic room housing a cohesive causal domain
/// (keeps each domain in its own `8×8` space to avoid pigeonhole crowding, `0-bit` freezable).
#[derive(Clone, Debug)]
pub struct ProjectorLogicRoom {
    pub concepts: Vec<String>,
    pub id_map: FxHashMap<String, usize>,
    pub b_mats: Vec<Mat8>,
    pub edges: Vec<(usize, usize)>,
    frozen_ck: Option<u64>,
}

impl ProjectorLogicRoom {
    /// Automatically grow and `0-bit`-freeze an `8×8` logic room strictly from extracted directed
    /// 1-hop implication edges `(cause, effect)`:
    /// - ZERO manual `disjoint_pairs`: automatically repels ONLY concept pairs with no directed path
    ///   in either direction (computed via exact graph transitive closure).
    /// - ZERO negation or contrapositive training examples: contrapositives emerge algebraically!
    pub fn from_extracted_edges(edges: &[(String, String)], seed: u64) -> Self {
        let mut concepts = Vec::new();
        let mut id_map = FxHashMap::default();
        for (a, b) in edges {
            for w in [a, b] {
                if !id_map.contains_key(w) {
                    let id = concepts.len();
                    concepts.push(w.clone());
                    id_map.insert(w.clone(), id);
                }
            }
        }
        let n = concepts.len();
        let mut reach = vec![vec![false; n]; n];
        let mut edge_ids = Vec::with_capacity(edges.len());
        for (a, b) in edges {
            let (ia, ib) = (id_map[a], id_map[b]);
            edge_ids.push((ia, ib));
            reach[ia][ib] = true;
        }
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    if reach[i][k] && reach[k][j] {
                        reach[i][j] = true;
                    }
                }
            }
        }
        let mut auto_disjoint = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if !reach[i][j] && !reach[j][i] {
                    auto_disjoint.push((i, j));
                }
            }
        }
        let refs: Vec<&str> = concepts.iter().map(|s| s.as_str()).collect();
        Self::from_explicit_graph(&refs, &edge_ids, &auto_disjoint, seed, 1_800)
    }

    /// Build, fit, and `0-bit`-freeze a `ProjectorLogicRoom` from an explicit concept & edge graph.
    pub fn from_explicit_graph(
        concept_names: &[&str],
        forward_edges: &[(usize, usize)],
        disjoint_pairs: &[(usize, usize)],
        seed: u64,
        steps: usize,
    ) -> Self {
        let concepts: Vec<String> = concept_names.iter().map(|s| (*s).to_string()).collect();
        let mut id_map = FxHashMap::default();
        for (i, c) in concepts.iter().enumerate() {
            id_map.insert(c.clone(), i);
        }
        let mut rng = Rng64::new(seed);
        let b_mats: Vec<Mat8> = (0..concepts.len()).map(|_| rng.mat8(1.2)).collect();
        let mut room = Self {
            concepts,
            id_map,
            b_mats,
            edges: forward_edges.to_vec(),
            frozen_ck: None,
        };
        if !forward_edges.is_empty() && steps > 0 {
            room.train(forward_edges, disjoint_pairs, steps, 0.24);
        }
        room.freeze();
        room
    }

    pub fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(self.b_mats.len() * S * S);
        for m in &self.b_mats {
            for r in m {
                flat.extend_from_slice(r);
            }
        }
        checksum_f64_slice(&flat)
    }

    pub fn freeze(&mut self) {
        self.frozen_ck = Some(self.checksum());
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen_ck.is_some()
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.frozen_ck == Some(self.checksum())
    }

    pub fn frozen_checksum(&self) -> Option<u64> {
        self.frozen_ck
    }

    /// Check whether two concepts lie in the same undirected connected component of `self.edges`.
    /// Distinguishes genuine same-component logical contradiction (`A ∧ ¬B`) from two orthogonal
    /// independent causal branches housed in the same room (e.g. `火山喷发→…` vs `连日暴雨→山路塌方`).
    pub fn in_same_component(&self, a: &str, b: &str) -> bool {
        let (Some(&ia), Some(&ib)) = (self.id_map.get(a), self.id_map.get(b)) else {
            return false;
        };
        if ia == ib {
            return true;
        }
        let n = self.concepts.len();
        let mut visited = vec![false; n];
        let mut stack = vec![ia];
        visited[ia] = true;
        while let Some(u) = stack.pop() {
            for &(x, y) in &self.edges {
                let next = if x == u {
                    Some(y)
                } else if y == u {
                    Some(x)
                } else {
                    None
                };
                if let Some(v) = next {
                    if v == ib {
                        return true;
                    }
                    if !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
        }
        false
    }

    pub fn from_persisted(
        concepts: Vec<String>,
        b_mats: Vec<Mat8>,
        edges: Vec<(usize, usize)>,
        frozen_ck: Option<u64>,
    ) -> Result<Self, String> {
        if concepts.len() != b_mats.len() {
            return Err("Persisted ProjectorLogicRoom length mismatch".to_string());
        }
        let mut id_map = FxHashMap::default();
        for (i, c) in concepts.iter().enumerate() {
            id_map.insert(c.clone(), i);
        }
        let room = Self {
            concepts,
            id_map,
            b_mats,
            edges,
            frozen_ck,
        };
        if let Some(expected) = frozen_ck {
            let actual = room.checksum();
            if actual != expected {
                return Err(format!(
                    "ProjectorLogicRoom 0-bit checksum mismatch: expected {:#x}, got {:#x}",
                    expected, actual
                ));
            }
        }
        Ok(room)
    }

    pub fn proj(&self, name: &str) -> Option<Mat8> {
        self.id_map.get(name).map(|&id| build_projector(&self.b_mats[id]).0)
    }

    /// Return each concept's spontaneously emerged subspace dimension `tr(Π_i)`.
    pub fn concept_ranks(&self) -> Vec<(String, f64)> {
        self.concepts
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), mat8_trace(&build_projector(&self.b_mats[i]).0)))
            .collect()
    }

    /// Exact loss & analytical gradient over `self.b_mats` (exposed for finite-difference verification!).
    pub fn loss_and_grad(
        &self,
        forward_edges: &[(usize, usize)],
        disjoint_pairs: &[(usize, usize)],
        w_idem: f64,
    ) -> (f64, Vec<Mat8>) {
        let n = self.b_mats.len();
        let mut pis = Vec::with_capacity(n);
        let mut ks = Vec::with_capacity(n);
        for b in &self.b_mats {
            let (pi, k) = build_projector(b);
            pis.push(pi);
            ks.push(k);
        }
        let mut loss = 0.0;
        let mut g_pis = vec![[[0.0; S]; S]; n];

        // 1. Subspace inclusion `Π_q Π_p = Π_p` (forward 1-hop implications ONLY!)
        for &(p, q) in forward_edges {
            let d = mat8_sub(&mat8_mul(&pis[q], &pis[p]), &pis[p]);
            loss += 0.5 * mat8_frob2(&d);
            g_pis[q] = mat8_add(&g_pis[q], &mat8_mul_bt(&d, &pis[p]));
            g_pis[p] = mat8_add(&g_pis[p], &mat8_mul(&mat8_sub_identity(&pis[q]), &d));
        }

        // 2. Projector idempotency `Π^2 = Π` + soft rank bounds `1.0 <= tr(Π) <= 6.5`
        for i in 0..n {
            let e = mat8_sub(&mat8_mul(&pis[i], &pis[i]), &pis[i]);
            loss += 0.5 * w_idem * mat8_frob2(&e);
            let gi = mat8_scale(
                &mat8_sub(&mat8_add(&mat8_mul(&pis[i], &e), &mat8_mul(&e, &pis[i])), &e),
                w_idem,
            );
            g_pis[i] = mat8_add(&g_pis[i], &gi);

            let tr = mat8_trace(&pis[i]);
            if tr < 1.0 {
                let gap = 1.0 - tr;
                loss += gap * gap;
                for d in 0..S {
                    g_pis[i][d][d] += -2.0 * gap;
                }
            } else if tr > 6.5 {
                let gap = tr - 6.5;
                loss += gap * gap;
                for d in 0..S {
                    g_pis[i][d][d] += 2.0 * gap;
                }
            }
        }

        // 3. Unrelated-branch orthogonality repulsion `ReLU(<Π_a, Π_b>)^2`
        for &(a, b) in disjoint_pairs {
            let ov = mat8_inner(&pis[a], &pis[b]);
            if ov > 0.0 {
                loss += 0.5 * 0.85 * ov * ov;
                let coeff = 0.85 * ov;
                g_pis[a] = mat8_add(&g_pis[a], &mat8_scale(&pis[b], coeff));
                g_pis[b] = mat8_add(&g_pis[b], &mat8_scale(&pis[a], coeff));
            }
        }

        let mut g_bs = Vec::with_capacity(n);
        for i in 0..n {
            g_bs.push(projector_bwd(&self.b_mats[i], &ks[i], &g_pis[i]));
        }
        (loss, g_bs)
    }

    fn train(
        &mut self,
        forward_edges: &[(usize, usize)],
        disjoint_pairs: &[(usize, usize)],
        steps: usize,
        lr0: f64,
    ) {
        assert!(
            self.frozen_ck.is_none(),
            "Refusing to modify a 0-bit frozen ProjectorLogicRoom!"
        );
        let n = self.b_mats.len();
        for st in 0..steps {
            let progress = (st as f64) / (steps as f64);
            let w_idem = 0.08 + 0.65 * progress;
            let lr = lr0 * (1.0 - 0.5 * progress);
            let (_, g_bs) = self.loss_and_grad(forward_edges, disjoint_pairs, w_idem);
            for i in 0..n {
                for r in 0..S {
                    for c in 0..S {
                        self.b_mats[i][r][c] -= lr * g_bs[i][r][c].clamp(-3.0, 3.0);
                    }
                }
            }
        }
    }

    /// Evaluate implication `(p_pos ? Π_p : I-Π_p) => (q_pos ? Π_q : I-Π_q)` returning un-diluted violation volume.
    pub fn query_implies_volume(&self, p: &str, p_pos: bool, q: &str, q_pos: bool) -> Option<f64> {
        let pp = self.proj(p)?;
        let pq = self.proj(q)?;
        let a = if p_pos { pp } else { negate_proj(&pp) };
        let b = if q_pos { pq } else { negate_proj(&pq) };
        Some(implies_violation(&a, &b))
    }

    /// Evaluate compatibility `(p_pos ? Π_p : I-Π_p) ∧ (q_pos ? Π_q : I-Π_q)` returning un-diluted intersection volume.
    pub fn query_compatible_volume(&self, p: &str, p_pos: bool, q: &str, q_pos: bool) -> Option<f64> {
        let pp = self.proj(p)?;
        let pq = self.proj(q)?;
        let a = if p_pos { pp } else { negate_proj(&pp) };
        let b = if q_pos { pq } else { negate_proj(&pq) };
        Some(compatible_volume(&a, &b))
    }

    /// Pure matrix subtraction `Π_q - Π_p`: automatically finds orthogonal counterexample causes
    /// that live inside `Q` while disjoint from `P`.
    pub fn find_counterexamples(&self, q_name: &str, p_name: &str) -> Vec<(String, f64)> {
        let (Some(pq), Some(pp)) = (self.proj(q_name), self.proj(p_name)) else {
            return Vec::new();
        };
        let res = mat8_sub(&pq, &pp);
        let mut hits: Vec<(String, f64)> = Vec::new();
        for cand in &self.concepts {
            if cand == q_name || cand == p_name {
                continue;
            }
            let pc = self.proj(cand).unwrap();
            let in_res = mat8_inner(&res, &pc) / mat8_frob2(&pc).max(1e-12);
            let ov_p = compatible_volume(&pc, &pp);
            if in_res > 0.80 && ov_p < 0.08 {
                hits.push((cand.clone(), in_res));
            }
        }
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        hits
    }

    /// Locate all discovered room concepts appearing in a raw natural-language clause (longest non-overlapping).
    pub fn find_concepts_in_text(&self, raw_clause: &str) -> Vec<(usize, String)> {
        let mut cands: Vec<(usize, usize, String)> = Vec::new();
        for c in &self.concepts {
            if let Some(pos) = raw_clause.find(c.as_str()) {
                cands.push((pos, c.len(), c.clone()));
            }
        }
        cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut kept: Vec<(usize, usize, String)> = Vec::new();
        for (pos, len, name) in cands {
            let end = pos + len;
            let overlaps = kept.iter().any(|&(p, l, _)| pos < p + l && p < end);
            if !overlaps {
                kept.push((pos, len, name));
            }
        }
        kept.sort_by_key(|x| x.0);
        kept.into_iter().map(|(p, _, n)| (p, n)).collect()
    }

    /// Locate the primary discovered room concept mentioned in a raw QA premise or query clause.
    pub fn match_concept_in_text(&self, raw_clause: &str) -> Option<String> {
        self.find_concepts_in_text(raw_clause)
            .into_iter()
            .max_by_key(|(_, name)| name.chars().count())
            .map(|(_, name)| name)
    }

    /// Encode the unexplained `8×8` logic subspace residual
    ///   `Π_gap = Π_obs ∧ (I_8 - Π_ruled_1) ∧ ... ∧ (I_8 - Π_ruled_k)`
    /// into a unit 64D backward-recovery query `q_gap` (ZERO keyword rules, ZERO Softmax, ZERO averaging!)
    /// suitable for firing back into [`crate::v2::ClampedRelay4096`] / [`crate::v2::Hippocampus`].
    ///
    /// Returns `Some((pi_gap, q_gap, ranked_gap_concepts))` when unexplained residual volume > 0.35 dim,
    /// or `None` when the observation is already fully explained (no recovery needed).
    pub fn build_unexplained_gap_query(
        &self,
        conv: &WholeSentenceConverter,
        obs_concept: &str,
        ruled_out: &[&str],
    ) -> Option<(Mat8, Vec64, Vec<(String, f64)>)> {
        let mut pi_gap = self.proj(obs_concept)?;
        let mut ruled_projs = Vec::with_capacity(ruled_out.len());
        for &r in ruled_out {
            let pr = self.proj(r)?;
            ruled_projs.push(pr);
            pi_gap = intersect_proj(&pi_gap, &negate_proj(&pr));
        }
        if mat8_trace(&pi_gap) < 0.35 {
            return None;
        }
        let mut ranked = Vec::new();
        let mut q_sum = [0.0; D];
        for c in &self.concepts {
            if c == obs_concept || ruled_out.contains(&c.as_str()) {
                continue;
            }
            let pc = self.proj(c)?;
            let in_gap = mat8_inner(&pi_gap, &pc) / mat8_frob2(&pc).max(1e-12);
            let max_ruled_ov = ruled_projs
                .iter()
                .map(|pr| compatible_volume(&pc, pr))
                .fold(0.0f64, f64::max);
            let w = (in_gap - 0.75).max(0.0).powi(2) * (0.15 - max_ruled_ov).max(0.0);
            if w > 0.0 {
                ranked.push((c.clone(), in_gap));
                let cy = conv.convert_clause_strings(std::slice::from_ref(c))[0];
                for d in 0..D {
                    q_sum[d] += w * cy[d];
                }
            }
        }
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let qn = q_sum.iter().map(|v| v * v).sum::<f64>().sqrt();
        if qn < 1e-8 {
            return None;
        }
        for v in &mut q_sum {
            *v /= qn;
        }
        Some((pi_gap, q_sum, ranked))
    }

    /// Hybrid word+char variant of [`build_unexplained_gap_query`] so unseen multi-char compound
    /// concepts discovered on-the-fly (`海拔缺氧`) still yield semantic char-composed queries!
    pub fn build_unexplained_gap_query_hybrid(
        &self,
        word_conv: &WholeSentenceConverter,
        char_conv: &WholeSentenceConverter,
        obs_concept: &str,
        ruled_out: &[&str],
    ) -> Option<(Mat8, Vec64, Vec<(String, f64)>)> {
        let mut pi_gap = self.proj(obs_concept)?;
        let mut ruled_projs = Vec::with_capacity(ruled_out.len());
        for &r in ruled_out {
            let pr = self.proj(r)?;
            ruled_projs.push(pr);
            pi_gap = intersect_proj(&pi_gap, &negate_proj(&pr));
        }
        if mat8_trace(&pi_gap) < 0.35 {
            return None;
        }
        let mut ranked = Vec::new();
        let mut q_sum = [0.0; D];
        for c in &self.concepts {
            if c == obs_concept || ruled_out.contains(&c.as_str()) {
                continue;
            }
            let pc = self.proj(c)?;
            let in_gap = mat8_inner(&pi_gap, &pc) / mat8_frob2(&pc).max(1e-12);
            let max_ruled_ov = ruled_projs
                .iter()
                .map(|pr| compatible_volume(&pc, pr))
                .fold(0.0f64, f64::max);
            let w = (in_gap - 0.75).max(0.0).powi(2) * (0.15 - max_ruled_ov).max(0.0);
            if w > 0.0 {
                ranked.push((c.clone(), in_gap));
                let cy = convert_clause_hybrid_v2(word_conv, char_conv, std::slice::from_ref(c))[0];
                for d in 0..D {
                    q_sum[d] += w * cy[d];
                }
            }
        }
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let qn = q_sum.iter().map(|v| v * v).sum::<f64>().sqrt();
        if qn < 1e-8 {
            return None;
        }
        for v in &mut q_sum {
            *v /= qn;
        }
        Some((pi_gap, q_sum, ranked))
    }
}

// ============================================================================
// 3. Zero-Dilution Unit-Sphere Sparse `ReLU²` Polarity Gate (ZERO String Rules!)
// ============================================================================

/// Extracted non-entity neural features for a single clause (pure vectors, zero text rules!).
#[derive(Clone, Debug)]
pub struct ClausePolarityFeatures {
    /// Contextual word-level states `unit(y_pol[t] + 0.5 * h2_pol[t])` for each non-entity token.
    pub tok_states: Vec<Vec64>,
    /// Identity-anchored character-level states `y_char_pol[c]` for every Chinese char in non-entity tokens.
    pub chr_states: Vec<Vec64>,
}

/// Zero-dilution unit-sphere multi-prototype sparse `ReLU²` neural polarity gate:
///   `E_neg(clause) = Σ_t Σ_k ReLU(<û_tok[k], z_t> - tau_tok)^2 + Σ_c Σ_k ReLU(<û_chr[k], u_c> - tau_chr)^2`
/// where every detector row is strictly constrained onto the unit sphere `S^{63}` (`smooth_unit64`).
/// Because random unseen neutral vectors on `S^{63}` have `σ = 1/8 = 0.125`, thresholds `tau ≈ 0.50 = 4σ`
/// keep neutral words strictly silent (`0.0000`, false-positive tail `< 3e-5`) while any single negation
/// token or morpheme fires an undiluted `ReLU²` pulse!
#[derive(Clone, Debug)]
pub struct SparsePolarityGate {
    pub w_tok: Vec<Vec64>,
    pub tau_tok: f64,
    pub w_chr: Vec<Vec64>,
    pub tau_chr: f64,
    frozen_ck: Option<u64>,
}

/// Analytical gradients for [`SparsePolarityGate`].
#[derive(Clone, Debug)]
pub struct SparsePolarityGrad {
    pub w_tok: Vec<Vec64>,
    pub tau_tok: f64,
    pub w_chr: Vec<Vec64>,
    pub tau_chr: f64,
}

impl SparsePolarityGate {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            w_tok: vec![rng.unit_vec64()],
            tau_tok: 0.52,
            w_chr: vec![rng.unit_vec64()],
            tau_chr: 0.52,
            frozen_ck: None,
        }
    }

    pub fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity((self.w_tok.len() + self.w_chr.len()) * D + 2);
        for v in &self.w_tok {
            flat.extend_from_slice(v);
        }
        flat.push(self.tau_tok);
        for v in &self.w_chr {
            flat.extend_from_slice(v);
        }
        flat.push(self.tau_chr);
        checksum_f64_slice(&flat)
    }

    pub fn freeze(&mut self) {
        self.frozen_ck = Some(self.checksum());
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.frozen_ck == Some(self.checksum())
    }

    pub fn frozen_checksum(&self) -> Option<u64> {
        self.frozen_ck
    }

    pub fn from_persisted(
        w_tok: Vec<Vec64>,
        tau_tok: f64,
        w_chr: Vec<Vec64>,
        tau_chr: f64,
        frozen_ck: Option<u64>,
    ) -> Result<Self, String> {
        let gate = Self {
            w_tok,
            tau_tok,
            w_chr,
            tau_chr,
            frozen_ck,
        };
        if let Some(expected) = frozen_ck {
            let actual = gate.checksum();
            if actual != expected {
                return Err(format!(
                    "SparsePolarityGate 0-bit checksum mismatch: expected {:#x}, got {:#x}",
                    expected, actual
                ));
            }
        }
        Ok(gate)
    }

    /// Extract pure neural features for a clause around an anchor token position `ent_pos`
    /// using the frozen identity-anchored word/char converters + frozen `DecoupledBridgeQK64`.
    pub fn extract_features(
        word_conv_pol: &WholeSentenceConverter,
        char_conv_pol: &WholeSentenceConverter,
        bridge_pol: &DecoupledBridgeQK64,
        toks: &[String],
        ent_pos: Option<usize>,
    ) -> ClausePolarityFeatures {
        let ys = convert_clause_hybrid_v2(word_conv_pol, char_conv_pol, toks);
        let p1 = bridge_pol.forward_qk_pass(&ys);
        let p2 = bridge_pol.forward_qk_pass(&p1.h);
        let mut tok_states = Vec::new();
        let mut chr_states = Vec::new();
        for (t, w) in toks.iter().enumerate() {
            if Some(t) == ent_pos {
                continue;
            }
            let mut mix = [0.0; D];
            for d in 0..D {
                mix[d] = ys[t][d] + 0.50 * p2.h[t][d];
            }
            tok_states.push(smooth_unit64(&mix).0);
            for ch in w.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)) {
                let mut buf = [0u8; 4];
                let cs = ch.encode_utf8(&mut buf);
                if let Some(vc) = char_conv_pol.y_of_word(cs) {
                    chr_states.push(vc);
                }
            }
        }
        ClausePolarityFeatures { tok_states, chr_states }
    }

    /// Seed unit-sphere prototype banks strictly via **pure geometric minimal-pair novelty** (ZERO string matching!):
    /// for each `(pos_feat, neg_feat)` pair, pick the token vector in `neg_feat` with the lowest max cosine
    /// against `pos_feat` (and likewise for character vectors), then refine via exact unit-sphere SGD!
    pub fn fit_from_minimal_pairs(
        &mut self,
        pairs: &[(ClausePolarityFeatures, ClausePolarityFeatures)],
        extra_positives: &[ClausePolarityFeatures],
        steps: usize,
        lr: f64,
    ) {
        assert!(
            self.frozen_ck.is_none(),
            "Refusing to modify a 0-bit frozen SparsePolarityGate!"
        );
        self.w_tok.clear();
        self.w_chr.clear();
        for (pos_f, neg_f) in pairs {
            if let Some(best_z) = Self::most_novel_vec(&neg_f.tok_states, &pos_f.tok_states) {
                if !self.w_tok.iter().any(|w| cos64(w, &best_z) > 0.92) {
                    self.w_tok.push(best_z);
                }
            }
            if let Some(best_u) = Self::most_novel_vec(&neg_f.chr_states, &pos_f.chr_states) {
                if !self.w_chr.iter().any(|w| cos64(w, &best_u) > 0.92) {
                    self.w_chr.push(best_u);
                }
            }
        }
        self.tau_tok = 0.52;
        self.tau_chr = 0.52;

        let mut samples = Vec::with_capacity(pairs.len() * 2 + extra_positives.len());
        for (pos_f, neg_f) in pairs {
            samples.push((pos_f.clone(), false));
            samples.push((neg_f.clone(), true));
        }
        for p in extra_positives {
            samples.push((p.clone(), false));
        }
        self.train(&samples, steps, lr, 0.12);
    }

    fn most_novel_vec(neg_vecs: &[Vec64], pos_vecs: &[Vec64]) -> Option<Vec64> {
        let mut best: Option<(f64, Vec64)> = None;
        for &nv in neg_vecs {
            let max_sim = pos_vecs
                .iter()
                .map(|pv| cos64(&nv, pv))
                .fold(f64::NEG_INFINITY, f64::max);
            if best.map(|(s, _)| max_sim < s).unwrap_or(true) {
                best = Some((max_sim, nv));
            }
        }
        best.map(|(_, v)| normalize64(&v))
    }

    /// Compute `(tok_neg_energy, chr_neg_energy, total_neg_energy)`.
    /// Strictly `0.0` when all tokens & characters are polarity-neutral!
    pub fn negation_energy(&self, feat: &ClausePolarityFeatures) -> (f64, f64, f64) {
        let u_tok: Vec<Vec64> = self.w_tok.iter().map(|w| smooth_unit64(w).0).collect();
        let u_chr: Vec<Vec64> = self.w_chr.iter().map(|w| smooth_unit64(w).0).collect();
        let mut e_tok = 0.0;
        for z in &feat.tok_states {
            for wk in &u_tok {
                let g = dot64(wk, z) - self.tau_tok;
                if g > 0.0 {
                    e_tok += g * g;
                }
            }
        }
        let mut e_chr = 0.0;
        for u in &feat.chr_states {
            for wk in &u_chr {
                let g = dot64(wk, u) - self.tau_chr;
                if g > 0.0 {
                    e_chr += g * g;
                }
            }
        }
        (e_tok, e_chr, e_tok + e_chr)
    }

    /// Exact differentiable loss & analytical gradient through unit-sphere prototypes (`smooth_unit64_bwd`).
    pub fn loss_and_grad(
        &self,
        samples: &[(ClausePolarityFeatures, bool)],
        pos_margin: f64,
    ) -> (f64, SparsePolarityGrad) {
        let kt = self.w_tok.len();
        let kc = self.w_chr.len();
        let u_tok: Vec<(Vec64, f64)> = self.w_tok.iter().map(smooth_unit64).collect();
        let u_chr: Vec<(Vec64, f64)> = self.w_chr.iter().map(smooth_unit64).collect();

        let mut loss = 0.0;
        let mut gu_tok = vec![[0.0; D]; kt];
        let mut gtau_tok = 0.0;
        let mut gu_chr = vec![[0.0; D]; kc];
        let mut gtau_chr = 0.0;
        let target_e = 0.20;

        for (feat, is_neg) in samples {
            if !*is_neg {
                for z in &feat.tok_states {
                    for k in 0..kt {
                        let g = dot64(&u_tok[k].0, z) - self.tau_tok + pos_margin;
                        if g > 0.0 {
                            loss += 0.5 * g * g;
                            for d in 0..D {
                                gu_tok[k][d] += g * z[d];
                            }
                            gtau_tok -= g;
                        }
                    }
                }
                for u in &feat.chr_states {
                    for k in 0..kc {
                        let g = dot64(&u_chr[k].0, u) - self.tau_chr + pos_margin;
                        if g > 0.0 {
                            loss += 0.5 * g * g;
                            for d in 0..D {
                                gu_chr[k][d] += g * u[d];
                            }
                            gtau_chr -= g;
                        }
                    }
                }
            } else {
                let (e_tok, e_chr, _) = self.negation_energy(feat);
                if e_tok < target_e {
                    let diff = target_e - e_tok;
                    loss += 0.5 * diff * diff;
                    let d_de = -diff;
                    for z in &feat.tok_states {
                        for k in 0..kt {
                            let g = dot64(&u_tok[k].0, z) - self.tau_tok;
                            if g > 0.0 {
                                let c = d_de * 2.0 * g;
                                for d in 0..D {
                                    gu_tok[k][d] += c * z[d];
                                }
                                gtau_tok -= c;
                            }
                        }
                    }
                }
                if e_chr < target_e {
                    let diff = target_e - e_chr;
                    loss += 0.5 * diff * diff;
                    let d_de = -diff;
                    for u in &feat.chr_states {
                        for k in 0..kc {
                            let g = dot64(&u_chr[k].0, u) - self.tau_chr;
                            if g > 0.0 {
                                let c = d_de * 2.0 * g;
                                for d in 0..D {
                                    gu_chr[k][d] += c * u[d];
                                }
                                gtau_chr -= c;
                            }
                        }
                    }
                }
            }
        }

        let mut gw_tok = Vec::with_capacity(kt);
        for k in 0..kt {
            gw_tok.push(smooth_unit64_bwd(&self.w_tok[k], u_tok[k].1, &gu_tok[k]));
        }
        let mut gw_chr = Vec::with_capacity(kc);
        for k in 0..kc {
            gw_chr.push(smooth_unit64_bwd(&self.w_chr[k], u_chr[k].1, &gu_chr[k]));
        }
        (
            loss,
            SparsePolarityGrad {
                w_tok: gw_tok,
                tau_tok: gtau_tok,
                w_chr: gw_chr,
                tau_chr: gtau_chr,
            },
        )
    }

    pub fn train(
        &mut self,
        samples: &[(ClausePolarityFeatures, bool)],
        steps: usize,
        lr: f64,
        pos_margin: f64,
    ) {
        assert!(
            self.frozen_ck.is_none(),
            "Refusing to modify a 0-bit frozen SparsePolarityGate!"
        );
        for st in 0..steps {
            let step_lr = lr * (1.0 - 0.5 * (st as f64) / (steps.max(1) as f64));
            let (_, g) = self.loss_and_grad(samples, pos_margin);
            for k in 0..self.w_tok.len() {
                for d in 0..D {
                    self.w_tok[k][d] -= step_lr * g.w_tok[k][d].clamp(-2.0, 2.0);
                }
                self.w_tok[k] = normalize64(&self.w_tok[k]);
            }
            for k in 0..self.w_chr.len() {
                for d in 0..D {
                    self.w_chr[k][d] -= step_lr * g.w_chr[k][d].clamp(-2.0, 2.0);
                }
                self.w_chr[k] = normalize64(&self.w_chr[k]);
            }
            self.tau_tok = (self.tau_tok - 0.25 * step_lr * g.tau_tok.clamp(-1.0, 1.0)).clamp(0.45, 0.72);
            self.tau_chr = (self.tau_chr - 0.25 * step_lr * g.tau_chr.clamp(-1.0, 1.0)).clamp(0.45, 0.72);
        }
    }
}

// ============================================================================
// 4. Hybrid Clause Conversion & Zero-Concept-List Unsupervised Causal Extraction
// ============================================================================

/// Convert a tokenized Chinese clause using both `word_conv` and `char_conv` (open vocab, zero `<UNK>`).
pub fn convert_clause_hybrid_v2(
    word_conv: &WholeSentenceConverter,
    char_conv: &WholeSentenceConverter,
    words: &[String],
) -> Vec<Vec64> {
    let base_ys = word_conv.convert_clause_strings(words);
    let mut out = Vec::with_capacity(words.len());
    for (t, w) in words.iter().enumerate() {
        if word_conv.token_id(w).is_some() {
            out.push(base_ys[t]);
        } else {
            let mut acc = [0.0; D];
            let mut hits = 0usize;
            for ch in w.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)) {
                let mut buf = [0u8; 4];
                let cs = ch.encode_utf8(&mut buf);
                if let Some(vy) = char_conv.y_of_word(cs) {
                    for i in 0..D {
                        acc[i] += vy[i];
                    }
                    hits += 1;
                }
            }
            if hits > 0 {
                let cu = normalize64(&acc);
                let mut mix = [0.0; D];
                for i in 0..D {
                    mix[i] = 0.55 * base_ys[t][i] + 0.45 * cu[i];
                }
                out.push(normalize64(&mix));
            } else {
                out.push(base_ys[t]);
            }
        }
    }
    out
}

/// Segment a raw clause while keeping discovered multi-token concept strings intact (never chopping OOV concepts).
pub fn segment_preserving_spans<F>(raw: &str, spans: &[&str], mut base_seg: F) -> (Vec<String>, Vec<Option<usize>>)
where
    F: FnMut(&str) -> Vec<String>,
{
    let mut marks: Vec<(usize, usize, usize)> = Vec::new();
    for (si, &sp) in spans.iter().enumerate() {
        if !sp.is_empty() {
            if let Some(pos) = raw.find(sp) {
                marks.push((pos, pos + sp.len(), si));
            }
        }
    }
    marks.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| (b.1 - b.0).cmp(&(a.1 - a.0))));
    let mut clean: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur = 0usize;
    for (s, e, si) in marks {
        if s >= cur {
            clean.push((s, e, si));
            cur = e;
        }
    }
    let mut toks = Vec::new();
    let mut out_pos = vec![None; spans.len()];
    let mut byte_pos = 0usize;
    for (s, e, si) in clean {
        if s > byte_pos {
            toks.extend(base_seg(&raw[byte_pos..s]));
        }
        out_pos[si] = Some(toks.len());
        toks.push(raw[s..e].to_string());
        byte_pos = e;
    }
    if byte_pos < raw.len() {
        toks.extend(base_seg(&raw[byte_pos..]));
    }
    (toks, out_pos)
}

/// Extracted edge audit entry produced strictly without a concept list or logic cue table.
#[derive(Clone, Debug)]
pub struct ExtractedCausalEdge {
    pub sentence: String,
    pub src: String,
    pub dst: String,
    pub s_imp: f64,
    pub s_rev: f64,
    pub s_bg: f64,
    pub asym_score: f64,
    pub accepted: bool,
}

/// Unsupervised domain concept discovery + causal edge extraction using ONLY:
/// 1. Frozen modern-corpus token frequency (`word_conv_role.freq`) to separate general glue vs domain stems;
/// 2. Frozen `DecoupledBridgeQK64` token-level bridge affinity + boundary-token bridge sharpening +
///    directional pair asymmetry `s_imp(A→B) - s_imp(B→A)`;
/// 3. Cross-sentence maximal phrase recurrence (recurring domain nodes take priority over 1-occurrence background words!).
///
/// ZERO hardcoded concept lists (`dom.concepts`) and ZERO hardcoded Chinese logic/cue strings!
pub struct UnsupervisedCausalExtractor<'a> {
    pub word_conv_role: &'a WholeSentenceConverter,
    pub char_conv: &'a WholeSentenceConverter,
    pub bridge_role: &'a DecoupledBridgeQK64,
    pub mu_sem: Vec64,
    pub r_imp_proto: Vec64,
    pub r_bg_proto: Vec64,
}

impl<'a> UnsupervisedCausalExtractor<'a> {
    /// Compute centered pure-LOO semantic bridge vector between two spans in a raw clause.
    pub fn centered_bridge_vec<F>(&self, raw_clause: &str, src: &str, dst: &str, base_seg: F) -> Vec64
    where
        F: FnMut(&str) -> Vec<String>,
    {
        let (toks, pos) = segment_preserving_spans(raw_clause, &[src, dst], base_seg);
        let sp = pos[0].unwrap_or(0);
        let op = pos[1].unwrap_or(toks.len().saturating_sub(1));
        let ys = convert_clause_hybrid_v2(self.word_conv_role, self.char_conv, &toks);
        let r_raw = self
            .bridge_role
            .extract_loo_semantic_bridge_and_progress(&ys, sp, op)
            .r_sem;
        let mut sub = [0.0; D];
        for d in 0..D {
            sub[d] = r_raw[d] - self.mu_sem[d];
        }
        smooth_unit64(&sub).0
    }

    pub fn token_bridge_affinity(&self, h2: &[Vec64], t: usize) -> (f64, f64) {
        let mut raw = [0.0; D];
        for i in 0..D {
            let mut s = 0.0;
            for j in 0..D {
                s += self.bridge_role.w_br[i][j] * h2[t][j];
            }
            raw[i] = s;
        }
        // Project onto the same unit sphere S^63 as `mu_sem` BEFORE centering so scale shifts
        // in `||w_br||` can never collapse `raw - mu_sem` into `-mu_sem`!
        let su = smooth_unit64(&raw).0;
        let mut br = [0.0; D];
        for i in 0..D {
            br[i] = su[i] - self.mu_sem[i];
        }
        let bu = smooth_unit64(&br).0;
        (cos64(&bu, &self.r_imp_proto), cos64(&bu, &self.r_bg_proto))
    }

    /// Discover recurring domain concepts (`sent_count >= 2`) and 1-occurrence rare compound concepts
    /// strictly from raw unseen Chinese sentences (ZERO concept list, ZERO hardcoded words!).
    /// Returns `(recurring_concepts, rare_single_concepts)`.
    pub fn discover_concepts_from_raw_sentences<F>(
        &self,
        raw_sents: &[&str],
        mut base_seg: F,
    ) -> (Vec<String>, Vec<String>)
    where
        F: FnMut(&str) -> Vec<String>,
    {
        let total_modern_toks: usize = self.word_conv_role.freq.iter().sum();
        // General modern glue threshold (~0.015% of corpus tokens -> ~30 in 15k sentences):
        // cleanly masks high-freq function/discourse tokens (`如果/一旦/同样/最终/造成/导致/引发/遭到/和/与/在/被/出现/同时/...`)
        // while keeping rare domain stems (including single-char stems like `财`, `报` when next to rare words!).
        let glue_freq_cap = ((total_modern_toks as f64) * 0.00018).round().max(24.0) as usize;
        let rare_freq_cap = ((total_modern_toks as f64) * 0.00008).round().max(10.0) as usize;

        let mut sent_toks: Vec<Vec<String>> = Vec::with_capacity(raw_sents.len());
        let mut sent_is_glue: Vec<Vec<bool>> = Vec::with_capacity(raw_sents.len());
        let mut sent_is_rare: Vec<Vec<bool>> = Vec::with_capacity(raw_sents.len());
        let mut sent_neural_op: Vec<Vec<bool>> = Vec::with_capacity(raw_sents.len());
        let mut sent_punct_after: Vec<Vec<bool>> = Vec::with_capacity(raw_sents.len());

        for &raw in raw_sents {
            let toks = base_seg(raw);
            let mut punct_after = vec![false; toks.len()];
            let mut cursor = 0usize;
            let mut prev_end: Option<usize> = None;
            for (t, w) in toks.iter().enumerate() {
                if let Some(rel) = raw[cursor..].find(w.as_str()) {
                    let s_pos = cursor + rel;
                    if let Some(pe) = prev_end {
                        if t > 0 && raw[pe..s_pos].chars().any(is_boundary_punct) {
                            punct_after[t - 1] = true;
                        }
                    }
                    let e_pos = s_pos + w.len();
                    prev_end = Some(e_pos);
                    cursor = e_pos;
                }
            }
            let ys = convert_clause_hybrid_v2(self.word_conv_role, self.char_conv, &toks);
            let p1 = self.bridge_role.forward_qk_pass(&ys);
            let p2 = self.bridge_role.forward_qk_pass(&p1.h);
            let mut glue = Vec::with_capacity(toks.len());
            let mut rare = Vec::with_capacity(toks.len());
            let mut nop = Vec::with_capacity(toks.len());
            for (t, w) in toks.iter().enumerate() {
                let bf = self.word_conv_role.freq_of_word(w);
                let (sim_imp, sim_bg) = self.token_bridge_affinity(&p2.h, t);
                // A causal operator strictly aligns with `r_imp_proto` (NEVER `sim_bg > 0.32`, which
                // fires on normal concept tokens whenever `r_bg_proto ≈ -r_imp_proto`!).
                let neural_op = sim_imp > 0.28 && sim_imp > sim_bg + 0.15;
                // Only high-freq tokens (>= glue_freq_cap) or neural relational operators are general glue.
                let is_glue = bf >= glue_freq_cap || neural_op;
                glue.push(is_glue);
                rare.push(bf <= rare_freq_cap && !neural_op);
                nop.push(neural_op);
            }
            sent_toks.push(toks);
            sent_is_glue.push(glue);
            sent_is_rare.push(rare);
            sent_neural_op.push(nop);
            sent_punct_after.push(punct_after);
        }

        // Pass 1: Collect candidate contiguous non-glue token spans (1..=5 tokens, 2..=6 chars) containing >=1 rare stem.
        // Strictly forbids leading/trailing boundary tokens from being neural relational operators or general glue
        // (prevents leading causal verbs like `导致/致/引发` from gluing onto effect concepts while still allowing
        // 4–5 fine-grained tokens to form complete 4–6 char compounds like `资金链断裂 / 高海拔缺氧 / 逾期交货`!).
        let mut span_sent_sets: FxHashMap<String, FxHashSet<usize>> = FxHashMap::default();
        let mut span_tokens_repr: FxHashMap<String, Vec<String>> = FxHashMap::default();

        let mod_cap = glue_freq_cap * 10;
        for (si, toks) in sent_toks.iter().enumerate() {
            let n = toks.len();
            for l in 0..n {
                let mut acc_chars = 0usize;
                for r in l..(l + 5).min(n) {
                    if r > l && sent_punct_after[si][r - 1] {
                        break;
                    }
                    acc_chars += toks[r].chars().count();
                    if acc_chars > 6 {
                        break;
                    }
                    let mut ok_boundary = true;
                    let mut has_content = false;
                    for k in l..=r {
                        let bf = self.word_conv_role.freq_of_word(&toks[k]);
                        if !sent_is_glue[si][k] && !sent_neural_op[si][k] {
                            has_content = true;
                        }
                        if l == r {
                            if sent_is_glue[si][k] || sent_neural_op[si][k] {
                                ok_boundary = false;
                                break;
                            }
                        } else if k == l {
                            // Never let a general glue/operator word (`导致/引发/造成`) start a recurring concept!
                            if sent_is_glue[si][k] || sent_neural_op[si][k] {
                                ok_boundary = false;
                                break;
                            }
                        } else if k == r {
                            if sent_neural_op[si][k] || bf >= mod_cap {
                                ok_boundary = false;
                                break;
                            }
                        } else if sent_neural_op[si][k] {
                            ok_boundary = false;
                            break;
                        }
                    }
                    if !ok_boundary || !has_content {
                        continue;
                    }
                    if !(2..=6).contains(&acc_chars) {
                        continue;
                    }
                    let joined: String = toks[l..=r].concat();
                    span_sent_sets.entry(joined.clone()).or_default().insert(si);
                    span_tokens_repr
                        .entry(joined)
                        .or_insert_with(|| toks[l..=r].to_vec());
                }
            }
        }

        // Pass 2: Crystallize maximal recurring domain concepts (`sent_count >= 2`).
        let recurring_raw: Vec<(String, usize)> = span_sent_sets
            .iter()
            .filter(|(_, sset)| sset.len() >= 2)
            .map(|(sp, sset)| (sp.clone(), sset.len()))
            .collect();

        let mut recurring: Vec<String> = Vec::new();
        for (sp, cnt) in &recurring_raw {
            let shadowed_by_longer = recurring_raw
                .iter()
                .any(|(other, ocnt)| other != sp && other.contains(sp.as_str()) && *ocnt >= *cnt);
            let wraps_more_freq_core = recurring_raw
                .iter()
                .any(|(other, ocnt)| other != sp && sp.contains(other.as_str()) && *ocnt > *cnt);
            if !shadowed_by_longer && !wraps_more_freq_core {
                recurring.push(sp.clone());
            }
        }

        // Pass 2b: Pure Neural Boundary-Token Bridge Sharpening (ZERO hardcoded verbs!):
        // Symmetric pure-geometric test using `DecoupledBridgeQK64`'s exact causal contrast score
        // `causal(A->B) = (s_imp(A->B) - s_bg(A->B)) + 0.5 * (s_imp(A->B) - s_imp(B->A))`:
        // 1. Leading boundary token `t_0` on an effect span (`left_anchor ... [t_0, rest]`):
        //    if releasing `t_0` into the bridge strictly raises causal bridge contrast, strip `t_0`!
        //    (e.g. `导致呼吸困难 -> 呼吸困难`, `招致客户投诉 -> 客户投诉`, `引发服务 -> 服务`)
        // 2. Trailing boundary token `t_last` on a cause span (`[rest, t_last] ... right_anchor`):
        //    if releasing `t_last` into the bridge strictly raises causal bridge contrast, strip `t_last`!
        //    (e.g. `缺陷必然 -> 缺陷`, `侵入必然 -> 侵入`)
        let causal_pair_score = |ext: &Self, raw: &str, a: &str, b: &str, seg: &mut F| -> f64 {
            let r_ab = ext.centered_bridge_vec(raw, a, b, &mut *seg);
            let r_ba = ext.centered_bridge_vec(raw, b, a, &mut *seg);
            let s_imp = cos64(&r_ab, &ext.r_imp_proto);
            let s_rev = cos64(&r_ba, &ext.r_imp_proto);
            let s_bg = cos64(&r_ab, &ext.r_bg_proto);
            (s_imp - s_bg) + 0.5 * (s_imp - s_rev)
        };
        let mut refined_recurring = Vec::with_capacity(recurring.len());
        for sp in &recurring {
            let mut cur_sp = sp.clone();
            if let Some(tvec) = span_tokens_repr.get(sp) {
                // Pure-geometric boundary sharpening on `>= 4`-char multi-token spans (`trimmed >= 2` chars):
                // releases a leading causal operator token only when doing so strictly lifts causal bridge contrast!
                if tvec.len() >= 2 && cur_sp.chars().count() >= 4 {
                    let trimmed_lead: String = tvec[1..].concat();
                    let min_gain = if cur_sp.chars().count() >= 5 { 0.03 } else { 0.12 };
                    if trimmed_lead.chars().count() >= 2 {
                        let mut gain_sum = 0.0;
                        let mut gain_cnt = 0usize;
                        for &raw in raw_sents {
                            if !raw.contains(cur_sp.as_str()) {
                                continue;
                            }
                            let Some(p_sp) = raw.find(cur_sp.as_str()) else { continue };
                            let left_anchor = recurring
                                .iter()
                                .filter(|&o| {
                                    o != sp
                                        && raw
                                            .find(o.as_str())
                                            .map(|po| po + o.len() < p_sp)
                                            .unwrap_or(false)
                                })
                                .max_by_key(|o| o.chars().count());
                            if let Some(la) = left_anchor {
                                let sc_full = causal_pair_score(self, raw, la, &cur_sp, &mut base_seg);
                                let sc_trim = causal_pair_score(self, raw, la, &trimmed_lead, &mut base_seg);
                                gain_sum += sc_trim - sc_full;
                                gain_cnt += 1;
                            }
                        }
                        if gain_cnt > 0 && gain_sum / (gain_cnt as f64) > min_gain {
                            cur_sp = trimmed_lead;
                        }
                    }
                }
            }
            if !refined_recurring.contains(&cur_sp) {
                refined_recurring.push(cur_sp);
            }
        }
        recurring = refined_recurring;

        // Pass 3: Discover 1-occurrence domain concepts (e.g. `酸雨 / 忘了合闸 / 抵押物贬值 / 企业虚增收入`)
        // strictly as maximal non-operator islands flanked by neural operators (`!sent_neural_op`),
        // containing >= 1 rare/domain token (2..=6 chars, zero hardcoded words!).
        let mut rare_singles: Vec<String> = Vec::new();
        for (si, toks) in sent_toks.iter().enumerate() {
            let n = toks.len();
            let raw = raw_sents[si];
            let mut covered: Vec<(usize, usize)> = Vec::new();
            for c in &recurring {
                if let Some(p) = raw.find(c.as_str()) {
                    covered.push((p, p + c.len()));
                }
            }
            let mut l = 0usize;
            while l < n {
                if sent_is_glue[si][l] {
                    l += 1;
                    continue;
                }
                let mut r = l;
                let mut acc_chars = toks[l].chars().count();
                let mut has_content = !sent_is_glue[si][l] && !sent_neural_op[si][l];
                while r + 1 < n
                    && !sent_punct_after[si][r]
                    && !sent_neural_op[si][r + 1]
                    && (r + 1 - l) < 5
                {
                    let next_chars = toks[r + 1].chars().count();
                    if acc_chars + next_chars > 6 {
                        break;
                    }
                    let bf_next = self.word_conv_role.freq_of_word(&toks[r + 1]);
                    // Allow internal ultra-high-freq particle (e.g. `了` in `忘了合闸`) only if a non-operator token follows!
                    if bf_next >= mod_cap {
                        let has_follow_non_glue = r + 2 < n
                            && !sent_punct_after[si][r + 1]
                            && !sent_neural_op[si][r + 2]
                            && self.word_conv_role.freq_of_word(&toks[r + 2]) < mod_cap
                            && acc_chars + next_chars + toks[r + 2].chars().count() <= 6;
                        if !has_follow_non_glue {
                            break;
                        }
                    }
                    acc_chars += next_chars;
                    if !sent_is_glue[si][r + 1] && !sent_neural_op[si][r + 1] {
                        has_content = true;
                    }
                    r += 1;
                }
                // Trim any trailing ultra-high-freq particle or neural operator (keep head noun suffixes like `产/方`!)
                while r > l
                    && (sent_neural_op[si][r]
                        || self.word_conv_role.freq_of_word(&toks[r]) >= mod_cap)
                {
                    r -= 1;
                }
                let joined: String = toks[l..=r].concat();
                let ch_len = joined.chars().count();
                if has_content && (2..=6).contains(&ch_len) {
                    if let Some(p) = raw.find(joined.as_str()) {
                        let e = p + joined.len();
                        let overlaps = covered.iter().any(|&(cs, ce)| p < ce && cs < e);
                        if !overlaps && !recurring.contains(&joined) && !rare_singles.contains(&joined) {
                            rare_singles.push(joined);
                        }
                    }
                }
                l = r + 1;
            }
        }

        recurring.sort_by(|a, b| {
            let ca = span_sent_sets.get(a).map(|s| s.len()).unwrap_or(1);
            let cb = span_sent_sets.get(b).map(|s| s.len()).unwrap_or(1);
            cb.cmp(&ca)
                .then_with(|| b.chars().count().cmp(&a.chars().count()))
                .then_with(|| a.cmp(b))
        });
        (recurring, rare_singles)
    }

    fn locate_non_overlapping(raw: &str, pool: &[String]) -> Vec<(usize, usize, String)> {
        let mut hits: Vec<(usize, usize, String)> = Vec::new();
        for c in pool {
            if let Some(pos) = raw.find(c.as_str()) {
                hits.push((pos, c.len(), c.clone()));
            }
        }
        hits.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut kept: Vec<(usize, usize, String)> = Vec::new();
        for (pos, len, name) in hits {
            let end = pos + len;
            if !kept.iter().any(|&(p, l, _)| pos < p + l && p < end) {
                kept.push((pos, len, name));
            }
        }
        kept.sort_by_key(|x| x.0);
        kept
    }

    /// Pure geometric bidirectional causal direction scoring between two concepts in `raw`:
    /// compares `a -> b` vs `b -> a` using only the learned `BridgeQK64` prototypes (`r_imp_proto`,
    /// `r_bg_proto`) with ZERO hardcoded cue words.
    pub fn score_directional_pair<F>(
        &self,
        raw: &str,
        a: &str,
        b: &str,
        base_seg: &mut F,
    ) -> (f64, f64, f64, f64, f64, f64)
    where
        F: FnMut(&str) -> Vec<String>,
    {
        let r_ab = self.centered_bridge_vec(raw, a, b, &mut *base_seg);
        let r_ba = self.centered_bridge_vec(raw, b, a, &mut *base_seg);
        let s_imp_ab = cos64(&r_ab, &self.r_imp_proto);
        let s_imp_ba = cos64(&r_ba, &self.r_imp_proto);
        let s_bg_ab = cos64(&r_ab, &self.r_bg_proto);
        let s_bg_ba = cos64(&r_ba, &self.r_bg_proto);
        let asym_ab = (s_imp_ab - s_bg_ab) + 0.5 * (s_imp_ab - s_imp_ba);
        let asym_ba = (s_imp_ba - s_bg_ba) + 0.5 * (s_imp_ba - s_imp_ab);
        (s_imp_ab, s_imp_ba, s_bg_ab, s_bg_ba, asym_ab, asym_ba)
    }

    /// Full zero-concept-list pipeline on raw unseen domain sentences:
    /// 1. Discovers recurring domain concepts + 1-occurrence rare compounds automatically (ZERO `dom.concepts`!);
    /// 2. If a sentence already mentions `>= 2` recurring domain concepts, evaluates causal bridges strictly
    ///    between those recurring domain nodes (preventing 1-occurrence background words from hijacking distractors!);
    ///    otherwise pairs the sentence's recurring concept with its rare compound cause;
    /// 3. Accepts causal edges strictly via pure directional asymmetry `(s_imp(A→B) - s_imp(B→A)) - 0.5*ReLU(s_bg)`.
    pub fn extract_edges_from_raw_sentences<F>(
        &self,
        raw_sents: &[&str],
        mut base_seg: F,
    ) -> (Vec<String>, Vec<ExtractedCausalEdge>)
    where
        F: FnMut(&str) -> Vec<String>,
    {
        let (recurring, rare_singles) = self.discover_concepts_from_raw_sentences(raw_sents, &mut base_seg);
        let mut all_concepts = recurring.clone();
        for rs in &rare_singles {
            if !all_concepts.contains(rs) {
                all_concepts.push(rs.clone());
            }
        }
        let mut results = Vec::new();

        for &raw in raw_sents {
            // Graph-node priority: if >=2 recurring domain concepts appear, score strictly among them!
            let rec_present = Self::locate_non_overlapping(raw, &recurring);
            let present = if rec_present.len() >= 2 {
                rec_present
            } else {
                Self::locate_non_overlapping(raw, &all_concepts)
            };
            if present.len() < 2 {
                continue;
            }

            let mut best: Option<ExtractedCausalEdge> = None;
            for i in 0..present.len() {
                for j in (i + 1)..present.len() {
                    let (pa, la, ref a) = present[i];
                    let (pb, _, ref b) = present[j];
                    if pb <= pa + la {
                        continue;
                    }
                    let (s_imp_ab, s_imp_ba, s_bg_ab, s_bg_ba, asym_ab, asym_ba) =
                        self.score_directional_pair(raw, a, b, &mut base_seg);
                    let cand = if asym_ba > asym_ab {
                        ExtractedCausalEdge {
                            sentence: raw.to_string(),
                            src: b.clone(),
                            dst: a.clone(),
                            s_imp: s_imp_ba,
                            s_rev: s_imp_ab,
                            s_bg: s_bg_ba,
                            asym_score: asym_ba,
                            accepted: s_imp_ba > 0.15 && asym_ba > 0.15,
                        }
                    } else {
                        ExtractedCausalEdge {
                            sentence: raw.to_string(),
                            src: a.clone(),
                            dst: b.clone(),
                            s_imp: s_imp_ab,
                            s_rev: s_imp_ba,
                            s_bg: s_bg_ab,
                            asym_score: asym_ab,
                            accepted: s_imp_ab > 0.15 && asym_ab > 0.15,
                        }
                    };
                    if best
                        .as_ref()
                        .map(|b0| cand.asym_score > b0.asym_score)
                        .unwrap_or(true)
                    {
                        best = Some(cand);
                    }
                }
            }
            if let Some(edge) = best {
                results.push(edge);
            }
        }

        (all_concepts, results)
    }

    /// Role-guided concept discovery powered strictly by Mini-BERT [`HippocampusV2`]:
    /// replaces hardcoded corpus-frequency ratios (`0.00018/0.00008/4×`) and hardcoded `2..=6` char caps
    /// with the learned `FunctionWordGate` symbolic roles (`Content / Glue / Switch`) + `DecoupledBridgeQK64`
    /// neural bridge operator detection (ZERO Hippocampus 64D vectors exposed to reasoning!).
    pub fn discover_concepts_with_hippo_roles(
        &self,
        raw_sents: &[&str],
        hippo: &HippocampusV2,
    ) -> (Vec<String>, Vec<String>) {
        let mut span_sent_sets: FxHashMap<String, FxHashSet<usize>> = FxHashMap::default();
        for (si, &raw) in raw_sents.iter().enumerate() {
            let read = hippo.read_sentence(raw);
            let toks = &read.tokens;
            if toks.is_empty() {
                continue;
            }
            let ys = convert_clause_hybrid_v2(self.word_conv_role, self.char_conv, toks);
            let p1 = self.bridge_role.forward_qk_pass(&ys);
            let p2 = self.bridge_role.forward_qk_pass(&p1.h);

            // Split cleanly along punctuation, learned `Glue`/`Switch` roles, and neural bridge operators
            let mut cur = String::new();
            for (t, tok) in toks.iter().enumerate() {
                let is_punct = tok.chars().all(is_boundary_punct);
                let role = read
                    .token_roles
                    .get(t)
                    .copied()
                    .unwrap_or(WordRoleClass::Content);
                let (sim_imp, sim_bg) = self.token_bridge_affinity(&p2.h, t);
                let neural_op = sim_imp > 0.24 || sim_bg > 0.30;
                if is_punct || role != WordRoleClass::Content || neural_op {
                    if !cur.is_empty() {
                        span_sent_sets.entry(std::mem::take(&mut cur)).or_default().insert(si);
                    }
                } else {
                    cur.push_str(tok);
                }
            }
            if !cur.is_empty() {
                span_sent_sets.entry(cur).or_default().insert(si);
            }
        }

        let mut recurring: Vec<String> = Vec::new();
        let mut singles: Vec<String> = Vec::new();
        for (sp, sset) in &span_sent_sets {
            if sset.len() >= 2 {
                recurring.push(sp.clone());
            } else {
                singles.push(sp.clone());
            }
        }
        recurring.sort_by(|a, b| {
            let ca = span_sent_sets.get(a).map(|s| s.len()).unwrap_or(1);
            let cb = span_sent_sets.get(b).map(|s| s.len()).unwrap_or(1);
            cb.cmp(&ca).then_with(|| a.cmp(b))
        });
        singles.sort();
        (recurring, singles)
    }
}

/// Entity-agnostic learned question verification direction head (`keep: c0⇒c1` vs `flip: c1⇒c0`).
/// Operates strictly on concept-masked `[before, between, after]` contextualized `BridgeQK64` vectors
/// with ZERO hardcoded Chinese cue words.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct QDirHead {
    pub w: Vec<f64>,
    pub b: f64,
    pub tau_prob: f64,
}

impl QDirHead {
    pub fn load_from_json<P: AsRef<std::path::Path>>(path: P) -> Result<Self, String> {
        let s = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("read qdir head failed: {}", e))?;
        let head: Self =
            serde_json::from_str(&s).map_err(|e| format!("parse qdir head failed: {}", e))?;
        if head.w.len() != 3 * D {
            return Err(format!("qdir head dim mismatch: {} != {}", head.w.len(), 3 * D));
        }
        Ok(head)
    }

    pub fn should_flip<F>(
        &self,
        word_conv: &WholeSentenceConverter,
        char_conv: &WholeSentenceConverter,
        bridge: &DecoupledBridgeQK64,
        text: &str,
        c0: &str,
        c1: &str,
        mut base_seg: F,
    ) -> (bool, f64)
    where
        F: FnMut(&str) -> Vec<String>,
    {
        let (toks, pos) = segment_preserving_spans(text, &[c0, c1], &mut base_seg);
        let (Some(i0), Some(i1)) = (pos[0], pos[1]) else {
            return (false, 0.5);
        };
        let (a, b) = if i0 <= i1 { (i0, i1) } else { (i1, i0) };
        let ys = convert_clause_hybrid_v2(word_conv, char_conv, &toks);
        let p1 = bridge.forward_qk_pass(&ys);
        let p2 = bridge.forward_qk_pass(&p1.h);
        let (mut before, mut between, mut after) = ([0.0f64; D], [0.0f64; D], [0.0f64; D]);
        for t in 0..toks.len() {
            if t == a || t == b {
                continue;
            }
            let dst = if t < a {
                &mut before
            } else if t < b {
                &mut between
            } else {
                &mut after
            };
            for d in 0..D {
                dst[d] += ys[t][d] + 0.5 * p2.h[t][d];
            }
        }
        let ub = smooth_unit64(&before).0;
        let um = smooth_unit64(&between).0;
        let ua = smooth_unit64(&after).0;
        let mut z = self.b;
        for d in 0..D {
            z += self.w[d] * ub[d] + self.w[D + d] * um[d] + self.w[2 * D + d] * ua[d];
        }
        let prob = if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let e = z.exp();
            e / (1.0 + e)
        };
        (prob >= self.tau_prob, prob)
    }
}
