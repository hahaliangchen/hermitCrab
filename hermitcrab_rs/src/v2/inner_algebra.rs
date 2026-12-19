//! Inner Layer: Self-Organizing `8×8` Matrix Engine, Dynamic Context Star Field,
//! Unified 3-Family Pure Algebraic Reverse Solver, and Gödel `min` Spotlight (`内层 8×8 代数引擎`).
//!
//! Strictly enforces HermitCrab V2 invariants:
//! - Same 64D currency folded zero-cost into `8×8` non-commutative associative matrices.
//! - ZERO permanent global stars: star mass `w_r(C)` is computed dynamically on the fly strictly
//!   from 2-round `ReLU²` algebraic intertwining inside the active context `C` (unrelated domains = `0.00000`).
//! - Non-amplifying soft cap (`||out|| <= ||in||` on noise -> zero free energy, zero hallucination!).
//! - ZERO explicit `+/-` polarity bits: unified 3-family pure algebraic inverse covers exact `M_己`
//!   retraction, von Neumann regular inverses, and symmetric local-unit equivalences.
//! - Gödel `min` spotlight intersection with honest `∅` contradiction abstention.

use crate::v2::math64::{
    cos64, dot64, mat8_at_mul, mat8_cos, mat8_frob, mat8_frob2, mat8_inner, mat8_mul, mat8_mul_bt,
    mat8_soft_cap, mat8_soft_cap_bwd, mat8_to_vec64, Mat8, Rng64, Vec64, S,
};
use rustc_hash::FxHashMap;

pub const ALGEBRA_SOFT_CAP: f64 = 3.0;
pub const STAR_ALPHA_DAMP: f64 = 0.62; // Strictly < 1.0 so unguided noise decays to 0!
pub const STAR_BETA_BOOST: f64 = 0.72;
pub const STAR_TAU_IGNITE: f64 = 0.30;

/// Which of the 3 pure algebraic inverse families matched a relation operator `M`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InverseFamily {
    /// Family 1: Exact `M_己` retraction (`O·M = M_己` or `M·O = M_己`, e.g. `父↔子`, `封赏↔受封`)
    SelfReturnRetraction,
    /// Family 2: von Neumann regular inverse (`M·O·M = M ∧ O·M·O = O`, excluding idempotents, e.g. `劲敌↔劲敌`)
    VonNeumannRegular,
    /// Family 3: Symmetric local-unit equivalence (`M² = M ∧ ∃ O ≠ M: M·O = O ∧ O·M = O`, e.g. `盟友↔盟友`)
    SymmetricLocalUnit,
}

/// Inner `8×8` relational/event operator algebra sharing the exact 64D space.
#[derive(Clone)]
pub struct InnerAlgebra8 {
    pub names: Vec<String>,
    pub name_to_id: FxHashMap<String, usize>,
    pub ops: Vec<Mat8>,
    /// Index of the learned idempotent self-return operator `M_己` (rank < 8, zero rigidity conflict!)
    pub self_id: usize,
}

impl InnerAlgebra8 {
    /// Create a new `InnerAlgebra8` with relation names; `self_name` (e.g. `"己"`) is registered as `self_id`.
    pub fn new(rel_names: &[&str], self_name: &str, seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let mut names = Vec::with_capacity(rel_names.len());
        let mut name_to_id = FxHashMap::default();
        let mut ops = Vec::with_capacity(rel_names.len());
        let mut self_id = None;

        for (idx, &nm) in rel_names.iter().enumerate() {
            names.push(nm.to_string());
            name_to_id.insert(nm.to_string(), idx);
            if nm == self_name {
                self_id = Some(idx);
            }
            // Start orthogonal-ish on unit Frobenius sphere so off-diagonal cosine begins near 0
            let m = rng.mat8(1.0);
            let f = mat8_frob(&m).max(1e-8);
            let mut unit_m = [[0.0; S]; S];
            for i in 0..S {
                for j in 0..S {
                    unit_m[i][j] = m[i][j] / f;
                }
            }
            ops.push(unit_m);
        }
        let sid = self_id.expect("self_name (e.g. `己`) must be present in rel_names");
        // Seed `M_己` near scaled identity `0.50 * I_8` + small noise so idempotent/retraction
        // algebra converges cleanly without rank collapse.
        for i in 0..S {
            for j in 0..S {
                ops[sid][i][j] = if i == j { 0.50 } else { rng.gauss() * 0.04 };
            }
        }
        Self {
            names,
            name_to_id,
            ops,
            self_id: sid,
        }
    }

    pub fn id_of(&self, name: &str) -> Option<usize> {
        self.name_to_id.get(name).copied()
    }

    pub fn vec64_of(&self, id: usize) -> Vec64 {
        mat8_to_vec64(&self.ops[id])
    }

    /// Decode any `8×8` matrix (or 64D state) by QK cosine similarity; returns `(best_id, best_cos, frob_norm)`.
    pub fn decode(&self, m: &Mat8) -> (usize, f64, f64) {
        let f = mat8_frob(m);
        if f < 1e-9 {
            return (self.self_id, 0.0, 0.0);
        }
        let mut best_id = 0;
        let mut best_cos = -2.0;
        for (i, op) in self.ops.iter().enumerate() {
            let c = mat8_cos(m, op);
            if c > best_cos {
                best_cos = c;
                best_id = i;
            }
        }
        (best_id, best_cos, f)
    }

    /// Measure real crowding: maximum absolute off-diagonal cosine between any two distinct operators.
    pub fn max_off_diagonal_cos(&self) -> f64 {
        let mut mx = 0.0f64;
        for i in 0..self.ops.len() {
            for j in (i + 1)..self.ops.len() {
                mx = mx.max(mat8_cos(&self.ops[i], &self.ops[j]).abs());
            }
        }
        mx
    }

    /// Exact loss & analytic gradient for a single 2-hop composition rule `(a, b) -> c`:
    ///   `P = soft_cap(M_a · M_b)` aligned to `M_c`, plus unit-sphere Frobenius regularization
    ///   and sparse `ReLU²` off-diagonal repulsion against unrelated operators (`d_neg > 0.15`).
    pub fn composition_rule_loss_and_grad(
        &self,
        a: usize,
        b: usize,
        c: usize,
        ortho_margin: f64,
        ortho_weight: f64,
    ) -> (f64, FxHashMap<usize, Mat8>) {
        let prod = mat8_mul(&self.ops[a], &self.ops[b]);
        let (p_cap, den) = mat8_soft_cap(&prod, ALGEBRA_SOFT_CAP);

        let mut loss = 0.0;
        let mut gp_cap = [[0.0; S]; S];
        let mut grads: FxHashMap<usize, Mat8> = FxHashMap::default();
        let mut gc = [[0.0; S]; S];

        for i in 0..S {
            for j in 0..S {
                let diff = p_cap[i][j] - self.ops[c][i][j];
                loss += 0.5 * diff * diff;
                gp_cap[i][j] += diff;
                gc[i][j] -= diff;
            }
        }

        // One-sided lower Frobenius floor `||M||_F >= 1.2` + tiny L2 decay:
        // - Prevents trivial zero-matrix collapse (`0 * 0 = 0`)!
        // - NEVER blocks rank-r idempotents (`M_己`, `M_盟友`) from freely growing to `||P||_F >= sqrt(r) > 1.2`!
        for &idx in &[a, b, c] {
            let f2 = mat8_frob2(&self.ops[idx]);
            let r = (1e-8 + f2).sqrt();
            let gap = 1.2 - r;
            let ent = grads.entry(idx).or_insert([[0.0; S]; S]);
            if gap > 0.0 {
                loss += 0.5 * 0.25 * gap * gap;
                let coeff = -0.25 * gap / r;
                for i in 0..S {
                    for j in 0..S {
                        ent[i][j] += coeff * self.ops[idx][i][j];
                    }
                }
            }
            loss += 0.0002 * f2;
            for i in 0..S {
                for j in 0..S {
                    ent[i][j] += 0.0004 * self.ops[idx][i][j];
                }
            }
        }

        // Sparse ReLU² orthogonality hinge between `M_c` and unrelated operators `k != c` (ZERO Softmax!)
        for k in 0..self.ops.len() {
            if k == c {
                continue;
            }
            let nc = (1e-8 + mat8_frob2(&self.ops[c])).sqrt();
            let nk = (1e-8 + mat8_frob2(&self.ops[k])).sqrt();
            let inner = mat8_inner(&self.ops[c], &self.ops[k]);
            let cos_ck = inner / (nc * nk);
            if cos_ck.abs() > ortho_margin {
                let sign = cos_ck.signum();
                let excess = cos_ck.abs() - ortho_margin;
                loss += 0.5 * ortho_weight * excess * excess;
                let d_loss_d_cos = ortho_weight * excess * sign;
                let inv_ncnk = 1.0 / (nc * nk);
                let c_self_coeff = cos_ck / (nc * nc);
                let k_self_coeff = cos_ck / (nk * nk);
                let ek = grads.entry(k).or_insert([[0.0; S]; S]);
                for i in 0..S {
                    for j in 0..S {
                        gc[i][j] += d_loss_d_cos * (self.ops[k][i][j] * inv_ncnk - self.ops[c][i][j] * c_self_coeff);
                        ek[i][j] += d_loss_d_cos * (self.ops[c][i][j] * inv_ncnk - self.ops[k][i][j] * k_self_coeff);
                    }
                }
            }
        }

        let g_prod = mat8_soft_cap_bwd(&prod, den, ALGEBRA_SOFT_CAP, &gp_cap);
        let ga = mat8_mul_bt(&g_prod, &self.ops[b]);
        let gb = mat8_at_mul(&self.ops[a], &g_prod);

        for (idx, gm) in [(a, ga), (b, gb), (c, gc)] {
            let ent = grads.entry(idx).or_insert([[0.0; S]; S]);
            for i in 0..S {
                for j in 0..S {
                    ent[i][j] += gm[i][j];
                }
            }
        }

        (loss, grads)
    }

    /// Train the `8×8` operator algebra strictly from 2-hop composition laws `(a, b) -> c`.
    pub fn train_composition_laws(
        &mut self,
        rules: &[(usize, usize, usize)],
        epochs: usize,
        lr: f64,
        seed: u64,
    ) {
        let mut rng = Rng64::new(seed);
        let mut order: Vec<usize> = (0..rules.len()).collect();
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        for ep in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = rng.usize_below(i + 1);
                order.swap(i, j);
            }
            let cur_lr = lr / (1.0 + 0.004 * (ep as f64));
            for &idx in &order {
                let (a, b, c) = rules[idx];
                let (_, grads) = self.composition_rule_loss_and_grad(a, b, c, 0.18, 0.25);
                for (oid, gm) in grads {
                    for i in 0..S {
                        for j in 0..S {
                            self.ops[oid][i][j] -= cur_lr * clip(gm[i][j]);
                        }
                    }
                }
            }
        }
    }

    /// Dynamic Context-Conditioned Star Field (`语境动态恒星引力场`):
    /// ZERO permanent global stars! Given the active context operators `context_ops` (e.g. the
    /// relations currently observed in a passage/query), runs 2 rounds of algebraic `ReLU²`
    /// intertwining (`M_u · M_v`) to elect whichever operators sit at the densest algebraic nexus
    /// of THIS context. Unrelated domains & garbage noise stay strictly `0.00000`!
    pub fn compute_dynamic_context_stars(&self, context_ops: &[Mat8]) -> Vec<f64> {
        let n_rel = self.ops.len();
        let mut masses = vec![0.0; n_rel];
        if context_ops.is_empty() {
            return masses;
        }
        let ctx_tau = 0.55;
        let mass_floor = 0.05;

        // Round 1: Direct active context matches (ignore near-zero noise matrices!)
        let mut active_ids: Vec<(usize, f64)> = Vec::new();
        for cm in context_ops {
            let f = mat8_frob(cm);
            if f < 0.25 {
                continue;
            }
            let (bid, bcos, _) = self.decode(cm);
            if bcos > ctx_tau {
                let s = bcos - ctx_tau;
                let w = s * s;
                masses[bid] += w;
                active_ids.push((bid, w));
            }
        }
        if active_ids.is_empty() {
            return vec![0.0; n_rel];
        }

        // Round 2: Algebraic intertwining (every pairwise product `M_u · M_v` of active context ops
        // lifts the hub operators that bind this exact narrative context together!)
        let mut inter_mass = vec![0.0; n_rel];
        for &(u, wu) in &active_ids {
            for &(v, wv) in &active_ids {
                let prod = mat8_mul(&self.ops[u], &self.ops[v]);
                let (p_cap, _) = mat8_soft_cap(&prod, ALGEBRA_SOFT_CAP);
                for r in 0..n_rel {
                    if r == self.self_id {
                        continue;
                    }
                    let c = mat8_cos(&p_cap, &self.ops[r]) - ctx_tau;
                    if c > 0.0 {
                        inter_mass[r] += (wu * wv).sqrt() * c * c;
                    }
                }
            }
        }

        let mut total = vec![0.0; n_rel];
        let mut max_m = 0.0f64;
        for r in 0..n_rel {
            if r == self.self_id {
                continue;
            }
            total[r] = 0.40 * masses[r] + inter_mass[r];
            if total[r] > max_m {
                max_m = total[r];
            }
        }
        if max_m < 1e-9 {
            return vec![0.0; n_rel];
        }
        for r in 0..n_rel {
            let norm_m = total[r] / max_m;
            total[r] = if norm_m >= mass_floor { norm_m } else { 0.0 };
        }
        total
    }

    /// Star-guided multi-hop `8×8` chaining with strictly non-amplifying dynamics:
    /// - Damps by `STAR_ALPHA_DAMP < 1.0` each hop (zero free energy on noise!);
    /// - Only ignites a dynamic star basin when `cos(M_t, M_star) > STAR_TAU_IGNITE` AND `star_mass > 0`;
    /// - Returns `(final_mat, hops_ignited)`!
    pub fn chain_with_dynamic_stars(
        &self,
        hop_ops: &[Mat8],
        star_masses: &[f64],
    ) -> (Mat8, usize) {
        if hop_ops.is_empty() {
            return (self.ops[self.self_id], 0);
        }
        let mut cur = hop_ops[0];
        let mut ignitions = 0usize;

        for hop in &hop_ops[1..] {
            let prod = mat8_mul(&cur, hop);
            let (capped, _) = mat8_soft_cap(&prod, ALGEBRA_SOFT_CAP);
            let mut damped = [[0.0; S]; S];
            for i in 0..S {
                for j in 0..S {
                    damped[i][j] = STAR_ALPHA_DAMP * capped[i][j];
                }
            }
            // Apply Dynamic Context Star Gravity Basin (sparse ReLU² — zero Softmax!)
            let cur_norm = mat8_frob(&damped);
            let mut pull = [[0.0; S]; S];
            let mut ignited_here = false;
            if cur_norm > 0.12 {
                for (r, &mass) in star_masses.iter().enumerate() {
                    if mass <= 0.0 {
                        continue;
                    }
                    let align = mat8_cos(&damped, &self.ops[r]) - STAR_TAU_IGNITE;
                    if align > 0.0 {
                        ignited_here = true;
                        let g = STAR_BETA_BOOST * mass * align * align;
                        for i in 0..S {
                            for j in 0..S {
                                pull[i][j] += g * self.ops[r][i][j];
                            }
                        }
                    }
                }
            }
            if ignited_here {
                ignitions += 1;
            }
            let mut next = [[0.0; S]; S];
            for i in 0..S {
                for j in 0..S {
                    next[i][j] = damped[i][j] + pull[i][j];
                }
            }
            cur = mat8_soft_cap(&next, ALGEBRA_SOFT_CAP).0;
        }
        (cur, ignitions)
    }

    /// Unified 3-Family Pure Algebraic Reverse Solver (ZERO explicit `+/-` polarity bits!):
    /// Given operator `rel_id`, discovers its algebraic reverse purely from matrix multiplication laws:
    ///   1. Exact `M_己` retraction (`O·M = M_己` or `M·O = M_己`)
    ///   2. von Neumann regular inverse (`M·O·M = M ∧ O·M·O = O`, excluding idempotents)
    ///   3. Symmetric local-unit equivalence (`M² = M ∧ ∃ O ≠ M: M·O = O ∧ O·M = O`)
    pub fn solve_algebraic_reverse(&self, rel_id: usize) -> Option<(usize, InverseFamily, f64)> {
        if rel_id == self.self_id {
            return Some((self.self_id, InverseFamily::SelfReturnRetraction, 1.0));
        }
        let m = &self.ops[rel_id];
        let m_self = &self.ops[self.self_id];

        // Family 1: Exact M_己 retraction (`max(cos(O·M, 己), cos(M·O, 己))`)
        let mut best_f1: Option<(usize, f64)> = None;
        for (o_id, o) in self.ops.iter().enumerate() {
            if o_id == self.self_id {
                continue;
            }
            let om = mat8_soft_cap(&mat8_mul(o, m), ALGEBRA_SOFT_CAP).0;
            let mo = mat8_soft_cap(&mat8_mul(m, o), ALGEBRA_SOFT_CAP).0;
            let score = mat8_cos(&om, m_self).max(mat8_cos(&mo, m_self));
            if score > 0.78 && best_f1.map_or(true, |(_, s)| score > s) {
                best_f1 = Some((o_id, score));
            }
        }
        if let Some((oid, sc)) = best_f1 {
            return Some((oid, InverseFamily::SelfReturnRetraction, sc));
        }

        // Check whether M is idempotent (`M² ≈ M`)
        let m2 = mat8_soft_cap(&mat8_mul(m, m), ALGEBRA_SOFT_CAP).0;
        let is_idempotent = mat8_cos(&m2, m) > 0.80;

        // Family 2: von Neumann regular inverse (`M·O·M ≈ M ∧ O·M·O ≈ O`, excluding idempotents!)
        if !is_idempotent {
            let mut best_f2: Option<(usize, f64)> = None;
            for (o_id, o) in self.ops.iter().enumerate() {
                if o_id == self.self_id {
                    continue;
                }
                let mo = mat8_soft_cap(&mat8_mul(m, o), ALGEBRA_SOFT_CAP).0;
                let mom = mat8_soft_cap(&mat8_mul(&mo, m), ALGEBRA_SOFT_CAP).0;
                let om = mat8_soft_cap(&mat8_mul(o, m), ALGEBRA_SOFT_CAP).0;
                let omo = mat8_soft_cap(&mat8_mul(&om, o), ALGEBRA_SOFT_CAP).0;
                let sc = mat8_cos(&mom, m).min(mat8_cos(&omo, o));
                if sc > 0.75 && best_f2.map_or(true, |(_, s)| sc > s) {
                    best_f2 = Some((o_id, sc));
                }
            }
            if let Some((oid, sc)) = best_f2 {
                return Some((oid, InverseFamily::VonNeumannRegular, sc));
            }
        }

        // Family 3: Local Subgroup Identity Equivalence (`M² ≈ M ∧ ∃ O ≠ M: M·O ≈ O ∧ O·M ≈ O ∧ O² ≈ M`)
        // Pure finite-group criterion: `M` is the identity of a local Z_2 involution subgroup `{M, O}`
        // (e.g. `{盟友, 劲敌}` where `劲敌² = 盟友`), guaranteeing `M` is symmetric (`M^{-1} = M`) while
        // cleanly rejecting asymmetric partial orders (`兄`/`弟`, which have no square-root involution `O² = 兄`)!
        if is_idempotent {
            let mut best_witness = 0.0f64;
            for (o_id, o) in self.ops.iter().enumerate() {
                if o_id == rel_id || o_id == self.self_id {
                    continue;
                }
                let mo = mat8_soft_cap(&mat8_mul(m, o), ALGEBRA_SOFT_CAP).0;
                let om = mat8_soft_cap(&mat8_mul(o, m), ALGEBRA_SOFT_CAP).0;
                let oo = mat8_soft_cap(&mat8_mul(o, o), ALGEBRA_SOFT_CAP).0;
                let sc = mat8_cos(&mo, o).min(mat8_cos(&om, o)).min(mat8_cos(&oo, m));
                if sc > best_witness {
                    best_witness = sc;
                }
            }
            if best_witness > 0.78 {
                return Some((rel_id, InverseFamily::SymmetricLocalUnit, best_witness));
            }
        }

        None
    }
}

/// Gödel `min` Spotlight for multi-clue 64D entity narrowing with honest `∅` contradiction abstention!
#[derive(Clone, Default)]
pub struct Spotlight64 {
    entities: Vec<(String, Vec<Vec64>)>, // (entity_name, attribute_vectors)
}

impl Spotlight64 {
    pub fn new() -> Self {
        Self {
            entities: Vec::new(),
        }
    }

    pub fn register_entity_clue(&mut self, entity_name: &str, clue_vec: Vec64) {
        if let Some((_, clues)) = self.entities.iter_mut().find(|(n, _)| n == entity_name) {
            clues.push(clue_vec);
        } else {
            self.entities.push((entity_name.to_string(), vec![clue_vec]));
        }
    }

    /// Intersect an arbitrary set of 64D query clues using strict Gödel `min` (ZERO averaging!):
    /// An entity only survives if EVERY SINGLE clue matches above `threshold`. Contradictory clue
    /// sets cleanly return an empty list (`∅` abstention!).
    pub fn narrow(&self, query_clues: &[Vec64], threshold: f64) -> Vec<(String, f64)> {
        if query_clues.is_empty() {
            return Vec::new();
        }
        let mut hits = Vec::new();
        for (name, attrs) in &self.entities {
            let mut min_score = 1.0f64;
            for q in query_clues {
                let best_attr = attrs
                    .iter()
                    .map(|a| cos64(q, a).max(0.0))
                    .fold(0.0f64, f64::max);
                min_score = min_score.min(best_attr);
            }
            if min_score >= threshold {
                hits.push((name.clone(), min_score));
            }
        }
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        hits
    }

    /// Convenience helper checking whether two 64D clue vectors are orthogonal/contradictory.
    pub fn clue_alignment(a: &Vec64, b: &Vec64) -> f64 {
        dot64(a, b)
    }
}
