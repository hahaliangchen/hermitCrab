//! Ideal-condition feasibility gates (Gates 1 & 2) bridging learned rank-3 `Resonance3D`
//! rooms to HermitCrab's "spatial assembly + relative coordinates + relative constraint
//! equation system `Phi_gamma`" specification (`SESSION_20261215 §3, §5.2–5.3`).
//!
//! Strictly `#[cfg(test)]` (child of `events::resonance`); zero production code changes,
//! zero hardcoded synonym/stopword tables, zero averaging, zero cross-room raw vector addition.

use super::*;
use crate::math3d::{
    align_so3_single, cross3, dot3, inv3x3, mat3x3_mul_mat3x3, mat3x3_mul_vec3, mat3x3_transpose,
    norm3, unit3, FastRng,
};

mod gates_34;

type Mat3 = [[f64; 3]; 3];

const EYE3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// Same 5-degree non-collinearity threshold used by v6b Audit A (`HERMITCRAB_CLOSED_LOOP_SPEC.md`).
const SIN_5_DEG: f64 = 0.08715574274765817;

#[inline]
fn sub3(a: Vector, b: Vector) -> Vector {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: Vector, b: Vector) -> Vector {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: Vector, s: f64) -> Vector {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn outer3(a: Vector, b: Vector) -> Mat3 {
    [
        [a[0] * b[0], a[0] * b[1], a[0] * b[2]],
        [a[1] * b[0], a[1] * b[1], a[1] * b[2]],
        [a[2] * b[0], a[2] * b[1], a[2] * b[2]],
    ]
}

fn mat_add(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] + b[i][j];
        }
    }
    c
}

fn mat_sub(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] - b[i][j];
        }
    }
    c
}

fn mat_scale(a: &Mat3, s: f64) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] * s;
        }
    }
    c
}

fn mat_frob(a: &Mat3) -> f64 {
    let mut s = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            s += a[i][j] * a[i][j];
        }
    }
    s.sqrt()
}

fn det3(a: &Mat3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

fn col(m: &Mat3, j: usize) -> Vector {
    [m[0][j], m[1][j], m[2][j]]
}

fn from_cols(c0: Vector, c1: Vector, c2: Vector) -> Mat3 {
    [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ]
}

fn rand_so3(rng: &mut FastRng) -> Mat3 {
    let mut m = rng.rand_orthonormal_3x3();
    if det3(&m) < 0.0 {
        for i in 0..3 {
            m[i][2] = -m[i][2];
        }
    }
    m
}

/// Exact cyclic Jacobi eigendecomposition of symmetric 3x3 matrix.
/// Returns eigenvalues in **ascending** order and `V` whose columns are unit eigenvectors.
fn sym_eig3(a_in: &Mat3) -> ([f64; 3], Mat3) {
    let mut a = *a_in;
    for i in 0..3 {
        for j in (i + 1)..3 {
            let s = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = s;
            a[j][i] = s;
        }
    }
    let mut v = EYE3;
    for _ in 0..60 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() < 1e-15 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            a[p][p] -= t * apq;
            a[q][q] += t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = c * a[r][p] - s * a[r][q];
            let arq = s * a[r][p] + c * a[r][q];
            a[r][p] = arp;
            a[p][r] = arp;
            a[r][q] = arq;
            a[q][r] = arq;
            for i in 0..3 {
                let vip = c * v[i][p] - s * v[i][q];
                let viq = s * v[i][p] + c * v[i][q];
                v[i][p] = vip;
                v[i][q] = viq;
            }
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let vals = [a[order[0]][order[0]], a[order[1]][order[1]], a[order[2]][order[2]]];
    let vecs = from_cols(col(&v, order[0]), col(&v, order[1]), col(&v, order[2]));
    (vals, vecs)
}

/// 3x3 SVD `C = U * diag(s) * V^T` with `s[0] >= s[1] >= s[2] >= 0` and orthogonal `U, V`.
fn svd3(c: &Mat3) -> (Mat3, [f64; 3], Mat3) {
    let ctc = mat3x3_mul_mat3x3(&mat3x3_transpose(c), c);
    let (evals_asc, v_asc) = sym_eig3(&ctc);
    let mut v = from_cols(col(&v_asc, 2), col(&v_asc, 1), col(&v_asc, 0));
    if det3(&v) < 0.0 {
        for i in 0..3 {
            v[i][2] = -v[i][2];
        }
    }
    let s = [
        evals_asc[2].max(0.0).sqrt(),
        evals_asc[1].max(0.0).sqrt(),
        evals_asc[0].max(0.0).sqrt(),
    ];
    let mut u_cols = [[0.0; 3]; 3];
    for j in 0..3 {
        if s[j] > 1e-10 {
            u_cols[j] = scale3(mat3x3_mul_vec3(c, col(&v, j)), 1.0 / s[j]);
        }
    }
    // Complete any degenerate left singular vectors via cross product / arbitrary orthonormal basis.
    if s[0] <= 1e-10 {
        return (EYE3, [0.0; 3], mat3x3_transpose(&v));
    }
    u_cols[0] = unit3(u_cols[0]);
    if s[1] <= 1e-10 {
        let ref_v = if u_cols[0][0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        u_cols[1] = unit3(cross3(u_cols[0], ref_v));
    } else {
        let proj = dot3(u_cols[1], u_cols[0]);
        u_cols[1] = unit3(sub3(u_cols[1], scale3(u_cols[0], proj)));
    }
    let third = unit3(cross3(u_cols[0], u_cols[1]));
    if s[2] > 1e-10 && dot3(u_cols[2], third) < 0.0 {
        u_cols[2] = scale3(third, -1.0);
    } else {
        u_cols[2] = third;
    }
    let u = from_cols(u_cols[0], u_cols[1], u_cols[2]);
    (u, s, mat3x3_transpose(&v))
}

/// Kabsch / Wahba alignment mapping `src -> dst`.
/// Returns `None` if fewer than 2 anchors or anchors are collinear (`angle <= 5°`).
fn kabsch(src: &[Vector], dst: &[Vector], proper_so3: bool) -> Option<(Mat3, f64, f64)> {
    if src.len() < 2 || src.len() != dst.len() {
        return None;
    }
    let mut h = [[0.0; 3]; 3];
    let mut pairs = Vec::with_capacity(src.len());
    for (&a, &b) in src.iter().zip(dst) {
        if norm3(a) <= 1e-6 || norm3(b) <= 1e-6 {
            continue;
        }
        let ua = unit3(a);
        let ub = unit3(b);
        pairs.push((ua, ub));
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += ub[i] * ua[j];
            }
        }
    }
    if pairs.len() < 2 {
        return None;
    }
    let (mut src_noncol, mut dst_noncol) = (false, false);
    for i in 0..pairs.len() {
        for j in (i + 1)..pairs.len() {
            if norm3(cross3(pairs[i].0, pairs[j].0)) > SIN_5_DEG {
                src_noncol = true;
            }
            if norm3(cross3(pairs[i].1, pairs[j].1)) > SIN_5_DEG {
                dst_noncol = true;
            }
        }
    }
    if !src_noncol || !dst_noncol {
        return None;
    }
    let (u, _s, vt) = svd3(&h);
    let mut r = mat3x3_mul_mat3x3(&u, &vt);
    if proper_so3 && det3(&r) < 0.0 {
        let mut u_fix = u;
        for i in 0..3 {
            u_fix[i][2] = -u_fix[i][2];
        }
        r = mat3x3_mul_mat3x3(&u_fix, &vt);
    }
    let mut sq = 0.0;
    let mut mx = 0.0_f64;
    for &(ua, ub) in &pairs {
        let e = norm3(sub3(mat3x3_mul_vec3(&r, ua), ub));
        sq += e * e;
        mx = mx.max(e);
    }
    let rms = (sq / pairs.len() as f64).sqrt();
    Some((r, rms, mx))
}

/// Port of `verify_relative_relations.py::estimate` (Yin-Yang involution decomposition).
/// `P_common = (I + T) / 2`, `P_opposite = (I - T) / 2` (algebraic projection, NOT evidence average).
fn estimate_involution(x: &[Vector], y: &[Vector]) -> Option<(Mat3, Mat3, Mat3, Mat3)> {
    if x.len() < 3 || x.len() != y.len() {
        return None;
    }
    let mut c = [[0.0; 3]; 3];
    for (&xi, &yi) in x.iter().zip(y) {
        if norm3(xi) <= 1e-6 || norm3(yi) <= 1e-6 {
            continue;
        }
        let ux = unit3(xi);
        let uy = unit3(yi);
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += uy[i] * ux[j];
            }
        }
    }
    let (u, s, vt) = svd3(&c);
    if s[2] <= 1e-6 {
        return None;
    }
    let sym = mat_scale(&mat_add(&c, &mat3x3_transpose(&c)), 0.5);
    let (vals, axes) = sym_eig3(&sym);
    let mut p_opp = [[0.0; 3]; 3];
    for j in 0..3 {
        if vals[j] < 0.0 {
            let ax = col(&axes, j);
            p_opp = mat_add(&p_opp, &outer3(ax, ax));
        }
    }
    let p_com = mat_sub(&EYE3, &p_opp);
    let mirror = mat_sub(&EYE3, &mat_scale(&p_opp, 2.0));
    let polar = mat3x3_mul_mat3x3(&u, &vt);
    Some((mirror, polar, p_com, p_opp))
}

/// Port of `verify_room_assembly.py::signed_consistent` (BFS over scoped polarity ports).
fn signed_consistent(edges: &[(usize, usize, i8)]) -> bool {
    let mut adj: BTreeMap<usize, Vec<(usize, i8)>> = BTreeMap::new();
    for &(a, b, s) in edges {
        adj.entry(a).or_default().push((b, s));
        adj.entry(b).or_default().push((a, s));
    }
    let mut vals: BTreeMap<usize, i8> = BTreeMap::new();
    for &start in adj.keys() {
        if vals.contains_key(&start) {
            continue;
        }
        vals.insert(start, 1);
        let mut stack = vec![start];
        while let Some(a) = stack.pop() {
            let va = vals[&a];
            for &(b, s) in &adj[&a] {
                let pred = va * s;
                if let Some(&vb) = vals.get(&b) {
                    if vb != pred {
                        return false;
                    }
                } else {
                    vals.insert(b, pred);
                    stack.push(b);
                }
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JoinGrade {
    None,
    /// Single anchor or collinear anchors (`angle <= 5°`): WAKE-ONLY, never fused.
    Point,
    /// Two+ anchors with non-collinear pair (`> 5°`) and consistent alignment.
    Edge,
    /// Three+ anchors with non-collinear pair and tight geometric consistency.
    Face,
}

fn classify_join(src_q: &[Vector], dst_q: &[Vector], rms_tol: f64) -> (JoinGrade, usize, Option<(Mat3, f64)>) {
    let mut noncol_pairs = 0usize;
    for i in 0..src_q.len() {
        for j in (i + 1)..src_q.len() {
            if norm3(cross3(unit3(src_q[i]), unit3(src_q[j]))) > SIN_5_DEG
                && norm3(cross3(unit3(dst_q[i]), unit3(dst_q[j]))) > SIN_5_DEG
            {
                noncol_pairs += 1;
            }
        }
    }
    if src_q.is_empty() {
        return (JoinGrade::None, 0, None);
    }
    if src_q.len() == 1 || noncol_pairs == 0 {
        return (JoinGrade::Point, noncol_pairs, None);
    }
    let Some((r, rms, _mx)) = kabsch(src_q, dst_q, true) else {
        return (JoinGrade::Point, noncol_pairs, None);
    };
    if rms > rms_tol {
        // Shared words exist, yet their local geometries disagree -> treat as Point (do not fuse).
        return (JoinGrade::Point, noncol_pairs, Some((r, rms)));
    }
    let grade = if src_q.len() >= 3 && noncol_pairs >= 2 {
        JoinGrade::Face
    } else {
        JoinGrade::Edge
    };
    (grade, noncol_pairs, Some((r, rms)))
}

fn gram_max_diff(a: &[Vector], b: &[Vector]) -> f64 {
    let mut mx = 0.0_f64;
    for i in 0..a.len() {
        for j in (i + 1)..a.len() {
            let ca = cos3(a[i], a[j]);
            let cb = cos3(b[i], b[j]);
            mx = mx.max((ca - cb).abs());
        }
    }
    mx
}

/// Train a single `ResonanceRoom3D` using `DynamicResonanceBank`'s exact step/shrink routines.
/// Optional `init_anchors` pre-places shared anchors (in this room's local frame); if `pin_anchors`
/// is true, those anchors stay bitwise fixed (0-bit drift on inherited compass coordinates).
fn train_single_room(
    vocab_len: usize,
    sents: &[Vec<usize>],
    contra_sents: &[Vec<usize>],
    seed: u64,
    epochs: usize,
    init_anchors: &BTreeMap<usize, (Vector, Vector)>,
    pin_anchors: bool,
) -> DynamicResonanceBank {
    let pin = if pin_anchors { Some(init_anchors) } else { None };
    train_single_room_pinned(vocab_len, sents, contra_sents, seed, epochs, init_anchors, pin)
}

fn train_single_room_pinned(
    vocab_len: usize,
    sents: &[Vec<usize>],
    contra_sents: &[Vec<usize>],
    seed: u64,
    epochs: usize,
    init_anchors: &BTreeMap<usize, (Vector, Vector)>,
    pin_anchors: Option<&BTreeMap<usize, (Vector, Vector)>>,
) -> DynamicResonanceBank {
    let cfg = ResonanceConfig {
        use_swap_neg: true,
        use_r0_sponge: false,
        max_rooms: 1,
        settle_epochs: epochs,
        steps_per_sent: 0,
        z_anti: 0.15,
        l1: 0.008,
        ..Default::default()
    };
    let mut bank = DynamicResonanceBank::new(vocab_len, seed, cfg);
    bank.fit_wave1_familiarity(sents);
    bank.rooms.push(ResonanceRoom3D::new(vocab_len));
    for (&w, &(qv, kv)) in init_anchors {
        bank.rooms[0].q[w] = qv;
        bank.rooms[0].k[w] = kv;
    }
    let sent_set: BTreeSet<Vec<usize>> = sents.iter().cloned().collect();
    let sent_sets: Vec<BTreeSet<usize>> = sents.iter().map(|s| s.iter().copied().collect()).collect();
    for (si, ids) in sents.iter().enumerate() {
        bank.admit_room(0, ids);
        bank.rooms[0].sents.push(si);
        bank.rooms[0].content_vocab.extend(ids.iter().copied());
    }
    let mut order: Vec<usize> = (0..sents.len()).collect();
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = (bank.rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        for &si in &order {
            bank.step_room_on_sentence(0, &sents[si], &sent_sets[si], &sent_set, cfg.lr * 0.7);
            if let Some(pinned) = pin_anchors {
                for (&w, &(qv, kv)) in pinned {
                    bank.rooms[0].q[w] = qv;
                    bank.rooms[0].k[w] = kv;
                }
            }
        }
        // Optional explicit `PV#` contradictory-sentence repulsion (same ReLU² adjoint, zero magic).
        for cs in contra_sents {
            if cs.len() < 2 {
                continue;
            }
            let bm: Vec<f64> = cs.iter().map(|&w| bank.room_mask(0, w)).collect();
            let cache = bank.rooms[0].forward_two_round(cs, &bm, &cfg, false);
            let mut ds1 = vec![0.0; cs.len()];
            let mut ds2 = vec![0.0; cs.len()];
            for j in 0..cs.len() {
                if bm[j] == 0.0 { continue; }
                let v1 = (cache.s1[j] - cfg.target_neg()).max(0.0);
                if v1 > 0.0 { ds1[j] = 0.25 * cfg.neg_weight * v1; }
                if cfg.train_echo2 {
                    let v2 = (cache.s2[j] - cfg.target_neg()).max(0.0);
                    if v2 > 0.0 { ds2[j] = 0.25 * cfg.neg_weight * v2; }
                }
            }
            let (mut gq, mut gk) = (BTreeMap::new(), BTreeMap::new());
            bank.rooms[0].backward_two_round(cs, &bm, &cache, &ds1, &ds2, cfg.unordered, &mut gq, &mut gk);
            let step = cfg.lr * 0.7;
            for (w, dv) in gq {
                let c = clip_norm(dv, 2.0);
                for d in 0..3 { bank.rooms[0].q[w][d] -= step * c[d]; }
            }
            for (w, dv) in gk {
                let c = clip_norm(dv, 2.0);
                for d in 0..3 { bank.rooms[0].k[w][d] -= step * c[d]; }
            }
            if let Some(pinned) = pin_anchors {
                for (&w, &(qv, kv)) in pinned {
                    bank.rooms[0].q[w] = qv;
                    bank.rooms[0].k[w] = kv;
                }
            }
        }
        bank.shrink_room(0, cfg.lr * 0.7, cfg.l1);
        if let Some(pinned) = pin_anchors {
            for (&w, &(qv, kv)) in pinned {
                bank.rooms[0].q[w] = qv;
                bank.rooms[0].k[w] = kv;
            }
        }
    }
    bank
}

fn encode_lines(vb: &mut OpenVocab, lines: &[&str]) -> Vec<Vec<usize>> {
    lines
        .iter()
        .map(|l| vb.encode_add(&l.split_whitespace().collect::<Vec<_>>()))
        .collect()
}

fn shared_anchor_vecs(
    ra: &ResonanceRoom3D,
    rb: &ResonanceRoom3D,
    vocab_len: usize,
) -> (Vec<usize>, Vec<Vector>, Vec<Vector>, Vec<Vector>, Vec<Vector>) {
    let (mut ids, mut qa, mut qb, mut ka, mut kb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for w in 0..vocab_len {
        let (a_q, b_q) = (ra.qv(w), rb.qv(w));
        let (a_k, b_k) = (ra.kv(w, false), rb.kv(w, false));
        if norm3(a_q) > 1e-3 && norm3(b_q) > 1e-3 {
            ids.push(w);
            qa.push(a_q);
            qb.push(b_q);
            ka.push(a_k);
            kb.push(b_k);
        }
    }
    (ids, qa, qb, ka, kb)
}

fn anchor_vecs_for(
    ra: &ResonanceRoom3D,
    rb: &ResonanceRoom3D,
    words: &[usize],
) -> (Vec<Vector>, Vec<Vector>) {
    let (mut qa, mut qb) = (Vec::new(), Vec::new());
    for &w in words {
        let (a_q, b_q) = (ra.qv(w), rb.qv(w));
        if norm3(a_q) > 1e-3 && norm3(b_q) > 1e-3 {
            qa.push(a_q);
            qb.push(b_q);
        }
    }
    (qa, qb)
}

fn rotate_anchors(
    ra: &ResonanceRoom3D,
    shared: &[usize],
    rot: &Mat3,
) -> BTreeMap<usize, (Vector, Vector)> {
    let mut map = BTreeMap::new();
    for &w in shared {
        map.insert(
            w,
            (
                mat3x3_mul_vec3(rot, ra.qv(w)),
                mat3x3_mul_vec3(rot, ra.kv(w, false)),
            ),
        );
    }
    map
}

#[test]
fn gate1_learned_room_spatial_assembly_audit_and_geometry() {
    let seeds = [31u64, 57, 101];
    // Sanity check 3x3 SVD reconstruction on a random matrix
    {
        let mut srng = FastRng::new(42);
        let mut c = [[0.0; 3]; 3];
        for i in 0..3 { for j in 0..3 { c[i][j] = srng.next_normal(); } }
        let (u, s, vt) = svd3(&c);
        let mut us = [[0.0; 3]; 3];
        for i in 0..3 { for j in 0..3 { us[i][j] = u[i][j] * s[j]; } }
        assert!(mat_frob(&mat_sub(&mat3x3_mul_mat3x3(&us, &vt), &c)) < 1e-12);
    }

    // --- 1A. Audit A on ideal paired domains: QkRoom3x6 (P#) vs Resonance3D ---
    let room_a_lines = [
        "小明 推 开关 红灯 亮 了",
        "小芳 推 开关 红灯 亮 了",
        "小红 拉 开关 蓝灯 亮 了",
        "小东 按 开关 绿灯 亮 了",
        "小明 关 开关 红灯 灭 了",
        "小红 关 开关 蓝灯 灭 了",
        "小东 关 开关 绿灯 灭 了",
    ];
    let room_b_lines = [
        "小明 推 开关 闹钟 响 了",
        "小红 拉 开关 风扇 转 了",
        "小东 按 开关 门铃 响 了",
        "小明 关 开关 闹钟 停 了",
        "小红 关 开关 风扇 停 了",
        "小东 关 开关 门铃 停 了",
    ];
    // Notice: `小芳` appears in Room A (with `推 开关 -> 红灯 亮 了`, identical role to `小明`),
    // and NEVER appears in Room B! `shared_words` is the exact `A ∩ B` token intersection.
    let shared_words = ["小明", "小红", "小东", "推", "拉", "按", "关", "开关", "了"];
    let compass_3 = ["小明", "推", "关"];

    // 1A-i: Baseline QkRoom3x6 Audit A on the exact same two rooms
    let mut qk_a = QkRoom3x6::new("P#A", 31);
    let cl_a: Vec<Vec<String>> = room_a_lines.iter().map(|l| l.split_whitespace().map(str::to_owned).collect()).collect();
    let cl_b: Vec<Vec<String>> = room_b_lines.iter().map(|l| l.split_whitespace().map(str::to_owned).collect()).collect();
    qk_a.observe_composite_branch(&cl_a);
    qk_a.fit_composite(360);
    let mut qk_b = QkRoom3x6::new("P#B", 57);
    qk_b.observe_composite_branch(&cl_b);
    qk_b.fit_composite(360);
    let qk_sa: Vec<Vector> = shared_words.iter().filter_map(|w| qk_a.key_pos(w)).collect();
    let qk_sb: Vec<Vector> = shared_words.iter().filter_map(|w| qk_b.key_pos(w)).collect();
    let (qk_grade, qk_nc, _) = classify_join(&qk_sa, &qk_sb, 0.35);
    println!(
        "[Gate1A QkRoom3x6 baseline] rankA={} rankB={} shared={} noncol_pairs={qk_nc} grade={qk_grade:?}",
        singular_values_3d(&qk_sa).0,
        singular_values_3d(&qk_sb).0,
        qk_sa.len(),
    );

    // 1A-ii: DynamicResonanceBank auto-grown rooms on ideal multi-domain corpus (like v6b Audit A)
    let multi_lines = [
        "小雀 在 圆池 边", "圆池 踏板 降 了", "小雀 站 圆池 踏板",
        "小燕 在 方池 边", "方池 水面 升 了", "小燕 站 方池 水面",
        "铜钱 放 水盆 沉 了", "铁钉 放 水盆 沉 了", "树叶 放 水盆 浮 了", "泡沫 放 水盆 浮 了",
        "铜钱 放 水桶 沉 了", "树叶 放 水桶 浮 了",
        "小明 推 开关 红灯 亮 了", "小红 拉 开关 蓝灯 亮 了", "小明 关 开关 红灯 灭 了",
        "小明 推 开关 闹钟 响 了", "小红 拉 开关 风扇 转 了", "小明 关 开关 闹钟 停 了",
    ];
    let mut vbm = OpenVocab::default();
    let sm = encode_lines(&mut vbm, &multi_lines);
    let mut bank_m = DynamicResonanceBank::new(vbm.len(), 31, ResonanceConfig { use_swap_neg: true, settle_epochs: 180, forget_tol: 0.25, ..Default::default() });
    bank_m.train(&sm, None);
    let (mut pairs_tot, mut p_pt, mut p_ed, mut p_fc, mut rank3_cnt) = (0, 0, 0, 0, 0);
    let (mut g_fc, mut g_ed, mut g_pt_drift, mut rms_min, mut rms_max) = (0, 0, 0, f64::INFINITY, 0.0_f64);
    for r in 0..bank_m.rooms.len() {
        if singular_values_3d(&bank_m.rooms[r].q).0 == 3 { rank3_cnt += 1; }
        for r2 in (r + 1)..bank_m.rooms.len() {
            let (sh, qa, qb, _, _) = shared_anchor_vecs(&bank_m.rooms[r], &bank_m.rooms[r2], vbm.len());
            if sh.is_empty() { continue; }
            pairs_tot += 1;
            let (grade, nc, so3_res) = classify_join(&qa, &qb, 0.35);
            if let Some((_, rms)) = so3_res {
                rms_min = rms_min.min(rms);
                rms_max = rms_max.max(rms);
            }
            if nc == 0 { p_pt += 1; }
            else if sh.len() >= 3 && nc >= 2 { p_fc += 1; }
            else { p_ed += 1; }
            match grade {
                JoinGrade::Face => g_fc += 1,
                JoinGrade::Edge => g_ed += 1,
                JoinGrade::Point if nc > 0 => g_pt_drift += 1,
                _ => {}
            }
        }
    }
    println!(
        "[Gate1A Resonance3D auto-bank] K={} rank3={rank3_cnt}/{} overlapping_pairs={pairs_tot} \
         noncol=(pt={p_pt}, ed={p_ed}, fc={p_fc}) | rms<=0.35=(fc={g_fc}, ed={g_ed}, drift_to_pt={g_pt_drift}) \
         rms_range=[{:.3},{:.3}]",
        bank_m.rooms.len(), bank_m.rooms.len(),
        if rms_min.is_finite() { rms_min } else { 0.0 },
        rms_max,
    );

    // --- 1B. Unanchored vs Init-Anchored vs Pin-3 vs Pin-All Room B (3 seeds) ---
    //     Room B receives a secret random SO(3) rotation `rot_secret` on its compass anchors
    //     so `kabsch` must genuinely recover the relative transform between local frames.
    println!("=== Gate1B: Unanchored vs Init-Anchored vs Pin-3 vs Pin-All (Room A <-> Room B, 3 seeds) ===");
    for mode in ["unanchored", "init_anchor", "pin_3", "pin_3_init", "pin_all"] {
        let (mut rms_so3_mx, mut rms_o3_mx, mut gram_mx, mut free_rms_mx) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut b_ok, mut b_tot, mut xfer_role_ok, mut xfer_v_ok, mut faces, mut reflect_cnt) = (0, 0, 0, 0, 0, 0);
        let (mut nv_so3, mut nv_id, mut nv_rand, mut nv_zero) = (0, 0, 0, 0);
        let mut s31_missed = Vec::new();
        for &seed in &seeds {
            let mut vb = OpenVocab::default();
            let sa = encode_lines(&mut vb, &room_a_lines);
            let sb = encode_lines(&mut vb, &room_b_lines);
            let ba = train_single_room(vb.len(), &sa, &[], seed, 240, &BTreeMap::new(), false);
            let sh_ids: Vec<usize> = shared_words.iter().filter_map(|w| vb.get(w)).collect();
            let c3_ids: Vec<usize> = compass_3.iter().filter_map(|w| vb.get(w)).collect();
            let free_ids: Vec<usize> = sh_ids.iter().copied().filter(|id| !c3_ids.contains(id)).collect();
            let mut rng = FastRng::new(seed * 997 + 13);
            let rot_secret = rand_so3(&mut rng);
            let (init_map, pin_map) = match mode {
                "unanchored" => (BTreeMap::new(), None),
                "init_anchor" => (rotate_anchors(&ba.rooms[0], &sh_ids, &rot_secret), None),
                "pin_3" => {
                    let m = rotate_anchors(&ba.rooms[0], &c3_ids, &rot_secret);
                    (m.clone(), Some(m))
                }
                "pin_3_init" => (
                    rotate_anchors(&ba.rooms[0], &sh_ids, &rot_secret),
                    Some(rotate_anchors(&ba.rooms[0], &c3_ids, &rot_secret)),
                ),
                _ => {
                    let m = rotate_anchors(&ba.rooms[0], &sh_ids, &rot_secret);
                    (m.clone(), Some(m))
                }
            };
            let bb = train_single_room_pinned(vb.len(), &sb, &[], seed + 1000, 240, &init_map, pin_map.as_ref());
            let (_, qa, qb, _, _) = shared_anchor_vecs(&ba.rooms[0], &bb.rooms[0], vb.len());
            let (grade, _nc, so3_res) = classify_join(&qa, &qb, 0.35);
            if grade == JoinGrade::Face { faces += 1; }
            let (r_all, rms_so3) = so3_res.expect("shared anchors must be non-collinear");
            let r_so3 = if mode == "pin_3" || mode == "pin_3_init" {
                let (q3a, q3b) = anchor_vecs_for(&ba.rooms[0], &bb.rooms[0], &c3_ids);
                let (r3, _, _) = kabsch(&q3a, &q3b, true).expect("3 compass anchors non-collinear");
                assert!(mat_frob(&mat_sub(&r3, &rot_secret)) < 1e-10, "pin_3 must recover secret SO(3)");
                let (qfa, qfb) = anchor_vecs_for(&ba.rooms[0], &bb.rooms[0], &free_ids);
                let mut sq = 0.0;
                for (&va, &vbv) in qfa.iter().zip(&qfb) {
                    let e = norm3(sub3(mat3x3_mul_vec3(&r3, unit3(va)), unit3(vbv)));
                    sq += e * e;
                }
                free_rms_mx = free_rms_mx.max((sq / qfa.len().max(1) as f64).sqrt());
                r3
            } else {
                r_all
            };
            let (r_o3, rms_o3, _) = kabsch(&qa, &qb, false).unwrap();
            if det3(&r_o3) < 0.0 { reflect_cnt += 1; }
            rms_so3_mx = rms_so3_mx.max(rms_so3);
            rms_o3_mx = rms_o3_mx.max(rms_o3);
            gram_mx = gram_mx.max(gram_max_diff(&qa, &qb));

            // Check Room B's own factual discrimination (6 positive vs rival outcomes)
            for (ok_s, bd_s, tag) in [
                (["小明", "推", "开关", "闹钟", "响", "了"], ["小明", "推", "开关", "闹钟", "停", "了"], "闹钟响/停"),
                (["小明", "推", "开关", "闹钟", "响", "了"], ["小明", "推", "开关", "风扇", "转", "了"], "闹钟/风扇"),
                (["小红", "拉", "开关", "风扇", "转", "了"], ["小红", "拉", "开关", "风扇", "停", "了"], "风扇转/停"),
                (["小红", "拉", "开关", "风扇", "转", "了"], ["小红", "拉", "开关", "门铃", "响", "了"], "风扇/门铃"),
                (["小东", "按", "开关", "门铃", "响", "了"], ["小东", "按", "开关", "门铃", "停", "了"], "门铃响/停"),
                (["小明", "关", "开关", "闹钟", "停", "了"], ["小明", "关", "开关", "闹钟", "响", "了"], "关停/响"),
            ] {
                b_tot += 1;
                if bb.energy(&vb.encode_existing(&ok_s), false, false).0
                    > bb.energy(&vb.encode_existing(&bd_s), false, false).0 + 1e-4
                {
                    b_ok += 1;
                } else if seed == 31 {
                    s31_missed.push(tag);
                }
            }

            // Zero-cooccurrence cross-room transfer: map `小芳` (ONLY in Room A) into Room B
            let id_fang = vb.get("小芳").unwrap();
            let q_fang_a = ba.rooms[0].qv(id_fang);
            let k_fang_a = ba.rooms[0].kv(id_fang, false);
            let q_fang_b = mat3x3_mul_vec3(&r_so3, q_fang_a);
            let c_ming = cos3(q_fang_b, bb.rooms[0].qv(vb.get("小明").unwrap()));
            let c_hong = cos3(q_fang_b, bb.rooms[0].qv(vb.get("小红").unwrap()));
            let c_dong = cos3(q_fang_b, bb.rooms[0].qv(vb.get("小东").unwrap()));
            if c_ming > c_hong && c_ming > c_dong { xfer_role_ok += 1; }

            let cfg = bb.cfg;
            let eval_with = |q_mapped: Vector, k_mapped: Vector, keep_verb: bool| -> bool {
                let mut bb_tmp = bb.rooms[0].clone();
                bb_tmp.q[id_fang] = q_mapped;
                bb_tmp.k[id_fang] = k_mapped;
                let score = |toks: &[&str]| -> f64 {
                    let ids = vb.encode_existing(toks);
                    bb_tmp.forward_two_round(&ids, &vec![1.0; ids.len()], &cfg, false).h1.iter().sum()
                };
                if keep_verb {
                    let ea = score(&["小芳", "推", "开关", "闹钟", "响", "了"]);
                    let ef = score(&["小芳", "推", "开关", "风扇", "转", "了"]);
                    let eb = score(&["小芳", "推", "开关", "门铃", "响", "了"]);
                    ea > ef + 1e-4 && ea > eb + 1e-4
                } else {
                    // Strict control: verb `推` omitted so ONLY `小芳` distinguishes `闹钟`!
                    let ea = score(&["小芳", "开关", "闹钟", "响", "了"]);
                    let ef = score(&["小芳", "开关", "风扇", "转", "了"]);
                    let eb = score(&["小芳", "开关", "门铃", "响", "了"]);
                    ea > ef + 1e-4 && ea > eb + 1e-4
                }
            };
            let k_fang_b = mat3x3_mul_vec3(&r_so3, k_fang_a);
            if eval_with(q_fang_b, k_fang_b, true) { xfer_v_ok += 1; }
            if eval_with(q_fang_b, k_fang_b, false) { nv_so3 += 1; }
            if eval_with(q_fang_a, k_fang_a, false) { nv_id += 1; }
            let r_rand = rand_so3(&mut rng);
            if eval_with(mat3x3_mul_vec3(&r_rand, q_fang_a), mat3x3_mul_vec3(&r_rand, k_fang_a), false) { nv_rand += 1; }
            if eval_with([0.0; 3], [0.0; 3], false) { nv_zero += 1; }

            if mode == "pin_all" {
                let err_r = mat_frob(&mat_sub(&r_so3, &rot_secret));
                assert!(err_r < 1e-10, "pin_all must recover secret SO(3), err={err_r}");
            }
        }
        let free_str = if mode == "pin_3" || mode == "pin_3_init" { format!(" free6_rms_max={free_rms_mx:.4}") } else { String::new() };
        println!(
            "  {mode:<11} Face={faces}/3 rms_so3_max={rms_so3_mx:.4} rms_o3_max={rms_o3_mx:.4}(det-={reflect_cnt}/3) \
             gram_max={gram_mx:.4}{free_str} | roomB={b_ok}/{b_tot} s31_miss={s31_missed:?} | \
             role={xfer_role_ok}/3 verb={xfer_v_ok}/3 no_verb(so3={nv_so3},id={nv_id},rand={nv_rand},zero={nv_zero})/3",
        );
    }

    // --- 1C. Point-connection refusal (single shared anchor `苹果`) & Reference-frame equivariance ---
    let mut vbp = OpenVocab::default();
    let s_fruit = encode_lines(&mut vbp, &[
        "苹果 很 甜 的", "橘子 很 甜 的", "梨子 很 脆 的", "香蕉 很 甜 的",
    ]);
    let s_tech = encode_lines(&mut vbp, &[
        "苹果 手机 贵 了", "华为 手机 贵 了", "小米 电脑 贵 了", "苹果 电脑 贵 了",
    ]);
    let bf = train_single_room(vbp.len(), &s_fruit, &[], 31, 200, &BTreeMap::new(), false);
    let bt = train_single_room(vbp.len(), &s_tech, &[], 57, 200, &BTreeMap::new(), false);
    let (sh_ft, qf, qt, _, _) = shared_anchor_vecs(&bf.rooms[0], &bt.rooms[0], vbp.len());
    assert_eq!(sh_ft.len(), 1, "only `苹果` is shared between fruit and tech rooms");
    let (pt_grade, pt_nc, pt_rot) = classify_join(&qf, &qt, 0.35);
    assert_eq!(pt_grade, JoinGrade::Point);
    assert_eq!(pt_nc, 0);
    assert!(pt_rot.is_none(), "single shared anchor must NOT produce a fused SO(3) rotation");
    println!("[Gate1C point-refusal] fruit<->tech shared=1 (`苹果`) -> grade={pt_grade:?}, fused=false (ok)");

    // Reference-frame equivariance: relabel assembled cluster relative to root r1, then root r2
    let mut rng = FastRng::new(2026);
    let r_ref1 = rand_so3(&mut rng);
    let r_ref2 = rand_so3(&mut rng);
    let mut max_inv_err = 0.0_f64;
    for i in 0..vbp.len() {
        let qi = bf.rooms[0].qv(i);
        for j in 0..vbp.len() {
            let qj = bf.rooms[0].qv(j);
            let kj = bf.rooms[0].kv(j, false);
            let d1 = dot3(mat3x3_mul_vec3(&r_ref1, qi), mat3x3_mul_vec3(&r_ref1, kj));
            let d2 = dot3(mat3x3_mul_vec3(&r_ref2, qi), mat3x3_mul_vec3(&r_ref2, kj));
            let dist1 = norm3(sub3(mat3x3_mul_vec3(&r_ref1, qi), mat3x3_mul_vec3(&r_ref1, qj)));
            let dist2 = norm3(sub3(mat3x3_mul_vec3(&r_ref2, qi), mat3x3_mul_vec3(&r_ref2, qj)));
            max_inv_err = max_inv_err.max((d1 - d2).abs()).max((dist1 - dist2).abs());
        }
    }
    // Also verify full 2-round `Resonance3D` forward equivariance under global SO(3) rotation.
    let mut bf_rot = bf.rooms[0].clone();
    for w in 0..vbp.len() {
        bf_rot.q[w] = mat3x3_mul_vec3(&r_ref1, bf_rot.q[w]);
        bf_rot.k[w] = mat3x3_mul_vec3(&r_ref1, bf_rot.k[w]);
    }
    let c_orig = bf.rooms[0].forward_two_round(&s_fruit[0], &[1.0; 4], &bf.cfg, false);
    let c_rot = bf_rot.forward_two_round(&s_fruit[0], &[1.0; 4], &bf.cfg, false);
    let mut fwd_err = 0.0_f64;
    for j in 0..4 {
        fwd_err = fwd_err.max((c_orig.s1[j] - c_rot.s1[j]).abs()).max((c_orig.s2[j] - c_rot.s2[j]).abs());
    }
    assert!(max_inv_err < 1e-12 && fwd_err < 1e-12, "relative quantities must be root-frame invariant");
    println!("[Gate1C equivariance] root-frame switch max_err={max_inv_err:.2e} fwd2_err={fwd_err:.2e} (ok)");

    // --- 1D. V-conflict polarity conservation, independent-alignment trap, signed 4-cycles, Yin-Yang ---
    let mut vbc = OpenVocab::default();
    let s_pol = encode_lines(&mut vbc, &[
        "小明 很 开心 笑 了", "小红 很 开心 笑 了", "小东 很 喜欢 留 了",
        "小明 不 开心 哭 了", "小红 不 开心 哭 了", "小东 不 喜欢 走 了",
    ]);
    let bpol = train_single_room(vbc.len(), &s_pol, &[], 31, 240, &BTreeMap::new(), false);
    let q_hen = bpol.rooms[0].qv(vbc.get("很").unwrap());
    let q_bu = bpol.rooms[0].qv(vbc.get("不").unwrap());
    let k_xiao = bpol.rooms[0].kv(vbc.get("笑").unwrap(), false);
    let k_ku = bpol.rooms[0].kv(vbc.get("哭").unwrap(), false);
    let u_pos = unit3(q_hen);
    let u_neg = unit3(q_bu);
    let raw_cos = dot3(u_pos, u_neg);
    let cos_k_pol = cos3(bpol.rooms[0].kv(vbc.get("很").unwrap(), false), bpol.rooms[0].kv(vbc.get("不").unwrap(), false));
    let cos_k_out = cos3(k_xiao, k_ku);
    let cos_diff_align = cos3(sub3(q_hen, q_bu), sub3(k_xiao, k_ku));
    let pol_e_ok = bpol.energy(&vbc.encode_existing(&["小明", "很", "开心", "笑", "了"]), false, false).0
        > bpol.energy(&vbc.encode_existing(&["小明", "不", "开心", "笑", "了"]), false, false).0;
    let r_common = rand_so3(&mut rng);
    let common_cos = dot3(mat3x3_mul_vec3(&r_common, u_pos), mat3x3_mul_vec3(&r_common, u_neg));
    assert!((raw_cos - common_cos).abs() < 1e-12, "common SO(3) must conserve polarity");
    // Independent-alignment trap: aligning each pole separately to +X destroys `-1` -> `+1`!
    let r_ind_a = align_so3_single(u_pos, [1.0, 0.0, 0.0]);
    let r_ind_b = align_so3_single(u_neg, [1.0, 0.0, 0.0]);
    let trap_cos = dot3(mat3x3_mul_vec3(&r_ind_a, u_pos), mat3x3_mul_vec3(&r_ind_b, u_neg));
    assert!(trap_cos > 0.999 && (trap_cos - raw_cos).abs() > 0.5, "trap must be detectable");

    // Exhaustive 16-sign 4-cycle check (exact M2 parity) + scoped port split
    let (mut feas, mut caught) = (0, 0);
    for mask in 0u8..16 {
        let s = |k: u8| if (mask >> k) & 1 == 0 { 1i8 } else { -1i8 };
        let edges = [(0, 1, s(0)), (1, 3, s(1)), (0, 2, s(2)), (2, 3, s(3))];
        let ok = signed_consistent(&edges);
        let prod = s(0) * s(1) * s(2) * s(3);
        assert_eq!(ok, prod == 1);
        if ok { feas += 1; } else { caught += 1; }
    }
    assert_eq!((feas, caught), (8, 8));
    assert!(signed_consistent(&[(0, 1, 1), (1, 3, 1), (0, 2, 1), (2, 4, -1)])); // split D into ports 3 & 4

    // M3 Yin-Yang decomposition on real learned rooms under 3 honest regimes:
    //   1) `sep_no_contrast`: separate `+` and `-` rooms, zero mutual contrast
    //   2) `joint_room`: single room trained on both `+` and `-` (in-room negative contrast)
    //   3) `pv_contra`: separate `-` room inheriting shared compass + repelling `+` sentences as `PV#`
    let mut vby = OpenVocab::default();
    let sy_pos = encode_lines(&mut vby, &[
        "小明 很 开心 笑", "小红 很 开心 笑", "小东 很 喜欢 留", "小兰 很 喜欢 留",
        "小芳 很 勇敢 进", "小刚 很 勇敢 进",
    ]);
    let sy_neg = encode_lines(&mut vby, &[
        "小明 不 开心 哭", "小红 不 开心 哭", "小东 不 喜欢 走", "小兰 不 喜欢 走",
        "小芳 不 勇敢 退", "小刚 不 勇敢 退",
    ]);
    let mut sy_both = sy_pos.clone();
    sy_both.extend(sy_neg.iter().cloned());
    let by_p = train_single_room(vby.len(), &sy_pos, &[], 31, 240, &BTreeMap::new(), false);
    let y_shared: Vec<usize> = ["小明", "小红", "小东", "小兰", "小芳", "小刚", "开心", "喜欢", "勇敢"]
        .iter().filter_map(|w| vby.get(w)).collect();
    let y_rot = rand_so3(&mut rng);
    let by_n = train_single_room(vby.len(), &sy_neg, &[], 99, 240, &rotate_anchors(&by_p.rooms[0], &y_shared, &y_rot), true);
    let by_joint = train_single_room(vby.len(), &sy_both, &[], 31, 240, &BTreeMap::new(), false);
    let sy_contra = encode_lines(&mut vby, &[
        "小明 不 开心 笑", "小红 不 开心 笑", "小东 不 喜欢 留", "小兰 不 喜欢 留",
        "小芳 不 勇敢 进", "小刚 不 勇敢 进",
    ]);
    let mut y_contra_pin = y_shared.clone();
    y_contra_pin.extend(["很", "笑", "留", "进"].iter().filter_map(|w| vby.get(w)));
    let by_nc = train_single_room(vby.len(), &sy_neg, &sy_contra, 99, 240, &rotate_anchors(&by_p.rooms[0], &y_contra_pin, &y_rot), true);
    let r_n2p = mat3x3_transpose(&y_rot);
    let paired_words = [
        ("小明", "小明"), ("小红", "小红"), ("开心", "开心"), ("喜欢", "喜欢"), ("勇敢", "勇敢"),
        ("很", "不"), ("笑", "哭"), ("留", "走"), ("进", "退"),
    ];
    let run_yy = |label: &str, rp: &ResonanceRoom3D, rn: &ResonanceRoom3D, rot_n2p: &Mat3| {
        let xs: Vec<Vector> = paired_words.iter().map(|&(a, _)| rp.qv(vby.get(a).unwrap())).collect();
        let ys: Vec<Vector> = paired_words.iter().map(|&(_, b)| mat3x3_mul_vec3(rot_n2p, rn.qv(vby.get(b).unwrap()))).collect();
        if let Some((mirror, _polar, p_com, p_opp)) = estimate_involution(&xs, &ys) {
            let mut c = [[0.0; 3]; 3];
            for (&xi, &yi) in xs.iter().zip(&ys) {
                let (ux, uy) = (unit3(xi), unit3(yi));
                for i in 0..3 { for j in 0..3 { c[i][j] += uy[i] * ux[j]; } }
            }
            let (ev, _) = sym_eig3(&mat_scale(&mat_add(&c, &mat3x3_transpose(&c)), 0.5));
            let inv_err = mat_frob(&mat_sub(&mat3x3_mul_mat3x3(&mirror, &mirror), &EYE3));
            let orth_err = mat_frob(&mat_sub(&mat_add(&p_com, &p_opp), &EYE3));
            assert!(inv_err < 1e-10 && orth_err < 1e-10);
            let tr_opp = p_opp[0][0] + p_opp[1][1] + p_opp[2][2];
            let com_min = (0..5).map(|i| norm3(mat3x3_mul_vec3(&p_com, xs[i]))).fold(f64::INFINITY, f64::min);
            let opp_max = (0..5).map(|i| norm3(mat3x3_mul_vec3(&p_opp, xs[i]))).fold(0.0_f64, f64::max);
            let opp_c_min = (5..9).map(|i| cos3(xs[i], ys[i])).fold(f64::INFINITY, f64::min);
            let opp_c_max = (5..9).map(|i| cos3(xs[i], ys[i])).fold(f64::NEG_INFINITY, f64::max);
            format!("{label}: tr(P_opp)={tr_opp:.0} eig=[{:+.2},{:+.2},{:+.2}] inv_err={inv_err:.1e} sh_com_min={com_min:.2} sh_opp_max={opp_max:.2} opp_cos=[{opp_c_min:+.2},{opp_c_max:+.2}]", ev[0], ev[1], ev[2])
        } else {
            format!("{label}: rank<3")
        }
    };
    println!(
        "[Gate1D V-conflict] cos_q(很,不)={raw_cos:+.3} cos_k(很,不)={cos_k_pol:+.3} cos_k(笑,哭)={cos_k_out:+.3} \
         cos(q很-q不,k笑-k哭)={cos_diff_align:+.3} pol_e_ok={pol_e_ok} common_SO3={common_cos:+.3} \
         indep_trap={trap_cos:+.3}(caught) 4-cycle=({feas},{caught})"
    );
    println!("[Gate1D Yin-Yang] {}", run_yy("sep_no_contrast", &by_p.rooms[0], &by_n.rooms[0], &r_n2p));
    println!("[Gate1D Yin-Yang] {}", run_yy("joint_room", &by_joint.rooms[0], &by_joint.rooms[0], &EYE3));
    println!("[Gate1D Yin-Yang] {}", run_yy("pv_contra", &by_p.rooms[0], &by_nc.rooms[0], &r_n2p));
}

// ============================================================================
// Gate 2: Relative Constraint Equation System `Phi_gamma` from real learned rooms
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct GuardReport {
    name: &'static str,
    value: i64, // quantized to 1e-6 for deterministic inspection
    ok: bool,
}

/// Condensed relative constraint equation system `Phi_gamma` (`SESSION_20261215 §5.3`).
/// Stores equation residual + individual inspectable guards (never only a summed scalar).
#[derive(Clone)]
struct RelativeEquation {
    /// Structural equivalence class key (NO room IDs, NO raw entity IDs!).
    /// `(role_pattern_len, polarity_sign, active_core_mask, dir_sign_vec)`
    eq_class: (usize, i8, Vec<bool>, Vec<i8>),
    /// Schur-complement operators `(W_1, W_2)` eliminating intermediate line depths `t_1, t_2`,
    /// indexed by root ID (`(root_id, W_root)`), plus symmetric 3x3 info matrix `H`.
    ports: Vec<(usize, Mat3)>,
    info_h: Mat3,
    /// Required live supporting block IDs (for local revocation).
    required_blocks: Vec<usize>,
    /// Required distinct evidence source occurrences (prevents double-counting same source).
    min_distinct_sources: usize,
    /// Learned minimum directed resonance margin from the originating room.
    theta_act: f64,
}

#[derive(Clone)]
struct BranchWitness {
    root: usize,
    source_id: usize,
    block_id: usize,
    /// Alignment from intermediate room -> target frame D.
    end_rot: Mat3,
    /// Free local line direction (unit 3D, derived from a learned room token vector).
    direction: Vector,
    /// Local orthogonal measurement `p_i`.
    point: Vector,
    /// Observed scoped polarity sign (`+1` agrees, `-1` V-conflict, `0` unknown).
    polarity_sign: i8,
    /// Relative position pair `(pos_start, pos_end)` inside the input utterance.
    rel_order: (usize, usize),
    /// Learned resonance activation score `s_end` inside the originating room.
    activation: f64,
}

struct EvalResult {
    accepted: bool,
    k_hat: Option<Vector>,
    per_root_msg: BTreeMap<usize, Vector>,
    energy_relu2: f64,
    guards: Vec<GuardReport>,
}

/// Compile root-separated Schur-complement operators `(W_r, H)` (exact port of M2 `compile_ports`).
fn compile_schur(witnesses: &[BranchWitness]) -> Option<(Vec<(usize, Mat3)>, Mat3)> {
    let mut blocks: Vec<(usize, Mat3, Mat3)> = Vec::new();
    let mut h = [[0.0; 3]; 3];
    for w in witnesses {
        let d = unit3(w.direction);
        let q_proj = mat_sub(&EYE3, &outer3(d, d));
        let b = mat3x3_mul_mat3x3(&w.end_rot, &q_proj);
        let h_i = mat3x3_mul_mat3x3(&b, &mat3x3_transpose(&w.end_rot));
        h = mat_add(&h, &h_i);
        blocks.push((w.root, b, w.end_rot));
    }
    let h_inv = inv3x3(&h)?;
    let (evals, _) = sym_eig3(&h);
    if evals[0] <= 1e-9 {
        return None;
    }
    let ports = blocks
        .into_iter()
        .map(|(r, b, _)| (r, mat3x3_mul_mat3x3(&h_inv, &b)))
        .collect();
    Some((ports, h))
}

/// Full expanded solve `k - t_i (end_i d_i) = end_i p_i` (via normal equations over `(k, t_1, t_2)`).
/// Used strictly as oracle to prove exact capacity conservation of `compile_schur`.
fn solve_expanded_oracle(w1: &BranchWitness, w2: &BranchWitness) -> Option<Vector> {
    let d1 = mat3x3_mul_vec3(&w1.end_rot, unit3(w1.direction));
    let d2 = mat3x3_mul_vec3(&w2.end_rot, unit3(w2.direction));
    let p1 = mat3x3_mul_vec3(&w1.end_rot, w1.point);
    let p2 = mat3x3_mul_vec3(&w2.end_rot, w2.point);
    // 5x5 normal equations A^T A x = A^T b where A = [[I, -d1, 0], [I, 0, -d2]], x = [k; t1; t2]
    let mut m = [[0.0_f64; 6]; 5];
    for i in 0..3 {
        m[i][i] = 2.0;
        m[i][3] = -d1[i];
        m[3][i] = -d1[i];
        m[i][4] = -d2[i];
        m[4][i] = -d2[i];
        m[i][5] = p1[i] + p2[i];
    }
    m[3][3] = dot3(d1, d1);
    m[3][5] = -dot3(d1, p1);
    m[4][4] = dot3(d2, d2);
    m[4][5] = -dot3(d2, p2);
    // Gaussian elimination with partial pivoting
    for col_i in 0..5 {
        let piv = (col_i..5).max_by(|&a, &b| m[a][col_i].abs().total_cmp(&m[b][col_i].abs()))?;
        if m[piv][col_i].abs() < 1e-12 {
            return None;
        }
        m.swap(col_i, piv);
        let div = m[col_i][col_i];
        for j in col_i..6 { m[col_i][j] /= div; }
        for r in 0..5 {
            if r == col_i { continue; }
            let f = m[r][col_i];
            for j in col_i..6 { m[r][j] -= f * m[col_i][j]; }
        }
    }
    Some([m[0][5], m[1][5], m[2][5]])
}

impl RelativeEquation {
    fn evaluate(
        &self,
        witnesses: &[BranchWitness],
        live_blocks: &BTreeSet<usize>,
        expected_polarity: i8,
        line_tol: f64,
    ) -> EvalResult {
        let mut guards = Vec::new();
        let mut penalty = 0.0;
        let mut push_g = |name: &'static str, g: f64| {
            let ok = g >= 0.0;
            if !ok {
                penalty += relu2(-g);
            }
            guards.push(GuardReport { name, value: (g * 1e6).round() as i64, ok });
        };

        // g4: block liveness (local revocation) & distinct sources
        for &bid in &self.required_blocks {
            push_g("g4_block_live", if live_blocks.contains(&bid) { 1.0 } else { -1.0 });
        }
        let live_w: Vec<&BranchWitness> = witnesses.iter().filter(|w| live_blocks.contains(&w.block_id)).collect();
        let distinct_src: BTreeSet<usize> = live_w.iter().map(|w| w.source_id).collect();
        push_g(
            "g4_distinct_sources",
            (distinct_src.len() as f64) - (self.min_distinct_sources as f64),
        );

        // g1 (relative order), g2 (ReLU² activation), g3 (PV# polarity)
        for w in &live_w {
            let g1 = (w.rel_order.1 as f64) - (w.rel_order.0 as f64) - 1.0;
            push_g("g1_rel_order", g1);
            let g2 = w.activation - self.theta_act;
            push_g("g2_relu2_active", g2);
            let g3 = if w.polarity_sign == 0 {
                -0.5
            } else {
                (w.polarity_sign * expected_polarity) as f64
            };
            push_g("g3_pv_polarity", g3);
        }

        // Compute Schur-complement `k_hat` and per-root messages (order-independent over witnesses!)
        let mut k_hat = [0.0; 3];
        let mut per_root = BTreeMap::new();
        let mut all_ports_present = true;
        for &(root, ref w_mat) in &self.ports {
            if let Some(bw) = live_w.iter().find(|bw| bw.root == root) {
                let msg = mat3x3_mul_vec3(w_mat, bw.point);
                k_hat = add3(k_hat, msg);
                per_root.insert(root, msg);
            } else {
                all_ports_present = false;
            }
        }
        let mut f_sq = 0.0;
        if all_ports_present {
            for w in &live_w {
                let d_d = mat3x3_mul_vec3(&w.end_rot, unit3(w.direction));
                let p_d = mat3x3_mul_vec3(&w.end_rot, w.point);
                let line_err = norm3(cross3(d_d, sub3(k_hat, p_d)));
                let excess = (line_err - line_tol).max(0.0);
                f_sq += excess * excess;
            }
        } else {
            f_sq = 1.0;
        }
        let energy = f_sq + penalty;
        let accepted = all_ports_present && f_sq == 0.0 && guards.iter().all(|g| g.ok);
        if accepted {
            EvalResult { accepted: true, k_hat: Some(k_hat), per_root_msg: per_root, energy_relu2: energy, guards }
        } else {
            // Reopen surviving valid witnesses individually (original projected messages preserved).
            let mut survivors = BTreeMap::new();
            for w in &live_w {
                let ok_w = w.rel_order.1 > w.rel_order.0
                    && w.activation >= self.theta_act
                    && w.polarity_sign == expected_polarity;
                if ok_w {
                    survivors.insert(w.root, mat3x3_mul_vec3(&w.end_rot, w.point));
                }
            }
            EvalResult { accepted: false, k_hat: None, per_root_msg: survivors, energy_relu2: energy, guards }
        }
    }

    fn weakest_direction(&self) -> (f64, Vector) {
        let (evals, vecs) = sym_eig3(&self.info_h);
        (evals[0], col(&vecs, 0))
    }
}

/// Extract an entity-stripped, room-ID-stripped relative `Phi_gamma` signature from a learned room
/// using ONLY relative directed order, LOO-active core positions, and (optional) polarity sign.
fn extract_branch_class(
    bank: &DynamicResonanceBank,
    ids: &[usize],
    polarity: i8,
    include_pv_guard: bool,
) -> (usize, i8, Vec<bool>, Vec<i8>) {
    let n = ids.len();
    let (_, delta) = bank.leave_one_out(ids, false, false);
    let imp: Vec<f64> = (0..n).map(|i| delta[i].iter().sum::<f64>()).collect();
    let max_imp = imp.iter().copied().fold(0.0_f64, f64::max).max(1e-9);
    // Relative core mask (zero averaging: compared against sharp max, `AGENTS.md §1`).
    let core: Vec<bool> = imp.iter().map(|&v| v >= 0.10 * max_imp).collect();
    // Directed asymmetry signs between consecutive positions inside the winning room.
    let best_r = (0..bank.rooms.len())
        .max_by(|&a, &b| {
            let ea: f64 = bank.rooms[a].forward_two_round(ids, &vec![1.0; n], &bank.cfg, false).h1.iter().sum();
            let eb: f64 = bank.rooms[b].forward_two_round(ids, &vec![1.0; n], &bank.cfg, false).h1.iter().sum();
            ea.total_cmp(&eb)
        })
        .unwrap_or(0);
    let rm = &bank.rooms[best_r];
    let mut dir_signs = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        let d = dot3(rm.qv(ids[i]), rm.kv(ids[i + 1], false))
            - dot3(rm.qv(ids[i + 1]), rm.kv(ids[i], false));
        dir_signs.push(if d > 0.0 { 1 } else { -1 });
    }
    let pol = if include_pv_guard { polarity } else { 0 };
    (n, pol, core, dir_signs)
}

#[test]
fn gate2_relative_equation_system_from_learned_rooms() {
    // --- 2A. 4-room learned diamond: Schur-complement exactness, inspectable guards,
    //         local revocation, and "same error via two paths" weakest-direction check ---
    let mut vb = OpenVocab::default();
    let s_a = encode_lines(&mut vb, &[
        "圆池 锚甲 锚乙 锚丙 在",
        "方池 锚甲 锚乙 锚丙 在",
        "圆池 踏板 锚甲 降",
        "方池 水面 锚乙 升",
    ]);
    let s_b = encode_lines(&mut vb, &[
        "锚甲 锚乙 锚丙 小雀 站",
        "锚甲 锚乙 踏板 降 线甲",
    ]);
    let s_c = encode_lines(&mut vb, &[
        "锚甲 锚乙 锚丙 鸟嘴 近",
        "锚甲 锚丙 水面 升 线乙",
    ]);
    let s_d = encode_lines(&mut vb, &[
        "锚甲 锚乙 锚丙 接触 成",
        "锚乙 锚丙 线甲 线乙 接触",
    ]);
    let anchors: Vec<usize> = ["锚甲", "锚乙", "锚丙"].iter().filter_map(|w| vb.get(w)).collect();
    let ba = train_single_room(vb.len(), &s_a, &[], 31, 220, &BTreeMap::new(), false);
    let mut rng = FastRng::new(777);
    let r_ab = rand_so3(&mut rng);
    let r_ac = rand_so3(&mut rng);
    let r_ad = rand_so3(&mut rng);
    let bb = train_single_room(vb.len(), &s_b, &[], 57, 220, &rotate_anchors(&ba.rooms[0], &anchors, &r_ab), true);
    let bc = train_single_room(vb.len(), &s_c, &[], 101, 220, &rotate_anchors(&ba.rooms[0], &anchors, &r_ac), true);
    let bd = train_single_room(vb.len(), &s_d, &[], 131, 220, &rotate_anchors(&ba.rooms[0], &anchors, &r_ad), true);

    // Recover relative assembly transforms purely from the declared interface anchors `mathcal{B}`
    // (no secret `r_*` given). Also measure unpinned shared-word RMS honestly.
    let (qa_b, qb_a) = anchor_vecs_for(&ba.rooms[0], &bb.rooms[0], &anchors);
    let (qa_c, qc_a) = anchor_vecs_for(&ba.rooms[0], &bc.rooms[0], &anchors);
    let (qb_d, qd_b) = anchor_vecs_for(&bb.rooms[0], &bd.rooms[0], &anchors);
    let (qc_d, qd_c) = anchor_vecs_for(&bc.rooms[0], &bd.rooms[0], &anchors);
    let (m_ab, rms_ab, _) = kabsch(&qa_b, &qb_a, true).unwrap();
    let (m_ac, rms_ac, _) = kabsch(&qa_c, &qc_a, true).unwrap();
    let (m_bd, rms_bd, _) = kabsch(&qb_d, &qd_b, true).unwrap();
    let (m_cd, rms_cd, _) = kabsch(&qc_d, &qd_c, true).unwrap();
    let loop_err = mat_frob(&mat_sub(&mat3x3_mul_mat3x3(&m_bd, &m_ab), &mat3x3_mul_mat3x3(&m_cd, &m_ac)));
    assert!(loop_err < 1e-10, "assembled 4-room diamond loop error={loop_err}");
    let free_edge_err = |ra: &ResonanceRoom3D, rb: &ResonanceRoom3D, rot: &Mat3, ws: &[&str]| -> f64 {
        ws.iter().map(|w| {
            let id = vb.get(w).unwrap();
            norm3(sub3(mat3x3_mul_vec3(rot, unit3(ra.qv(id))), unit3(rb.qv(id))))
        }).fold(0.0_f64, f64::max)
    };
    let u_ab = free_edge_err(&ba.rooms[0], &bb.rooms[0], &m_ab, &["踏板", "降"]);
    let u_ac = free_edge_err(&ba.rooms[0], &bc.rooms[0], &m_ac, &["水面", "升"]);
    let u_bd = free_edge_err(&bb.rooms[0], &bd.rooms[0], &m_bd, &["线甲"]);
    let u_cd = free_edge_err(&bc.rooms[0], &bd.rooms[0], &m_cd, &["线乙"]);

    // Use REAL learned token vectors `线甲` (in B), `线乙` (in C), and `接触` (in D) as truth & line dirs.
    let d1_local = unit3(bb.rooms[0].qv(vb.get("线甲").unwrap()));
    let d2_local = unit3(bc.rooms[0].qv(vb.get("线乙").unwrap()));
    let truth_d = unit3(bd.rooms[0].qv(vb.get("接触").unwrap()));
    let d1_in_d = mat3x3_mul_vec3(&m_bd, d1_local);
    let d2_in_d = mat3x3_mul_vec3(&m_cd, d2_local);
    let line_angle_deg = dot3(d1_in_d, d2_in_d).clamp(-1.0, 1.0).acos().to_degrees();
    let p1_local = mat3x3_mul_vec3(&mat3x3_transpose(&m_bd), sub3(truth_d, scale3(d1_in_d, dot3(d1_in_d, truth_d))));
    let p2_local = mat3x3_mul_vec3(&mat3x3_transpose(&m_cd), sub3(truth_d, scale3(d2_in_d, dot3(d2_in_d, truth_d))));

    // Real learned activations inside Room B and Room C
    let q_b_ids = vb.encode_existing(&["锚甲", "锚乙", "踏板", "降", "线甲"]);
    let q_c_ids = vb.encode_existing(&["锚甲", "锚丙", "水面", "升", "线乙"]);
    let act_b = bb.rooms[0].forward_two_round(&q_b_ids, &vec![1.0; 5], &bb.cfg, false).s1[4];
    let act_c = bc.rooms[0].forward_two_round(&q_c_ids, &vec![1.0; 5], &bc.cfg, false).s1[4];

    let w1 = BranchWitness {
        root: 0, source_id: 10, block_id: 1, end_rot: m_bd,
        direction: d1_local, point: p1_local, polarity_sign: 1, rel_order: (0, 2), activation: act_b,
    };
    let w2 = BranchWitness {
        root: 9, source_id: 20, block_id: 2, end_rot: m_cd,
        direction: d2_local, point: p2_local, polarity_sign: 1, rel_order: (1, 3), activation: act_c,
    };
    let (ports, info_h) = compile_schur(&[w1.clone(), w2.clone()]).expect("learned line dirs must span rank 3 H");
    let oracle = solve_expanded_oracle(&w1, &w2).unwrap();
    let phi = RelativeEquation {
        eq_class: (5, 1, vec![true; 5], vec![1; 4]),
        ports,
        info_h,
        required_blocks: vec![1, 2],
        min_distinct_sources: 2,
        theta_act: ba.cfg.theta,
    };
    let all_live: BTreeSet<usize> = [1, 2].into_iter().collect();

    // Reversed witness order must produce bit-close identical result & match expanded oracle!
    let res = phi.evaluate(&[w2.clone(), w1.clone()], &all_live, 1, 1e-8);
    assert!(res.accepted && res.energy_relu2 == 0.0, "guards={:?} e={}", res.guards, res.energy_relu2);
    let k_hat = res.k_hat.unwrap();
    let schur_gap = norm3(sub3(k_hat, oracle));
    let truth_gap = norm3(sub3(k_hat, truth_d));
    assert!(schur_gap < 1e-10 && truth_gap < 1e-10);
    assert_eq!(res.per_root_msg.len(), 2);
    let (lam_min, v_min) = phi.weakest_direction();
    assert!((norm3(v_min) - 1.0).abs() < 1e-12);

    // Individual inspectable guard failures:
    let mut w_rev = w1.clone(); w_rev.rel_order = (2, 0); // g1 reversed order
    let r_rev = phi.evaluate(&[w_rev, w2.clone()], &all_live, 1, 1e-8);
    assert!(!r_rev.accepted && r_rev.energy_relu2 > 0.0);
    assert!(r_rev.guards.iter().any(|g| g.name == "g1_rel_order" && !g.ok));

    let mut w_off = w1.clone(); w_off.activation = 0.0; // g2 inactive
    let r_off = phi.evaluate(&[w_off, w2.clone()], &all_live, 1, 1e-8);
    assert!(!r_off.accepted && r_off.guards.iter().any(|g| g.name == "g2_relu2_active" && !g.ok));

    let mut w_v = w1.clone(); w_v.polarity_sign = -1; // g3 PV# conflict
    let r_v = phi.evaluate(&[w_v, w2.clone()], &all_live, 1, 1e-8);
    assert!(!r_v.accepted && r_v.guards.iter().any(|g| g.name == "g3_pv_polarity" && !g.ok));
    // Surviving branch `w2` keeps its original projected message untouched!
    assert!(norm3(sub3(r_v.per_root_msg[&9], mat3x3_mul_vec3(&m_cd, p2_local))) < 1e-12);

    // Same-source double-count rejected by g4_distinct_sources
    let mut w_dup = w1.clone(); w_dup.source_id = w2.source_id;
    let r_dup = phi.evaluate(&[w_dup, w2.clone()], &all_live, 1, 1e-8);
    assert!(!r_dup.accepted && r_dup.guards.iter().any(|g| g.name == "g4_distinct_sources" && !g.ok));

    // Local revocation of block 1 (Room B): shortcut deactivated, branch C (root 9) survives!
    let only_c: BTreeSet<usize> = [2].into_iter().collect();
    let r_revoked = phi.evaluate(&[w1.clone(), w2.clone()], &only_c, 1, 1e-8);
    assert!(!r_revoked.accepted && r_revoked.per_root_msg.contains_key(&9) && !r_revoked.per_root_msg.contains_key(&0));
    let r_restored = phi.evaluate(&[w1.clone(), w2.clone()], &all_live, 1, 1e-8);
    assert!(r_restored.accepted && norm3(sub3(r_restored.k_hat.unwrap(), oracle)) < 1e-10);

    // AND / OR ReLU² algebraic combination
    assert_eq!(res.energy_relu2 + r_restored.energy_relu2, 0.0); // AND (both ok)
    assert!(res.energy_relu2 + r_v.energy_relu2 > 0.0);          // AND (one fails)
    assert_eq!(res.energy_relu2 * r_v.energy_relu2, 0.0);        // OR (one ok)
    assert!(r_rev.energy_relu2 * r_v.energy_relu2 > 0.0);        // OR (both fail)

    // "Same error via two paths" (double flip): cycle stays +1, independent A-D binding vetoes
    let double_flip = [(0, 1, -1), (1, 3, 1), (0, 2, -1), (2, 3, 1)];
    assert!(signed_consistent(&double_flip));
    assert!(!signed_consistent(&[(0, 1, -1), (1, 3, 1), (0, 2, -1), (2, 3, 1), (0, 3, 1)]));

    println!(
        "[Gate2A learned 4-room diamond] anchor_rms=({rms_ab:.1e},{rms_ac:.1e},{rms_bd:.1e},{rms_cd:.1e}) \
         unpinned_max=({u_ab:.2},{u_ac:.2},{u_bd:.2},{u_cd:.2}) loop_err={loop_err:.1e} \
         angle={line_angle_deg:.1}deg lam_min={lam_min:.3} schur_gap={schur_gap:.1e} truth_gap={truth_gap:.1e} \
         act=({act_b:.2},{act_c:.2}) guards+revoke+AND/OR=ok"
    );

    // --- 2B. Equivalence-class merging (vs L1b 71/71 singletons & Audit B guard-stripped mixing) ---
    //     Helper: derive polarity sign directly from the learned room's directed `q_verb -> k_pos/k_neg`
    //     affinity (NOT hand-labeled), plus print whether `1to1`, `compositional`, `4 separate rotated
    //     rooms`, and `L3 cross-vocab physics` collapse into disjoint equivalence classes.
    let learned_pol = |rm: &ResonanceRoom3D, verb: usize, pos_k: usize, neg_k: usize| -> i8 {
        let qv = rm.qv(verb);
        if dot3(qv, rm.kv(pos_k, false)) >= dot3(qv, rm.kv(neg_k, false)) { 1 } else { -1 }
    };
    let people = ["小明", "小芳", "小东", "小兰"];
    let lamps = ["红灯", "绿灯", "黄灯", "蓝灯"];

    // 2B-i: 1-to-1 pairing in single room (8 sents) + 2B-ii: compositional 2-per-entity (16 sents, 16 held-out)
    for (tag, is_comp) in [("1to1_single", false), ("comp_single", true)] {
        let mut vbe = OpenVocab::default();
        let mut train_owned = Vec::new();
        let mut seen_pairs = BTreeSet::new();
        for i in 0..4 {
            let js: Vec<usize> = if is_comp { vec![i, (i + 1) % 4, (i + 2) % 4] } else { vec![i] };
            for j in js {
                seen_pairs.insert((i, j));
                train_owned.push(format!("{} 按下 开关 {} 亮", people[i], lamps[j]));
                train_owned.push(format!("{} 关掉 开关 {} 灭", people[i], lamps[j]));
            }
        }
        let refs: Vec<&str> = train_owned.iter().map(String::as_str).collect();
        let se = encode_lines(&mut vbe, &refs);
        let be = train_single_room(vbe.len(), &se, &[], 31, 240, &BTreeMap::new(), false);
        let (id_on, id_off) = (vbe.get("亮").unwrap(), vbe.get("灭").unwrap());
        let (mut pv_on, mut pv_off, mut npv_on, mut npv_off) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let (mut pol_ok, mut pol_tot) = (0, 0);
        for &(i, j) in &seen_pairs {
            let on_ids = vbe.encode_existing(&[people[i], "按下", "开关", lamps[j], "亮"]);
            let off_ids = vbe.encode_existing(&[people[i], "关掉", "开关", lamps[j], "灭"]);
            let p_on = learned_pol(&be.rooms[0], on_ids[1], id_on, id_off);
            let p_off = learned_pol(&be.rooms[0], off_ids[1], id_on, id_off);
            if p_on == 1 { pol_ok += 1; }
            if p_off == -1 { pol_ok += 1; }
            pol_tot += 2;
            pv_on.insert(extract_branch_class(&be, &on_ids, p_on, true));
            pv_off.insert(extract_branch_class(&be, &off_ids, p_off, true));
            npv_on.insert(extract_branch_class(&be, &on_ids, p_on, false));
            npv_off.insert(extract_branch_class(&be, &off_ids, p_off, false));
        }
        let ov_pv = pv_on.intersection(&pv_off).count();
        let ov_npv = npv_on.intersection(&npv_off).count();
        assert_eq!(ov_pv, 0, "{tag}: learned PV# guard must keep ON and OFF disjoint");
        let (mut ho_join, mut ho_e1, mut ho_tot) = (0, 0, 0);
        for i in 0..4 {
            for j in 0..4 {
                if seen_pairs.contains(&(i, j)) { continue; }
                let u_on = vbe.encode_existing(&[people[i], "按下", "开关", lamps[j], "亮"]);
                let u_on_bad = vbe.encode_existing(&[people[i], "按下", "开关", lamps[j], "灭"]);
                let p_u = learned_pol(&be.rooms[0], u_on[1], id_on, id_off);
                if pv_on.contains(&extract_branch_class(&be, &u_on, p_u, true)) { ho_join += 1; }
                if be.energy(&u_on, false, false).0 > be.energy(&u_on_bad, false, false).0 { ho_e1 += 1; }
                let u_off = vbe.encode_existing(&[people[i], "关掉", "开关", lamps[j], "灭"]);
                let u_off_bad = vbe.encode_existing(&[people[i], "关掉", "开关", lamps[j], "亮"]);
                let p_uo = learned_pol(&be.rooms[0], u_off[1], id_on, id_off);
                if pv_off.contains(&extract_branch_class(&be, &u_off, p_uo, true)) { ho_join += 1; }
                if be.energy(&u_off, false, false).0 > be.energy(&u_off_bad, false, false).0 { ho_e1 += 1; }
                ho_tot += 2;
            }
        }
        println!(
            "[Gate2B {tag}] naive={} pol_ok={pol_ok}/{pol_tot} -> with_PV: on={} off={} overlap={ov_pv} | \
             no_PV: mixed={ov_npv} | heldout_join={ho_join}/{ho_tot} heldout_e1={ho_e1}/{ho_tot}",
            seen_pairs.len() * 2, pv_on.len(), pv_off.len(),
        );
    }

    // 2B-iii: 4 SEPARATE compass-anchored rooms under 4 independent secret SO(3) rotations (L1b style)
    {
        let mut vbs = OpenVocab::default();
        let p_sents: Vec<Vec<Vec<usize>>> = (0..4).map(|i| {
            let l1 = format!("{} 按下 开关 {} 亮", people[i], lamps[i]);
            let l2 = format!("{} 关掉 开关 {} 灭", people[i], lamps[i]);
            encode_lines(&mut vbs, &[&l1, &l2])
        }).collect();
        let pred_compass: Vec<usize> = ["按下", "关掉", "开关", "亮", "灭"].iter().filter_map(|w| vbs.get(w)).collect();
        let base_r = train_single_room(vbs.len(), &p_sents[0], &[], 31, 240, &BTreeMap::new(), false);
        let (id_on, id_off) = (vbs.get("亮").unwrap(), vbs.get("灭").unwrap());
        let (mut pv_on, mut pv_off, mut npv_on, mut npv_off) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let mut rot_errs_max = 0.0_f64;
        let mut pol_ok = 0usize;
        for i in 0..4 {
            let (bi_owned, rot) = if i == 0 {
                (None, EYE3)
            } else {
                let r_i = rand_so3(&mut rng);
                let init = rotate_anchors(&base_r.rooms[0], &pred_compass, &r_i);
                (Some(train_single_room(vbs.len(), &p_sents[i], &[], 31 + i as u64 * 29, 240, &init, true)), r_i)
            };
            let bi = bi_owned.as_ref().unwrap_or(&base_r);
            let (q0, qi) = anchor_vecs_for(&base_r.rooms[0], &bi.rooms[0], &pred_compass);
            if let Some((r_hat, _, _)) = kabsch(&q0, &qi, true) {
                rot_errs_max = rot_errs_max.max(mat_frob(&mat_sub(&r_hat, &rot)));
            }
            let p_on = learned_pol(&bi.rooms[0], p_sents[i][0][1], id_on, id_off);
            let p_off = learned_pol(&bi.rooms[0], p_sents[i][1][1], id_on, id_off);
            if p_on == 1 { pol_ok += 1; }
            if p_off == -1 { pol_ok += 1; }
            pv_on.insert(extract_branch_class(bi, &p_sents[i][0], p_on, true));
            pv_off.insert(extract_branch_class(bi, &p_sents[i][1], p_off, true));
            npv_on.insert(extract_branch_class(bi, &p_sents[i][0], p_on, false));
            npv_off.insert(extract_branch_class(bi, &p_sents[i][1], p_off, false));
        }
        println!(
            "[Gate2B 4_sep_rooms] naive=8 pol_ok={pol_ok}/8 rot_err_max={rot_errs_max:.1e} -> with_PV: on={} off={} overlap={} | no_PV: mixed={}",
            pv_on.len(), pv_off.len(), pv_on.intersection(&pv_off).count(), npv_on.intersection(&npv_off).count(),
        );
    }

    // 2B-iv: L3 cross-vocab physics (sink vs float, 6 objects x 3 containers; hold out 1 container per pair)
    {
        let mut vbl = OpenVocab::default();
        let heavy = ["铜钱", "铁钉", "弹珠"];
        let light = ["树叶", "泡沫", "木块"];
        let ctrs = ["水盆", "水碗", "水桶"];
        let mut tr_owned = Vec::new();
        let mut ho = Vec::new();
        for (oi, (&h, &l)) in heavy.iter().zip(&light).enumerate() {
            for (ci, &ct) in ctrs.iter().enumerate() {
                if oi == ci {
                    ho.push((h, ct, true));
                    ho.push((l, ct, false));
                } else {
                    tr_owned.push(format!("{h} 放 {ct} 沉"));
                    tr_owned.push(format!("{l} 放 {ct} 浮"));
                }
            }
        }
        let refs: Vec<&str> = tr_owned.iter().map(String::as_str).collect();
        let sl = encode_lines(&mut vbl, &refs);
        let bl = train_single_room(vbl.len(), &sl, &[], 31, 240, &BTreeMap::new(), false);
        let (id_sink, id_float) = (vbl.get("沉").unwrap(), vbl.get("浮").unwrap());
        let (mut pv_s, mut pv_f, mut npv_s, mut npv_f) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let mut pol_ok = 0usize;
        for ids in &sl {
            let p = learned_pol(&bl.rooms[0], ids[0], id_sink, id_float);
            let is_sink = ids[3] == id_sink;
            if (is_sink && p == 1) || (!is_sink && p == -1) { pol_ok += 1; }
            if is_sink { pv_s.insert(extract_branch_class(&bl, ids, p, true)); npv_s.insert(extract_branch_class(&bl, ids, p, false)); }
            else { pv_f.insert(extract_branch_class(&bl, ids, p, true)); npv_f.insert(extract_branch_class(&bl, ids, p, false)); }
        }
        let mut ho_ok = 0;
        for &(obj, ct, is_sink) in &ho {
            let good = vbl.encode_existing(&[obj, "放", ct, if is_sink { "沉" } else { "浮" }]);
            let bad = vbl.encode_existing(&[obj, "放", ct, if is_sink { "浮" } else { "沉" }]);
            if bl.energy(&good, false, false).0 > bl.energy(&bad, false, false).0 { ho_ok += 1; }
        }
        println!(
            "[Gate2B L3_physics] naive={} pol_ok={pol_ok}/{} -> with_PV: sink={} float={} overlap={} | no_PV: mixed={} | heldout_e1={ho_ok}/{}",
            sl.len(), sl.len(), pv_s.len(), pv_f.len(), pv_s.intersection(&pv_f).count(), npv_s.intersection(&npv_f).count(), ho.len(),
        );
    }
    // Keep `eq_class` field used cleanly
    assert_eq!(phi.eq_class.0, 5);
}
