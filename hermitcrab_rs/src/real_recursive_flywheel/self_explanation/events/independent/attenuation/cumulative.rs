//! Exact per-question cache for coordinate scans. Only the test build uses it.
//! Distinct grounded endpoints contribute the product of their retentions.
//! Self-interactions use the retention once, just as in the single gate probe.
use super::*;
pub(crate) type Trial = (usize, f64); // gate id, change from 1. Index 0 is ungated.
pub(crate) type Ids = Vec<Vec<usize>>;

struct Fixed {
    sum: f64,
    slope: Vec<f64>,
    neighbors: Vec<Vec<(usize, f64)>>,
}

impl Fixed {
    fn new(n: usize) -> Self {
        Self {
            sum: 0.,
            slope: vec![0.; n],
            neighbors: vec![vec![]; n],
        }
    }
    fn add(&mut self, i: usize, j: usize, v: f64) {
        self.sum += v;
        if i != 0 {
            self.slope[i] += v;
        }
        if j != 0 && j != i {
            self.slope[j] += v;
        }
        if i != 0 && j != 0 && i != j && v != 0. {
            self.neighbors[i].push((j, v));
            self.neighbors[j].push((i, v));
        }
    }
    fn accept(&mut self, (i, d): Trial) {
        self.sum += d * self.slope[i];
        for &(j, v) in &self.neighbors[i] {
            self.slope[j] += d * v;
        }
    }
}

// For x in [0,1], centered ReLU²(0.5+z*x) is z*x + z²*x²,
// minus the squared negative part when the argument crosses zero.
struct Dynamic {
    left: usize,
    right: usize,
    total: [f64; 2],
    slope: Vec<[f64; 2]>,
    clipped: Vec<(usize, f64, f64)>,
}

impl Dynamic {
    fn add(&mut self, id: usize, scale: f64, z: f64) {
        let p = [scale * z, scale * z * z];
        for k in 0..2 {
            self.total[k] += p[k];
            if id != 0 {
                self.slope[id][k] += p[k];
            }
        }
        if z < -OFFSET {
            self.clipped.push((id, scale, z));
        }
    }
    fn accept(&mut self, (i, d): Trial) {
        for k in 0..2 {
            self.total[k] += d * self.slope[i][k];
        }
        for (id, scale, _) in &mut self.clipped {
            if *id == i {
                *scale *= 1. + d;
            }
        }
    }
    fn eval(&self, (i, d): Trial, gains: &[f64], dual: bool) -> f64 {
        let a = gains[self.left];
        let b = gains[self.right];
        if dual && (a <= 1e-6 || b <= 1e-6) {
            return 0.;
        }
        let x = a * b;
        if x == 0. {
            return 0.;
        }
        let [u, v] = self.slope[i];
        let mut y = x * (self.total[0] + d * u + x * (self.total[1] + d * v));
        for &(id, scale, z) in &self.clipped {
            y -= scale * (if i == id { 1. + d } else { 1. }) * relu2(-OFFSET - z * x);
        }
        y
    }
}

pub(crate) struct Kernel {
    fixed: Fixed,
    links: Vec<Dynamic>,
    dual: bool,
}
impl Kernel {
    fn new(n: usize, dual: bool) -> Self {
        Self {
            fixed: Fixed::new(n),
            links: Vec::new(),
            dual,
        }
    }
    // gains[0] is the constant 1. Dynamic inputs are sentence relay gains.
    fn add(&mut self, a: Operand, b: Operand, scale: f64, z: f64) {
        if z == 0. {
            return;
        }
        if a.edge == 0 && b.edge == 0 {
            self.fixed.add(
                a.gate,
                b.gate,
                scale * (relu2(OFFSET + z) - OFFSET * OFFSET),
            );
        } else {
            let (left, right) = (a.edge.min(b.edge), a.edge.max(b.edge));
            let index = self
                .links
                .iter()
                .position(|e| (e.left, e.right) == (left, right))
                .unwrap_or_else(|| {
                    self.links.push(Dynamic {
                        left,
                        right,
                        total: [0.; 2],
                        slope: vec![[0.; 2]; self.fixed.slope.len()],
                        clipped: vec![],
                    });
                    self.links.len() - 1
                });
            self.links[index].add(a.gate.max(b.gate), scale, z);
        }
    }
    pub fn accept(&mut self, trial: Trial) {
        self.fixed.accept(trial);
        for link in &mut self.links {
            link.accept(trial);
        }
    }
    pub fn base(&self) -> f64 {
        self.fixed.sum
    }
    pub fn score(&self, trial: Trial, gains: &[f64]) -> f64 {
        let mut y = self.fixed.sum + trial.1 * self.fixed.slope[trial.0];
        for link in &self.links {
            y += link.eval(trial, gains, self.dual);
        }
        y
    }
}

#[derive(Clone, Copy, Default)]
struct Operand {
    gate: usize,
    edge: usize,
}

// edge IDs are in token order, in the same order as Graph::enrich.
pub(crate) fn field_kernel(
    field: &Field,
    row: &[Token],
    ids: &Ids,
    edges: &Ids,
    n: usize,
    memory: Option<&[usize]>,
) -> Kernel {
    let p = field.independent.as_ref().unwrap();
    assert!(p.use_cross && p.multi_row);
    let b = Bundle::new(field, row, None);
    let x = b.values(field, p);
    let split = b.split.unwrap();
    let mut tags = vec![Operand::default(); x.len()];
    for (ti, r) in b.ranges.iter().enumerate() {
        let mut ground = 0;
        for pos in r.clone() {
            if matches!(b.atoms[pos], Atom::External(Frame::Ground(_), _)) {
                tags[pos].gate = ids[ti][ground];
                ground += 1;
            } else if matches!(
                b.atoms[pos],
                Atom::External(Frame::Memory | Frame::Peer(_), _)
            ) {
                tags[pos].gate = memory.map_or(0, |ids| ids[ti]);
            }
        }
        for (k, &edge) in edges[ti].iter().enumerate() {
            tags[r.end - edges[ti].len() + k].edge = edge;
        }
    }
    let mut out = Kernel::new(n, false);
    for qi in 0..split {
        for (j, r) in b.ranges.iter().enumerate() {
            let w = field
                .blocks
                .get(qi)
                .and_then(|v| v.get(j))
                .unwrap_or(&p.shared);
            for c in inputs(r) {
                let projected = mat3x3_mul_vec3(w, x[c]);
                for a in b.ranges[qi].clone() {
                    out.add(tags[a], tags[c], 1., dot3(x[a], projected));
                    if j < split || !is_cross_operand(b.atoms[a]) || !is_cross_operand(b.atoms[c]) {
                        continue;
                    }
                    let old = is_settled_room(b.atoms[a]) && is_settled_room(b.atoms[c]);
                    if !old || p.allow_abstract {
                        let w = if old { &p.abstract_cross } else { &p.cross };
                        out.add(
                            tags[a],
                            tags[c],
                            cross_scale(split, row.len()),
                            dot3(x[a], mat3x3_mul_vec3(w, x[c])),
                        );
                    }
                    if let (Some((ka, sa, u)), Some((kb, sb, v))) =
                        (same_room_key(b.atoms[a]), same_room_key(b.atoms[c]))
                    {
                        if ka == kb && sa == sb {
                            out.add(
                                tags[a],
                                tags[c],
                                SAME_ROOM_SCALE,
                                dot3(u, mat3x3_mul_vec3(&p.same_room, v)),
                            );
                        }
                    }
                }
            }
        }
    }
    out
}

// Map each sparse response coefficient back to its question occurrence.
pub(crate) fn response_ids(
    field: &Field,
    row: &[Token],
    ids: &Ids,
    memory: Option<&[usize]>,
) -> Vec<usize> {
    let end = split_boundary(row).unwrap();
    let b = Bundle::new(field, &row[..end], None);
    let mut map = vec![0; b.atoms.len()];
    for (ti, r) in b.ranges.iter().enumerate() {
        let mut it = ids[ti].iter();
        for j in r.clone() {
            if matches!(b.atoms[j], Atom::External(Frame::Ground(_), _)) {
                map[j] = *it.next().unwrap();
            } else if matches!(
                b.atoms[j],
                Atom::External(Frame::Memory | Frame::Peer(_), _)
            ) {
                map[j] = memory.map_or(0, |ids| ids[ti]);
            }
        }
    }
    for (j, a) in b.atoms.iter().enumerate() {
        if is_cross_operand(*a) {
            map.push(map[j]);
        }
    }
    map
}
pub(crate) fn apply_response(response: &mut Response, ids: &[usize], weights: &[f64]) {
    assert_eq!(response.0.len(), ids.len());
    for ((scale, _), &id) in response.0.iter_mut().zip(ids) {
        *scale *= weights[id];
    }
}

type Side = Vec<(usize, Vector, Operand)>;
pub(crate) struct Dual {
    pub first: Vec<Kernel>,
    pub second: Vec<(usize, usize, Kernel)>,
    pub tau: f64,
}

pub(crate) fn dual_kernels<'a>(
    m: &DualDynamicAttn,
    additions: Option<&(ActiveDVec, Vec<ActiveDVec>)>,
    mut fresh: Option<usize>,
    rows: &[Vec<Token>],
    ids: &[Ids],
    edges: &[Ids],
    n: usize,
    info: impl Fn(usize) -> Option<&'a blocks::RoomInfo> + Copy,
) -> Dual {
    let mut overflow = BTreeMap::new();
    let mut q = Side::new();
    let mut ss = vec![Side::new(); rows.len()];
    let (qp, sp, _) = pack_active_passage(rows, info);
    for (i, row) in rows.iter().enumerate() {
        let split = split_boundary(row).unwrap();
        for (j, t) in row.iter().enumerate() {
            if j < split && (i != 0 || t.text == "？") {
                continue;
            }
            let side = if j < split { &mut q } else { &mut ss[i] };
            side.push((0, t.raw, Operand::default()));
            for (k, &(id, v)) in t.grounded.iter().enumerate() {
                if let Some(ch) = frontier_channel_for_room(id, info(id), &mut overflow) {
                    if crate::math3d::norm3(v) > 1e-9 {
                        side.push((
                            ch,
                            v,
                            Operand {
                                gate: ids[i][j][k],
                                edge: 0,
                            },
                        ));
                    }
                }
            }
            for (e, &edge) in t.incoming.iter().zip(&edges[i][j]) {
                let ch = match e.frame {
                    Frame::ReadingPrev => 14,
                    Frame::ReadingNext => 15,
                    _ => unreachable!(),
                };
                let v = mat3x3_mul_vec3(&e.rotation, t.raw);
                assert!(crate::math3d::norm3(v) > 0.001);
                side.push((ch, v, Operand { edge, gate: 0 }));
            }
        }
    }
    if let Some((query, sentences)) = additions {
        let mut extend = |side: &mut Side, added: &ActiveDVec| {
            for (ch, _, _) in side.iter_mut() {
                *ch *= 2;
            }
            for (&ch, atoms) in &added.channels {
                assert_eq!(ch % 2, 1);
                for &atom in atoms {
                    let gate = fresh.as_mut().map_or(0, |id| {
                        let current = *id;
                        *id += 1;
                        current
                    });
                    side.push((ch, atom, Operand { gate, edge: 0 }));
                }
            }
        };
        extend(&mut q, query);
        for (row, added) in ss.iter_mut().zip(sentences) {
            extend(row, added);
        }
    }
    if let Some(end) = fresh {
        assert_eq!(end, n);
    }
    let build =
        |a: &Side, b: &Side, blocks: &BTreeMap<(usize, usize), Matrix>, scale: f64, hop: Hop| {
            let first = hop == Hop::First;
            let mut out = Kernel::new(n, true);
            for &(r, u, x) in a {
                for &(c, v, y) in b {
                    if !valid_dual_pair(r, c, first) {
                        continue;
                    }
                    if let Some(w) = blocks.get(&(r, c)) {
                        let gate = m.mistakes.get(hop, r, c);
                        // The experiment's link gains live in Operand. Only old ground
                        // pairs can acquire a learned inhibition.
                        if gate.is_some() {
                            assert_eq!((x.edge, y.edge), (0, 0));
                        }
                        let keep = mistakes::retention(gate, u, v);
                        out.add(x, y, scale * keep, dot3(u, mat3x3_mul_vec3(w, v)));
                    }
                }
            }
            out
        };
    let fwd = eval_q_gate(m.q_gate_fwd_w, m.q_gate_fwd_bias, &qp.lex_seq);
    let bwd = eval_q_gate(m.q_gate_bwd_w, m.q_gate_bwd_bias, &qp.lex_seq);
    let mut first = Vec::new();
    let mut second = Vec::new();
    for (s, dst) in ss.iter().enumerate() {
        let mut k = build(&q, dst, &m.m1, DUAL_SCALE_L1, Hop::First);
        k.fixed.sum += eval_rel_order(&m.rel_m1, &qp.lex_seq, &sp[s].lex_seq, DUAL_SCALE_L1 * 0.5);
        first.push(k);
        for (i, src) in ss.iter().enumerate() {
            if i == s {
                continue;
            }
            let (blocks, gate) = if i < s {
                (&m.m2, fwd)
            } else {
                (&m.m2_bwd, bwd)
            };
            second.push((
                i,
                s,
                build(src, dst, blocks, DUAL_SCALE_L2 * gate, Hop::relay(i < s)),
            ));
        }
    }
    Dual {
        first,
        second,
        tau: m.tau1,
    }
}

#[test]
fn two_endpoints_and_self_gate_once() {
    let mut k = Fixed::new(3);
    k.add(1, 1, 2.);
    k.add(1, 2, -3.);
    k.add(0, 2, 1.);
    k.accept((1, -0.8));
    k.accept((2, -0.6));
    assert!((k.sum - (2. * 0.2 - 3. * 0.2 * 0.4 + 0.4)).abs() < 1e-12);
}

/// Alter only the private part of the top position blocks on a frozen clone.
pub(crate) fn half_private(top: &Field) -> Field {
    let mut field = top.clone();
    let shared = top.independent.as_ref().unwrap().shared;
    for w in field.blocks.iter_mut().flatten() {
        for i in 0..3 {
            for j in 0..3 {
                w[i][j] = shared[i][j] + 0.5 * (w[i][j] - shared[i][j]);
            }
        }
    }
    field
}

impl DualDynamicAttn {
    /// Add only the first-hop contribution of an omitted query occurrence
    /// to its own candidate. The normal activation and relay are then rerun.
    pub(crate) fn local_query_probe(
        &self,
        base: &[f64],
        q: &ActiveDVec,
        ss: &[ActiveDVec],
        extra: &[ActiveDVec],
    ) -> Vec<f64> {
        assert_eq!(base.len(), extra.len());
        let mut adjusted = base.to_vec();
        for (i, extra_q) in extra.iter().enumerate() {
            adjusted[i] += self.relation_score(Hop::First, extra_q, &ss[i]);
        }
        self.forward_passage(&adjusted, q, ss).3
    }

    /// Channel indices refer to the actual model (lifted only on reopen).
    /// Each row stores source, target, layer, channel pair, effective score
    /// and the change due to the trained gate at the SAME source activation.
    pub(crate) fn audit_pairs(
        &self,
        q: &ActiveDVec,
        ss: &[ActiveDVec],
        alpha: &[f64],
        lifted: bool,
    ) -> serde_json::Value {
        let mut pairs = vec![];
        let mut gated = vec![];
        let f = eval_q_gate(self.q_gate_fwd_w, self.q_gate_fwd_bias, &q.lex_seq);
        let b = eval_q_gate(self.q_gate_bwd_w, self.q_gate_bwd_bias, &q.lex_seq);
        let mut collect =
            |src: Option<usize>, dst: usize, kind: Hop, left: &ActiveDVec, scale: f64| {
                let blocks = match kind {
                    Hop::First => &self.m1,
                    Hop::Forward => &self.m2,
                    Hop::Backward => &self.m2_bwd,
                };
                let mut total = 0.;
                for (&r, u) in &left.channels {
                    for (&c, v) in &ss[dst].channels {
                        if !valid_dual_pair(r, c, src.is_none()) {
                            continue;
                        }
                        let Some(w) = blocks.get(&(r, c)) else {
                            continue;
                        };
                        let gate = self.mistakes.get(kind, r, c);
                        let value = scale * mistakes::gated_cell(w, u, v, gate);
                        total += value;
                        if value != 0. || gate.is_some() {
                            pairs.push((src, dst, r, c, value));
                        }
                        if gate.is_some() {
                            for (i, &a) in u.iter().enumerate() {
                                for (j, &d) in v.iter().enumerate() {
                                    let keep = mistakes::retention(gate, a, d);
                                    let signal = scale
                                        * (relu2(OFFSET + dot3(a, mat3x3_mul_vec3(w, d)))
                                            - OFFSET * OFFSET);
                                    if keep < 1. && signal != 0. {
                                        gated.push((src, dst, r, c, i, j, keep, signal));
                                    }
                                }
                            }
                        }
                    }
                }
                assert!(
                    (total
                        - scale
                            / (if src.is_none() {
                                DUAL_SCALE_L1
                            } else {
                                DUAL_SCALE_L2
                            })
                            * self.relation_score(kind, left, &ss[dst]))
                    .abs()
                        < 1e-9
                );
            };
        for j in 0..ss.len() {
            collect(None, j, Hop::First, q, DUAL_SCALE_L1);
            for (i, s) in ss.iter().enumerate() {
                if i != j && alpha[i] > 0. {
                    collect(
                        Some(i),
                        j,
                        Hop::relay(i < j),
                        s,
                        DUAL_SCALE_L2 * alpha[i] * if i < j { f } else { b },
                    );
                }
            }
        }
        let order: Vec<_> = ss
            .iter()
            .map(|s| eval_rel_order(&self.rel_m1, &q.lex_seq, &s.lex_seq, DUAL_SCALE_L1 * 0.5))
            .collect();
        serde_json::json!({"lifted":lifted,"pairs":pairs,"gated":gated,"intent":[f,b],"order":order,"tau":self.tau1})
    }
}
