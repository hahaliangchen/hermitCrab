//! Test-only intervention on a single grounded occurrence. Weight the centered
//! scalar contributions AFTER ReLU². No vector, channel or word is removed.
use super::*;
pub(crate) mod cumulative;

#[derive(Clone, Copy)]
pub(crate) struct Gate {
    pub row: Option<usize>, // None = the shared question prefix
    pub token: usize,
    pub ordinal: usize,
    pub slot: usize,
    pub factor: f64,
}

impl Gate {
    // The sparse pull schedule affects which roots are disputed during reread.
    // Only a query operand can interact with an incoming sentence edge.
    pub fn adjust_response(&self, f: &Field, row: &[Token], response: &mut Response) {
        if self.row.is_some() {
            return;
        }
        let split = split_boundary(row).unwrap();
        let p = f.independent.as_ref().unwrap();
        assert!(p.multi_row && p.use_cross);
        let b = Bundle::new(f, &row[..split], None);
        let Some(idx) = b.ranges[self.token]
            .clone()
            .filter(|&j| matches!(b.atoms[j], Atom::External(Frame::Ground(s), _) if s==self.slot))
            .nth(self.ordinal)
        else {
            return;
        };
        let cross = b.atoms.len()
            + b.atoms[..idx]
                .iter()
                .filter(|&&a| is_cross_operand(a))
                .count();
        response.0[idx].0 *= self.factor;
        response.0[cross].0 *= self.factor;
    }

    pub fn score(&self, f: &Field, i: usize, row: &[Token]) -> f64 {
        let full = f.terms(row, None).unwrap()[0].0;
        if self.row.is_some_and(|s| s != i) {
            return full;
        }
        let Some(index) = row[self.token]
            .grounded
            .iter()
            .enumerate()
            .filter(|(_, (slot, _))| *slot == self.slot)
            .nth(self.ordinal)
            .map(|(k, _)| k)
        else {
            // A# is absent on the frozen lower layer.
            return full;
        };
        let p = f.independent.as_ref().unwrap();
        let b = Bundle::new(f, row, None);
        let x = b.values(f, p);
        let t = b.ranges[self.token]
            .clone()
            .filter(|&j| matches!(b.atoms[j], Atom::External(Frame::Ground(_), _)))
            .nth(index)
            .unwrap();
        let mut incident = 0.;
        // All cells touching this occurrence. A question self-pair counts once.
        for qi in 0..active_query_rows(p, &b) {
            let key = b.ranges[qi].clone();
            for (j, range) in b.ranges.iter().enumerate() {
                if qi != self.token && j != self.token {
                    continue;
                }
                let w = f.blocks.get(qi).and_then(|v| v.get(j)).unwrap_or(&p.shared);
                if qi == self.token {
                    incident += cell(w, &x[t..=t], &x[inputs(range)]);
                }
                if j == self.token {
                    for a in key.clone().filter(|&a| a != t) {
                        incident += cell(w, &x[a..=a], &x[t..=t]);
                    }
                }
            }
        }
        if p.use_cross {
            let split = b.split.unwrap();
            let end = b.ranges[split - 1].end;
            let others = if t < end { end..x.len() } else { 0..end };
            let scale = cross_scale(split, row.len());
            for k in others.filter(|&k| is_cross_operand(b.atoms[k])) {
                let (a, c) = if t < end { (t, k) } else { (k, t) };
                let old = is_settled_room(b.atoms[a]) && is_settled_room(b.atoms[c]);
                if !old || p.allow_abstract {
                    let w = if old { &p.abstract_cross } else { &p.cross };
                    incident += scale * cell(w, &x[a..=a], &x[c..=c]);
                }
                if let (Some((0, l, u)), Some((0, r, v))) =
                    (same_room_key(b.atoms[a]), same_room_key(b.atoms[c]))
                {
                    if l == r {
                        incident += SAME_ROOM_SCALE * cell(&p.same_room, &[u], &[v]);
                    }
                }
            }
        }
        full + (self.factor - 1.) * incident
    }

    pub fn forward<'a>(
        &self,
        m: &DualDynamicAttn,
        mut base: Vec<f64>,
        rows: &[Vec<Token>],
        info: impl Fn(usize) -> Option<&'a blocks::RoomInfo> + Copy,
    ) -> Vec<f64> {
        assert!(self.factor > 0. && self.factor <= 1.);
        let (q, ss, _) = pack_active_passage(rows, info);
        // Replicate the packing order to recover the exact overflow channel.
        let mut overflow = BTreeMap::new();
        let mut active = None;
        for (i, row) in rows.iter().enumerate() {
            let split = split_boundary(row).unwrap();
            for (j, tok) in row.iter().enumerate() {
                if j < split && (i != 0 || tok.text == "？") {
                    continue;
                }
                for &(id, _) in &tok.grounded {
                    let ch = frontier_channel_for_room(id, info(id), &mut overflow);
                    if id == self.slot {
                        active = ch;
                    }
                }
            }
        }
        let Some(&(_, v)) = rows[self.row.unwrap_or(0)][self.token]
            .grounded
            .iter()
            .filter(|(slot, _)| *slot == self.slot)
            .nth(self.ordinal)
        else {
            return m.forward_passage(&base, &q, &ss).3;
        };
        let Some(ch) = active.filter(|_| crate::math3d::norm3(v) > 1e-9) else {
            return m.forward_passage(&base, &q, &ss).3;
        };
        // One packed vector, even when other atoms have equal channel or coordinates.
        let mut one = ActiveDVec::default();
        one.push(ch, v);
        let delta = self.factor - 1.;
        for (s, b) in base.iter_mut().enumerate() {
            let (a, c) = match self.row {
                None => (&one, &ss[s]),
                Some(i) if i == s => (&q, &one),
                _ => continue,
            };
            *b += delta * eval_dual_matrix(&m.m1, a, c, DUAL_SCALE_L1, true);
        }
        // Inject the layer-1 correction before computing evidence strengths.
        let (_, alpha, _, mut y) = m.forward_passage(&base, &q, &ss);
        if let Some(i) = self.row {
            let fwd = eval_q_gate(m.q_gate_fwd_w, m.q_gate_fwd_bias, &q.lex_seq);
            let bwd = eval_q_gate(m.q_gate_bwd_w, m.q_gate_bwd_bias, &q.lex_seq);
            for s in 0..ss.len() {
                for sp in 0..ss.len() {
                    if sp == s || (sp != i && s != i) {
                        continue;
                    }
                    let (w, g) = if sp < s {
                        (&m.m2, fwd)
                    } else {
                        (&m.m2_bwd, bwd)
                    };
                    let (a, c) = if sp == i {
                        (&one, &ss[s])
                    } else {
                        (&ss[sp], &one)
                    };
                    y[s] += delta * g * alpha[sp] * eval_dual_matrix(w, a, c, DUAL_SCALE_L2, false);
                }
            }
        }
        y
    }
}
