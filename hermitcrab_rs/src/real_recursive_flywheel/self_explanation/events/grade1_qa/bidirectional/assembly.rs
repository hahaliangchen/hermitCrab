//! Passage-local composition of independently witnessed contrast relations.
//! No answers, corpus labels or absolute sentence positions select a branch.
use super::*;
use crate::math3d::{align_so3_single, norm3};
use serde::Serialize;
mod contrast;

#[derive(Serialize)]
pub(in super::super) struct Trace {
    pub(in super::super) stage: &'static str,
    // Each input occurrence has a separate lexical channel, even if its
    // relation is unresolved. Question copies have one source address.
    positions: Vec<Position>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) inference: Option<inference::Report>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in super::super) exploration: Option<inference::explore::ExplorationReport>,
    frames: usize,
    candidate_links: usize,
    query_spaces: usize,
    contrast_checks: Vec<contrast::Check>,
    qk_checks: usize,
    bridges: Vec<Bridge>,
    root: Vec<usize>,
    space: Option<usize>,
    direction: Option<Vector>,
    visits: Vec<Visit>,
}

#[derive(Serialize)]
struct Position {
    row: Option<usize>,
    at: usize,
    text: String,
    lexical: Vector,
    // Separate projected atoms. Never pool different roles at a position.
    roles: Vec<(usize, usize, Vector)>,
}

#[derive(Serialize)]
struct Bridge {
    parent: usize,
    child: usize,
    rooms: [usize; 2],
    // Both endpoints must agree, including the endpoint not used to fit R.
    paired: [[usize; 2]; 2],
    child_poles: [Vector; 2],
    rotation: Matrix,
    into_top: Matrix,
}

#[derive(Serialize)]
struct Visit {
    frame: usize,
    row: usize,
    room: usize,
    clue: usize,
    targets: Vec<usize>,
}

impl Trace {
    pub(in super::super) fn inference_counts(&self) -> Option<[usize; 3]> {
        let report = self.inference.as_ref()?;
        let flipped = report
            .before
            .iter()
            .zip(&report.after)
            .any(|(&a, &b)| (a > 0.5) != (b > 0.5));
        Some([
            report.count(),
            usize::from(report.changed()),
            usize::from(flipped),
        ])
    }
    pub(in super::super) fn accepted(&self) -> bool {
        self.stage == "closed"
    }
    pub(super) fn bits(&self, n: usize) -> Option<Vec<bool>> {
        self.accepted().then(|| {
            let mut bits = vec![false; n];
            for visit in &self.visits {
                bits[visit.row] = true;
            }
            bits
        })
    }
    /// Same root-binding invariant as closure (`root_mismatch`): every resolved question root
    /// token must still be covered by at least one kept visit row (prevents B69 intent narrowing
    /// from dropping a 2-hop bridging premise like `小燕在方池边。` when `chosen` only fires on
    /// `方池里的水面升高了。`).
    pub(super) fn covers_all_roots(&self, bits: &[bool]) -> bool {
        self.root.iter().all(|&q| {
            self.positions.get(q).is_some_and(|qp| {
                self.visits.iter().any(|v| {
                    bits.get(v.row).copied().unwrap_or(false)
                        && v.targets
                            .iter()
                            .any(|&id| self.positions.get(id).is_some_and(|tp| tp.text == qp.text))
                })
            })
        })
    }
    fn push(&mut self, row: Option<usize>, at: usize, t: &Token) {
        self.positions.push(Position {
            row,
            at,
            text: t.text.clone(),
            lexical: t.raw,
            roles: vec![],
        });
    }
}

// Use the same two geometric tests as Opening::query_qk_intersection.
fn agrees(a: Vector, b: Vector) -> bool {
    dot3(a, b) >= 0.65 && norm3(sub3(a, b)) <= 0.85
}

fn vector(t: &Token, slot: usize) -> Option<Vector> {
    t.grounded.iter().find(|p| p.0 == slot).map(|p| p.1)
}

struct Role {
    // Global occurrence addresses for each of the two parallel spans.
    ends: [Vec<usize>; 2],
    slot: Option<usize>,
}

struct Frame {
    rows: [usize; 2],
    roles: Vec<Role>,
}

struct Input<'a> {
    tokens: Vec<&'a Token>,
    query: usize,
    frames: Vec<Frame>,
    checked: BTreeMap<usize, chunks::QkRoom3x6>,
}

impl<'a> Input<'a> {
    fn collect(g: &'a Graph, o: &blocks::Opening, trace: &mut Trace) -> Option<Self> {
        let first = g.rows.first()?;
        let query = first.iter().position(|t| t.text == "？")?;
        let mut tokens: Vec<_> = first[..query].iter().collect();
        for (i, t) in tokens.iter().enumerate() {
            trace.push(None, i, t);
        }
        let mut starts = Vec::new();
        for (i, row) in g.rows.iter().enumerate() {
            if row.len() <= query
                || row[query].text != "？"
                || !row[..query]
                    .iter()
                    .zip(&tokens[..query])
                    .all(|(a, b)| a.text == b.text)
            {
                return None;
            }
            starts.push(tokens.len());
            for (j, t) in row[query + 1..].iter().enumerate() {
                trace.push(Some(i), j, t);
                tokens.push(t);
            }
        }
        starts.push(tokens.len());
        let mut rooms = BTreeMap::new();
        for (i, group) in o.slot_groups.iter().enumerate() {
            let label = format!("PS#{i}");
            if let Some(r) = o.meta.values().find(|r| r.label == label) {
                rooms.insert(group.skeleton_key.as_str(), r.slot);
            }
        }
        let mut frames = Vec::new();
        for &(rows, ref slots) in &o.contrasts {
            let mut roles = Vec::new();
            for s in slots {
                let mut ends = [vec![], vec![]];
                for (side, words) in [&s.left_span, &s.right_span].into_iter().enumerate() {
                    let i = rows[side];
                    let start = starts[i] + s.starts[side];
                    if start + words.len() > starts[i + 1] {
                        return None;
                    }
                    for (j, word) in words.iter().enumerate() {
                        if tokens[start + j].text != *word {
                            return None;
                        }
                        ends[side].push(start + j);
                    }
                }
                let slot = rooms.get(s.skeleton_key.as_str()).copied();
                roles.push(Role { ends, slot });
            }
            frames.push(Frame { rows, roles });
        }
        trace.frames = frames.len();
        Some(Self {
            tokens,
            query,
            frames,
            checked: BTreeMap::new(),
        })
    }
}

struct Plan {
    space: usize,
    root: Vec<usize>,
    direction: Vector,
    bridges: Vec<Bridge>,
    // Traversal order. A child consumes its parent's recovered anchor.
    order: Vec<usize>,
    // Per frame, the two polarities in the common contrast space.
    poles: BTreeMap<usize, [Vector; 2]>,
}

impl Input<'_> {
    fn coordinate(&self, id: usize, space: usize) -> Option<Vector> {
        let token = self.tokens[id];
        let original = vector(token, space)?;
        let Some(room) = self.checked.get(&space) else {
            return Some(original);
        };
        if id < self.query {
            room.query_pos(&token.text)
        } else {
            room.key_pos(&token.text)
        }
    }

    fn local(&self, r: &Role) -> Option<(usize, [Vector; 2])> {
        let slot = r.slot?;
        if r.ends.iter().any(|e| e.len() != 1) {
            return None;
        }
        Some((
            slot,
            [
                vector(self.tokens[r.ends[0][0]], slot)?,
                vector(self.tokens[r.ends[1][0]], slot)?,
            ],
        ))
    }

    // Index whole substitutions, not a list of keyword matches. Two
    // distinct frames must independently exhibit BOTH sides of a relation.
    fn links(&self) -> Vec<(usize, usize, usize, usize)> {
        let mut postings = BTreeMap::<[&str; 2], Vec<(usize, usize, usize)>>::new();
        let mut result = vec![];
        for (i, f) in self.frames.iter().enumerate() {
            for (j, r) in f.roles.iter().enumerate() {
                let Some((slot, _)) = self.local(r) else {
                    continue;
                };
                let mut key = [0, 1].map(|s| self.tokens[r.ends[s][0]].text.as_str());
                key.sort();
                let group = postings.entry(key).or_default();
                for &(other, role, source) in group.iter() {
                    if source != slot && !self.frames[other].rows.iter().any(|v| f.rows.contains(v))
                    {
                        result.push((other, role, i, j));
                        result.push((i, j, other, role));
                    }
                }
                group.push((i, j, slot));
            }
        }
        result
    }

    fn lift(
        &self,
        space: usize,
        links: &[(usize, usize, usize, usize)],
    ) -> std::result::Result<Option<Plan>, &'static str> {
        let coord = |id: usize| self.coordinate(id, space);
        let root: Vec<_> = (0..self.query).filter(|&i| coord(i).is_some()).collect();
        let Some(&first) = root.first() else {
            return Ok(None);
        };
        let direction = coord(first).unwrap();
        if !root.iter().all(|&id| agrees(direction, coord(id).unwrap())) {
            return Err("competing_query");
        }
        let mut poles = BTreeMap::new();
        let mut sources = BTreeSet::new();
        for (i, f) in self.frames.iter().enumerate() {
            let mut axis = [None, None];
            for r in &f.roles {
                for (side, ids) in r.ends.iter().enumerate() {
                    for &id in ids {
                        if let Some(v) = coord(id) {
                            if axis[side].is_some_and(|prev| !agrees(prev, v)) {
                                return Err("conflicting_roles");
                            }
                            axis[side] = Some(v);
                            if root
                                .iter()
                                .any(|&q| self.tokens[q].text == self.tokens[id].text)
                            {
                                sources.insert(i);
                            }
                        }
                    }
                }
            }
            if let [Some(a), Some(b)] = axis {
                if agrees(a, scale3(b, -1.)) {
                    poles.insert(i, [a, b]);
                }
            }
        }
        let Some(&start) = sources.iter().find(|i| poles.contains_key(i)) else {
            return Ok(None);
        };
        let mut order = vec![start];
        let mut bridges = vec![];
        let mut visited = BTreeSet::from([start]);
        let mut cursor = 0;
        while cursor < order.len() {
            let parent = order[cursor];
            cursor += 1;
            for &(i, j, k, l) in links {
                if i != parent || !poles.contains_key(&k) {
                    continue;
                }
                let src = &self.frames[i].roles[j];
                let dst = &self.frames[k].roles[l];
                let (s, sv) = self.local(src).unwrap();
                let (d, dv) = self.local(dst).unwrap();
                let flip = usize::from(
                    self.tokens[src.ends[0][0]].text != self.tokens[dst.ends[0][0]].text,
                );
                let rot = align_so3_single(dv[flip], sv[0]);
                let into_top = align_so3_single(sv[0], poles[&i][0]);
                for a in 0..2 {
                    let b = a ^ flip;
                    let v = mat3x3_mul_vec3(&rot, dv[b]);
                    if !coord(src.ends[a][0]).is_some_and(|x| agrees(x, poles[&i][a]))
                        || !coord(dst.ends[b][0]).is_some_and(|x| agrees(x, poles[&k][b]))
                        || !agrees(v, sv[a])
                        || !agrees(mat3x3_mul_vec3(&into_top, v), poles[&k][b])
                        || !agrees(poles[&i][a], poles[&k][b])
                    {
                        return Err("anchor_conflict");
                    }
                }
                if visited.insert(k) {
                    bridges.push(Bridge {
                        parent: i,
                        child: k,
                        rooms: [s, d],
                        paired: [0, 1].map(|a| [src.ends[a][0], dst.ends[a ^ flip][0]]),
                        child_poles: dv,
                        rotation: rot,
                        into_top,
                    });
                    order.push(k);
                }
            }
        }
        if bridges.is_empty() {
            return Ok(None);
        }
        if !sources.is_subset(&visited) {
            return Err("disconnected_query");
        }
        poles.retain(|i, _| visited.contains(i));
        Ok(Some(Plan {
            space,
            root,
            direction,
            bridges,
            order,
            poles,
        }))
    }
}

fn inverse(r: &Matrix, v: Vector) -> Vector {
    mat3x3_mul_vec3(&mat3x3_transpose(r), v)
}

fn choose(poles: [Vector; 2], q: Vector) -> Option<usize> {
    match poles.map(|v| agrees(q, v)) {
        [true, false] => Some(0),
        [false, true] => Some(1),
        _ => None,
    }
}

impl Input<'_> {
    fn descend(&self, plan: Plan, o: &blocks::Opening, tr: &mut Trace) -> &'static str {
        tr.root = plan.root;
        tr.space = Some(plan.space);
        tr.direction = Some(plan.direction);
        tr.bridges = plan.bridges;
        let coord = |id: usize| self.coordinate(id, plan.space);
        // Each token keeps its lexical position and its own occurrence-specific
        // role(s). A shared stem is never silently assigned a branch.
        for (&i, poles) in &plan.poles {
            for (j, r) in self.frames[i].roles.iter().enumerate() {
                for (side, ids) in r.ends.iter().enumerate() {
                    for &id in ids {
                        if let Some(v) = coord(id) {
                            if !agrees(poles[side], v) {
                                return "anchor_conflict";
                            }
                            tr.positions[id].roles.push((i, j, v));
                            for &q in &tr.root {
                                if self.tokens[q].text == self.tokens[id].text {
                                    tr.positions[q].roles.push((i, j, coord(q).unwrap()));
                                }
                            }
                        }
                    }
                }
            }
        }
        if tr.root.iter().any(|&q| tr.positions[q].roles.is_empty()) {
            return "unbound_query";
        }
        if let Some(report) = &tr.inference {
            let priority = |&root: &usize| {
                tr.positions
                    .iter()
                    .filter_map(|p| {
                        let row = p.row?;
                        p.roles
                            .iter()
                            .any(|r| agrees(r.2, plan.direction))
                            .then(|| report.support(root, row, p.at))
                    })
                    .fold(0., f64::max)
            };
            tr.root.sort_by(|a, b| priority(b).total_cmp(&priority(a)));
        }
        let mut opened = BTreeMap::<usize, usize>::new();
        for (step, &i) in plan.order.iter().enumerate() {
            let f = &self.frames[i];
            let (side, clue) = if step == 0 {
                let Some(a) = choose(plan.poles[&i], plan.direction) else {
                    return "top_ambiguous";
                };
                let Some(&q) = tr
                    .root
                    .iter()
                    .find(|&&q| tr.positions[q].roles.iter().any(|r| r.0 == i))
                else {
                    return "unbound_query";
                };
                (a, q)
            } else {
                let b = &tr.bridges[step - 1];
                let Some(&parent_side) = opened.get(&b.parent) else {
                    return "missing_parent";
                };
                let local = inverse(&b.rotation, inverse(&b.into_top, plan.direction));
                let Some(a) = choose(b.child_poles, local) else {
                    return "inverse_failed";
                };
                let [from, to] = [b.paired[parent_side][0], b.paired[parent_side][1]];
                if !f.roles.iter().any(|r| r.ends[a].contains(&to))
                    || !tr
                        .visits
                        .iter()
                        .any(|v| v.frame == b.parent && v.targets.contains(&from))
                {
                    return "broken_binding";
                }
                (a, to)
            };
            let row = f.rows[side];
            // Only the chosen side may request its local directed QK cells.
            // Preserve span membership when checking the returned positions.
            let word = &self.tokens[clue].text;
            let mut found = false;
            for (slot, room) in &o.qk_rooms {
                if !o.meta[slot].label.starts_with("P#") {
                    continue;
                }
                if vector(self.tokens[clue], *slot).is_none() {
                    continue;
                }
                let Some(q) = room.query_pos(word) else {
                    continue;
                };
                let mut targets = vec![];
                for r in &f.roles {
                    for &id in &r.ends[side] {
                        let token = self.tokens[id];
                        tr.qk_checks += 1;
                        if let (Some(v), Some(k)) = (coord(id), room.key_pos(&token.text)) {
                            if agrees(plan.direction, v) && agrees(q, k) {
                                targets.push(id);
                            }
                        }
                    }
                }
                let cross = f.roles.iter().any(|r| {
                    !r.ends[side].iter().any(|&id| self.tokens[id].text == *word)
                        && r.ends[side].iter().any(|id| targets.contains(id))
                });
                tr.visits.push(Visit {
                    frame: i,
                    row,
                    room: *slot,
                    clue,
                    targets,
                });
                found |= cross;
            }
            if !found {
                return "no_local_target";
            }
            opened.insert(i, side);
        }
        if !tr.root.iter().all(|&q| {
            tr.visits.iter().any(|v| {
                v.targets
                    .iter()
                    .any(|&id| self.tokens[q].text == self.tokens[id].text)
            })
        }) {
            return "root_mismatch";
        }
        "closed"
    }
}

pub(super) fn resolve(graph: &Graph, view: Option<&blocks::Opening>) -> Trace {
    resolve_with_inference(graph, view, None)
}

pub(super) fn resolve_with_inference(
    graph: &Graph,
    view: Option<&blocks::Opening>,
    inference: Option<inference::Report>,
) -> Trace {
    let mut tr = Trace {
        inference,
        exploration: None,
        stage: "no_opening",
        positions: vec![],
        frames: 0,
        candidate_links: 0,
        query_spaces: 0,
        contrast_checks: vec![],
        qk_checks: 0,
        bridges: vec![],
        root: vec![],
        space: None,
        direction: None,
        visits: vec![],
    };
    let Some(o) = view else { return tr };
    tr.stage = "invalid_positions";
    let Some(mut input) = Input::collect(graph, o, &mut tr) else {
        return tr;
    };
    tr.stage = "no_contrast";
    if input.frames.is_empty() {
        return tr;
    }
    let links = input.links();
    tr.candidate_links = links.len() / 2;
    tr.stage = "no_relation_bridge";
    if links.is_empty() {
        return tr;
    }
    tr.stage = "no_query_anchor";
    let mut plans = vec![];
    for (&slot, meta) in &o.meta {
        if !meta.label.starts_with("PV#") {
            continue;
        }
        if !input.tokens[..input.query]
            .iter()
            .any(|t| vector(t, slot).is_some())
        {
            continue;
        }
        tr.query_spaces += 1;
        if let Some((_, room)) = o.qk_rooms.iter().find(|(s, _)| *s == slot) {
            if let Some(checked) = contrast::recheck(slot, room, &mut tr.contrast_checks) {
                input.checked.insert(slot, checked);
            }
        }
        match input.lift(slot, &links) {
            Ok(Some(plan)) => plans.push(plan),
            Ok(None) => {}
            Err(why) => {
                tr.stage = why;
                return tr;
            }
        }
    }
    if plans.len() > 1 {
        tr.stage = "top_ambiguous"
    } else if let Some(plan) = plans.pop() {
        tr.stage = input.descend(plan, o, &mut tr);
    }
    tr
}

#[cfg(test)]
mod tests;
