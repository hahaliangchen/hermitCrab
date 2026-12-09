//! Read-only, role-conditioned spherical projection within one sealed causal coordinate frame.
use std::collections::{BTreeMap, BTreeSet};

use crate::domain_mining::{cohesion::Graph, controller::Controller, interlock};
use crate::math3d::{cross3, dot3, norm3};
use crate::school_grade1::{add3, scale3, sub3};
use crate::school_grade4::{causal_rooms::RoleFrame, room_rotation::Vec3};

use super::{homework::Triple, svo_miner::Mining};

const FIT: f64 = 0.45;
const MARGIN: f64 = 0.1;
const MAX_SPREAD: f64 = 0.30;

type Feature<'a> = (usize, &'a str);
type Profile<'a> = BTreeMap<Feature<'a>, f64>;
type Row<'a> = Vec<(&'a Triple, usize, Vec<Feature<'a>>)>;

#[derive(Default)]
pub(super) struct Roles<'a> {
    rows: BTreeMap<(usize, &'a str), Row<'a>>,
    df: BTreeMap<Feature<'a>, usize>,
    docs: usize,
}

#[derive(Debug, Default)]
pub(super) struct Rejected {
    interface: usize,
    domain: usize,
    leave_one: usize,
    conflict: bool,
}

impl std::fmt::Display for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "接口不足={}; 同域门拒绝={}; 留一/边距门拒绝={}; 方向冲突={}",
            self.interface, self.domain, self.leave_one, self.conflict
        )
    }
}

#[derive(Debug)]
struct Peer<'a> {
    word: &'a str,
    vector: Vec3,
    fit: f64,
    delta: f64,
    shared: Vec<Feature<'a>>,
    query_docs: BTreeSet<usize>,
    peer_docs: BTreeSet<usize>,
    source: &'a Triple,
}

struct Slot<'a> {
    center: Vec3,
    leave_one: Vec<Vec3>,
    peers: Vec<Peer<'a>>,
    exact: bool,
}

pub(super) struct Projected {
    pub score: f64,
    pub trace: String,
}

fn sphere(weighted: impl IntoIterator<Item = (f64, Vec3)>) -> Option<Vec3> {
    let sum = weighted
        .into_iter()
        .map(|(w, x)| scale3(x, w))
        .fold([0.; 3], add3);
    let n = norm3(sum);
    (n.is_finite() && n > 1e-9).then(|| scale3(sum, 1. / n))
}

fn score([a, v, b]: [Vec3; 3]) -> f64 {
    dot3(cross3(a, b), v)
}

fn cosine<'a>(a: &Profile<'a>, b: &Profile<'a>, channel: usize) -> (f64, Vec<Feature<'a>>) {
    let row = |x: &Profile<'_>| {
        x.iter()
            .filter(|(k, _)| k.0 == channel)
            .map(|(_, w)| w * w)
            .sum::<f64>()
    };
    let norm = (row(a) * row(b)).sqrt();
    if norm <= 0.0 {
        return (0.0, Vec::new());
    }
    let shared = a
        .keys()
        .filter(|&k| k.0 == channel && b.contains_key(k))
        .copied()
        .collect::<Vec<_>>();
    (
        shared.iter().map(|k| a[k] * b[k]).sum::<f64>() / norm,
        shared,
    )
}

fn support<'a>(a: &Profile<'a>, b: &Profile<'a>, slot: usize) -> (f64, Vec<Feature<'a>>) {
    let (left, mut keys) = cosine(a, b, 0);
    let (right, keys_r) = cosine(a, b, 1);
    keys.extend(keys_r);
    let bilateral = interlock::fit(left, right);
    if slot == 1 {
        // For predicates, channels 0 and 1 are the observed agent and patient.
        return (bilateral, keys);
    }
    // For participants, 0/1 are actual outer boundary tokens, 2 is the verb port.
    let (verb, verb_keys) = cosine(a, b, 2);
    if verb >= bilateral {
        (verb, verb_keys)
    } else {
        (bilateral, keys)
    }
}

fn same_domain(delta: f64) -> bool {
    delta.is_finite() && delta < 0.55
}

impl<'a> Roles<'a> {
    pub fn profile_count(&self) -> usize {
        self.rows.len()
    }
    pub fn build(mining: &'a Mining, docs: usize) -> Self {
        let mut rows = BTreeMap::<_, Row<'_>>::new();
        let mut seen = BTreeMap::<_, BTreeSet<_>>::new();
        for (t, witnesses) in mining.eligible() {
            for w in witnesses {
                for (slot, word) in [&t.0, &t.1, &t.2].into_iter().enumerate() {
                    let mut keys = if slot == 1 {
                        vec![(0, t.0.as_str()), (1, t.2.as_str())]
                    } else {
                        vec![(2, t.1.as_str())]
                    };
                    for (side, token) in w.slots[slot].iter().enumerate() {
                        if let Some(token) = token {
                            keys.push((if slot == 1 { 2 + side } else { side }, token.as_str()));
                        }
                    }
                    for &key in &keys {
                        seen.entry(key).or_default().insert(w.group);
                    }
                    rows.entry((slot, word.as_str()))
                        .or_default()
                        .push((t, w.group, keys));
                }
            }
        }
        let df = seen.into_iter().map(|(k, v)| (k, v.len())).collect();
        Self { rows, df, docs }
    }

    fn profile(
        &self,
        slot: usize,
        word: &str,
        query: [&str; 3],
        graph: &Graph<'_>,
    ) -> (Profile<'a>, BTreeMap<Feature<'a>, BTreeSet<usize>>) {
        let mut sources = BTreeMap::<_, BTreeSet<_>>::new();
        if let Some(row) = self.rows.get(&(slot, word)) {
            for (t, room, keys) in row {
                // Never derive a port from a mention of the query's two participants.
                if (t.0 == query[0] && t.2 == query[2]) || (t.2 == query[0] && t.0 == query[2]) {
                    continue;
                }
                for &key in keys {
                    let df =
                        self.df[&key].max(graph.id(key.1).map_or(0, |id| graph.df[id] as usize));
                    if df * 20 < self.docs {
                        sources.entry(key).or_default().insert(*room);
                    }
                }
            }
        }
        let weights = sources
            .iter()
            .map(|(&k, rooms)| {
                let df = self.df[&k].max(graph.id(k.1).map_or(0, |id| graph.df[id] as usize));
                let idf = ((self.docs as f64 + 1.) / (df as f64 + 1.)).ln();
                (k, (rooms.len() as f64).sqrt() * idf)
            })
            .collect();
        (weights, sources)
    }

    pub fn infer<'r>(
        &self,
        graph: &Graph<'_>,
        domains: &Controller,
        frames: impl Iterator<Item = RoleFrame<'r>> + Clone,
        a: &str,
        v: &str,
        b: &str,
    ) -> Result<Projected, Rejected> {
        let mut rejected = Rejected::default();
        if a == b {
            return Err(rejected);
        }
        let [left, right] = if a < b { [a, b] } else { [b, a] };
        let mut best: Option<Projected> = None;
        for (subject, object) in [(left, right), (right, left)] {
            let query = [subject, v, object];
            let orientation = if subject == a { 1. } else { -1. };
            let query_ports =
                std::array::from_fn::<_, 3, _>(|i| self.profile(i, query[i], query, graph));
            // A candidate can only come from an actually taught role in this room.
            for room in frames.clone() {
                let mut slots = Vec::new();
                for (i, &word) in query.iter().enumerate() {
                    let w = room.roles(i);
                    if let Some(&(x, _)) = w.get(word) {
                        slots.push(Slot {
                            center: x,
                            leave_one: vec![],
                            peers: vec![],
                            exact: true,
                        });
                        continue;
                    }
                    let Some(id) = graph.id(word) else {
                        rejected.interface += 1;
                        break;
                    };
                    let (query_p, query_sources) = &query_ports[i];
                    if query_p.is_empty() {
                        rejected.interface += 1;
                        break;
                    }
                    let mut peers = Vec::new();
                    for (&peer, &(vector, fact)) in &w {
                        if query.contains(&peer) {
                            continue;
                        }
                        let (peer_p, peer_sources) = self.profile(i, peer, query, graph);
                        let (fit, shared) = support(query_p, &peer_p, i);
                        if fit < FIT {
                            continue;
                        }
                        let Some(delta) = graph
                            .id(peer)
                            .and_then(|p| domains.role_distance(graph, id, p))
                            .filter(|&d| same_domain(d))
                        else {
                            rejected.domain += 1;
                            continue;
                        };
                        let docs = |sources: &BTreeMap<_, BTreeSet<_>>| {
                            shared
                                .iter()
                                .flat_map(|k| sources[k].iter().copied())
                                .collect()
                        };
                        let q = docs(query_sources);
                        let p = docs(&peer_sources);
                        peers.push(Peer {
                            word: peer,
                            vector,
                            fit,
                            delta,
                            query_docs: q,
                            peer_docs: p,
                            shared,
                            source: fact,
                        });
                    }
                    let Some(slot) = corroborate(peers) else {
                        rejected.interface += 1;
                        break;
                    };
                    slots.push(slot);
                }
                let Ok(slots) = <[Slot<'_>; 3]>::try_from(slots) else {
                    continue;
                };
                if slots.iter().all(|s| s.exact) {
                    continue;
                }
                let Some((s, spread, checks)) = stable(&slots) else {
                    rejected.leave_one += 1;
                    continue;
                };
                let s = orientation * s;
                if best
                    .as_ref()
                    .is_some_and(|x| x.score.signum() != s.signum())
                {
                    rejected.conflict = true;
                    return Err(rejected);
                }
                if best.as_ref().is_none_or(|x| s.abs() > x.score.abs()) {
                    let mut proof = Vec::new();
                    for (slot, name) in slots.iter().zip(query) {
                        if slot.exact {
                            proof.push(format!("{name} 原房精确角色"));
                        }
                        for p in &slot.peers {
                            proof.push(format!("{name}→{} fit={:.3} Δ={:.3} 接口={:?} 课本房={:?}/{:?} 封存三元组={:?}", p.word, p.fit, p.delta, p.shared, p.query_docs, p.peer_docs, p.source));
                        }
                    }
                    best = Some(Projected {
                        score: s,
                        trace: format!(
                            "物理房#{}；{}；留一 {checks} 次、最大分差 {spread:.3}",
                            room.id,
                            proof.join("；")
                        ),
                    });
                }
            }
        }
        best.ok_or(rejected)
    }
}

fn different_documents(a: &BTreeSet<usize>, b: &BTreeSet<usize>) -> bool {
    a.iter().any(|x| b.iter().any(|y| x != y))
}

fn corroborate(mut peers: Vec<Peer<'_>>) -> Option<Slot<'_>> {
    peers.sort_by(|a, b| b.fit.total_cmp(&a.fit).then(a.word.cmp(b.word)));
    // Keep every qualifying peer, so disagreeing qualified peers cannot be cherry-picked away.
    // Each retained peer needs a distinct observation jointly with at least one other peer.
    let keep = (0..peers.len())
        .map(|i| {
            peers.iter().enumerate().any(|(j, p)| {
                i != j
                    && p.source != peers[i].source
                    && different_documents(&p.query_docs, &peers[i].query_docs)
                    && different_documents(&p.peer_docs, &peers[i].peer_docs)
            })
        })
        .collect::<Vec<_>>();
    peers = peers
        .into_iter()
        .zip(keep)
        .filter_map(|(p, yes)| yes.then_some(p))
        .collect();
    if peers.len() < 2 {
        return None;
    }
    let projection = |skip| {
        sphere(
            peers
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i) != skip)
                .map(|(_, p)| (p.fit, p.vector)),
        )
    };
    let center = projection(None)?;
    let leave_one = (0..peers.len())
        .map(|i| projection(Some(i)))
        .collect::<Option<Vec<_>>>()?;
    Some(Slot {
        center,
        leave_one,
        peers,
        exact: false,
    })
}

fn stable(slots: &[Slot<'_>; 3]) -> Option<(f64, f64, usize)> {
    let center = std::array::from_fn(|i| slots[i].center);
    let high = score(center);
    // Canonical routing supplies the sign; this orientation itself must have positive support.
    if high <= MARGIN || !high.is_finite() {
        return None;
    }
    assert!((high + score([center[2], center[1], center[0]])).abs() < 1e-12);
    let mut spread: f64 = 0.0;
    let mut checks = 0;
    for (i, slot) in slots.iter().enumerate() {
        let n = norm3(slot.center);
        for &without in &slot.leave_one {
            checks += 1;
            let mut trial = center;
            trial[i] = without;
            let low = score(trial);
            spread = spread.max((high - low).abs());
            if !low.is_finite()
                || low <= MARGIN
                || dot3(slot.center, without) / n < 0.75
                || spread > MAX_SPREAD
            {
                return None;
            }
        }
    }
    (checks >= 2).then_some((high, spread, checks))
}

// The projection has no trainable parameters. Audit derivatives of the effective weights
// through normalization and the score, including each of the three possible projected roles.
pub(super) fn gradient_error() -> f64 {
    let weights = [0.5, 0.8];
    let peers = [[0.9, 0.2, 0.4], [0.6, 0.1, 0.3]];
    let fixed = [[0.3, 0.8, 0.2], [0.2, 0.3, 1.], [0.4, 1., 0.2]];
    let raw = add3(scale3(peers[0], weights[0]), scale3(peers[1], weights[1]));
    let unit = scale3(raw, 1. / norm3(raw));
    let mut max: f64 = 0.;
    for (slot, gs) in [
        cross3(fixed[2], fixed[1]),
        cross3(fixed[0], fixed[2]),
        cross3(fixed[1], fixed[0]),
    ]
    .into_iter()
    .enumerate()
    {
        let dx = scale3(sub3(gs, scale3(unit, dot3(unit, gs))), 1. / norm3(raw));
        let eval = |w: [f64; 2]| {
            let mut trial = fixed;
            trial[slot] = sphere(w.into_iter().zip(peers)).unwrap();
            score(trial)
        };
        for j in 0..2 {
            let mut plus = weights;
            let mut minus = weights;
            plus[j] += 1e-6;
            minus[j] -= 1e-6;
            let err = ((eval(plus) - eval(minus)) / 2e-6 - dot3(dx, peers[j])).abs();
            max = max.max(if err.is_finite() { err } else { f64::INFINITY });
        }
    }
    max
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_projection_routes_real_profiles_and_rejects_missing_evidence() {
        use crate::domain_mining::{cohesion::DomainRoom, lexicon::SelfMinedLexicon};
        use crate::school_grade1::TextbookMemoryOrgan1;
        let mut memory = TextbookMemoryOrgan1::new(1);
        memory.store_lesson_line("甲 乙 丙 丁");
        let graph = Graph::build(&memory);
        let ids = ["甲", "乙", "丙", "丁"].map(|x| graph.id(x).unwrap());
        let domains = Controller::new(&graph, vec![DomainRoom::projection_fixture(&graph, ids)]);
        assert!(same_domain(
            domains.role_distance(&graph, ids[0], ids[1]).unwrap()
        ));
        let mut corpus = TextbookMemoryOrgan1::new(2);
        let lexicon = SelfMinedLexicon::mine([]);
        for _ in 0..200 {
            corpus.store_lesson_line("课堂安静。");
        }
        // Supply two distinguishable ports in independent source rooms.
        for text in [
            "甲把钟敲响了。",
            "甲把门撞开了。",
            "乙把锣敲响了。",
            "丙把窗撞开了。",
        ] {
            corpus.store_lesson_line(text);
        }
        let profiles = Mining::scan(&corpus, &lexicon, &graph, |_, text| {
            let (a, rest) = text.split_once('把')?;
            let mut chars = rest.chars();
            let b = chars.next()?.to_string();
            Some((a.into(), chars.as_str().strip_suffix('了')?.into(), b))
        });
        let roles = Roles::build(&profiles, corpus.rooms.len());
        let original = crate::school_grade4::causal_rooms::MultiCausal3DRooms::default();
        let mut physics = crate::school_grade4::causal_rooms::ReviewPhysics::new(&original);
        physics.projection_fixture(&[
            ("乙", "压紧", "按钮", [1., 0.05, 0.]),
            ("丙", "压紧", "按钮", [1., -0.05, 0.]),
        ]);
        let bits = physics.bits();
        let a = roles
            .infer(
                &graph,
                &domains,
                physics.role_frames(),
                "甲",
                "压紧",
                "按钮",
            )
            .unwrap();
        let b = roles
            .infer(
                &graph,
                &domains,
                physics.role_frames(),
                "按钮",
                "压紧",
                "甲",
            )
            .unwrap();
        assert!(a.trace.contains("留一 2 次"));
        assert_eq!(a.score.to_bits(), (-b.score).to_bits());
        assert!(roles
            .infer(
                &graph,
                &domains,
                physics.role_frames(),
                "玻璃",
                "凝结",
                "月光"
            )
            .is_err());
        assert_eq!(physics.bits(), bits);
    }

    #[test]
    fn two_independent_witnesses_are_required_and_no_evidence_returns_unknown() {
        let source_a = ("甲".into(), "动".into(), "丙".into());
        let source_b = ("乙".into(), "动".into(), "丙".into());
        let peer = |word, vector, q, p, source| Peer {
            word,
            vector,
            fit: 0.8,
            delta: 0.1,
            shared: vec![(2, "动")],
            query_docs: BTreeSet::from([q]),
            peer_docs: BTreeSet::from([p]),
            source,
        };
        let a = || peer("甲", [1., 0., 0.], 1, 3, &source_a);
        let b = || peer("乙", [0.9, 0.1, 0.], 2, 4, &source_b);
        assert!(corroborate(vec![a()]).is_none());
        let mut duplicated = b();
        duplicated.query_docs = BTreeSet::from([1]);
        assert!(corroborate(vec![a(), duplicated]).is_none());
        let slot = corroborate(vec![a(), b()]).unwrap();
        let exact = |center| Slot {
            center,
            leave_one: Vec::new(),
            peers: Vec::new(),
            exact: true,
        };
        assert!(
            stable(&[slot, exact([0., 0., 1.]), exact([0., 1., 0.])])
                .unwrap()
                .0
                > 0.9
        );
    }

    #[test]
    fn projections_keep_sign_and_reject_cross_domain_and_disagreeing_peers() {
        assert!(same_domain(0.549));
        assert!(!same_domain(0.55));
        assert!(!same_domain(1.));
        let exact = |x| Slot {
            center: x,
            leave_one: vec![],
            peers: vec![],
            exact: true,
        };
        let peer = |y| Slot {
            center: [1., 0., 0.],
            leave_one: vec![[1., 0., 0.], y],
            peers: vec![],
            exact: false,
        };
        let query = |x| [peer(x), exact([0., 0., 1.]), exact([0., 1., 0.])];
        let s = stable(&query([1., 0., 0.])).unwrap().0;
        assert_eq!(s, -score([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]));
        assert!(stable(&query([-1., 0., 0.])).is_none());
        assert!(gradient_error() < 1e-7);
    }
}
