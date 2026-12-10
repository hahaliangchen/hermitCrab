//! A frozen relation register over concrete, reversible role bindings.
use std::collections::{BTreeMap, BTreeSet};

use super::bezier_thought::{at, weights, Point};
use super::hippo_generator::{
    self, AssembledUtterance, AssemblyMode, HabitChunkAssembler, HippocampalHabitBank, StepBinding,
};
use crate::domain_mining::{
    cohesion::{mine, Graph},
    controller::{Controller, Outcome},
    lexicon::{SelfMinedLexicon, TokenView},
    sandbox,
};
use crate::math3d::{dot3, norm3, unit3};
use crate::school_grade1::{add3, scale3, sub3, TextbookMemoryOrgan1};
use crate::school_grade4::{audit::MemoryPrefix, Grade4Frozen};
use crate::self_review::{
    oriented_causal::OrientedRooms,
    physical_sensory::{PhysicalSensoryOrgan, Sense},
    science_corpus::ScienceCorpus,
    teacher::{AutomatedTeacher, Feedback, Teacher},
};

struct ObjectiveWord {
    text: String,
    coord: Point,
    phi: Sense,
}

#[derive(Clone)]
struct ConcreteBinding {
    words: [usize; 3],
    room: usize,
    slots: [Point; 3],
}

struct AbstractRelationNode {
    coord: Point,
    bindings: Vec<ConcreteBinding>,
    phys_signature: Sense,
}

struct RelationRegister {
    words: Vec<ObjectiveWord>,
    ids: BTreeMap<String, usize>,
    nodes: Vec<AbstractRelationNode>,
    neighbors: Vec<Vec<usize>>,
}

type BindingRow<'a> = (usize, [&'a str; 3], [Point; 3]);

impl RelationRegister {
    fn fold<'a>(
        rows: impl IntoIterator<Item = BindingRow<'a>>,
        memory: &TextbookMemoryOrgan1,
        sense: &PhysicalSensoryOrgan,
    ) -> Self {
        let mut out = Self {
            words: Vec::new(),
            ids: BTreeMap::new(),
            nodes: Vec::new(),
            neighbors: Vec::new(),
        };
        let mut grouped = BTreeMap::<_, Vec<ConcreteBinding>>::new();
        for (room, names, slots) in rows {
            let words = std::array::from_fn(|i| {
                *out.ids.entry(names[i].into()).or_insert_with(|| {
                    let coord = memory
                        .word_to_id
                        .get(names[i])
                        .and_then(|&wid| {
                            let observed = memory.postings[wid as usize]
                                .iter()
                                .map(|&(_, x)| x)
                                .fold([0.; 3], add3);
                            (norm3(observed) > 1e-10).then(|| unit3(observed))
                        })
                        .unwrap_or_else(|| unit3(slots[i]));
                    out.words.push(ObjectiveWord {
                        text: names[i].into(),
                        coord,
                        phi: sense.profile(names[i]),
                    });
                    out.words.len() - 1
                })
            });
            grouped
                .entry(words[1])
                .or_default()
                .push(ConcreteBinding { words, room, slots });
        }
        for bindings in grouped.into_values() {
            if bindings.len() < 2 {
                continue;
            }
            let inv = 1. / bindings.len() as f64;
            let coord = scale3(
                bindings
                    .iter()
                    .map(|b| {
                        scale3(
                            b.words
                                .map(|i| out.words[i].coord)
                                .into_iter()
                                .fold([0.; 3], add3),
                            1. / 3.,
                        )
                    })
                    .fold([0.; 3], add3),
                inv,
            );
            let phys_signature = std::array::from_fn(|d| {
                bindings
                    .iter()
                    .map(|b| out.words[b.words[0]].phi[d] - out.words[b.words[2]].phi[d])
                    .sum::<f64>()
                    * inv
            });
            out.nodes.push(AbstractRelationNode {
                coord,
                bindings,
                phys_signature,
            });
        }
        // Only observed concrete ports can connect two abstract nodes.
        let ports = out
            .nodes
            .iter()
            .map(|r| {
                r.bindings
                    .iter()
                    .flat_map(|b| [b.words[0], b.words[2]])
                    .collect::<BTreeSet<_>>()
            })
            .collect::<Vec<_>>();
        out.neighbors = ports
            .iter()
            .enumerate()
            .map(|(i, p)| {
                ports
                    .iter()
                    .enumerate()
                    .filter_map(|(j, q)| (i != j && !p.is_disjoint(q)).then_some(j))
                    .collect()
            })
            .collect();
        out
    }

    fn coord_bits(&self) -> Vec<[u64; 3]> {
        self.nodes
            .iter()
            .map(|r| r.coord.map(f64::to_bits))
            .collect()
    }

    fn resonance(
        &self,
        r: &AbstractRelationNode,
        binding: &ConcreteBinding,
        role: usize,
        cue: usize,
    ) -> f64 {
        let [a, _, b] = binding.words.map(|i| &self.words[i]);
        let source = unit3(binding.slots[role]);
        let target = unit3(
            r.bindings
                .iter()
                .filter(|p| p.room == binding.room)
                .map(|p| p.slots[role])
                .fold([0.; 3], add3),
        );
        let role_fit = dot3(source, target).max(0.).powi(2);
        let context_fit = dot3(
            unit3(self.words[cue].coord),
            unit3(self.words[binding.words[role]].coord),
        )
        .max(0.)
        .powi(2);
        let delta: Sense = std::array::from_fn(|d| a.phi[d] - b.phi[d]);
        let agreement = delta
            .into_iter()
            .zip(r.phys_signature)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        if agreement < 0. {
            0.0
        } else {
            role_fit * context_fit * (1. + agreement)
        }
    }

    fn unfold_grounded(
        &self,
        chain: &RelationBezierChain,
        context_words: [&str; 2],
        assembler: &HabitChunkAssembler<'_>,
    ) -> Option<(&ConcreteBinding, AssembledUtterance)> {
        let node = self.nodes.get(chain.endpoint)?;
        let cue = context_words.map(|w| self.ids.get(w).copied());
        let [Some(a), Some(b)] = cue else {
            return None;
        };
        let binding = node
            .bindings
            .iter()
            .filter(|c| c.words[0] == a && c.words[2] == b)
            .map(|c| {
                (
                    c,
                    self.resonance(node, c, 0, a) * self.resonance(node, c, 2, b),
                )
            })
            .filter(|p| p.1 > 0.)
            .max_by(|x, y| x.1.total_cmp(&y.1))?
            .0;
        let [actor, verb, patient] = binding.words.map(|i| self.words[i].text.as_str());
        let utterance = assembler.assemble_single(&StepBinding {
            actor,
            verb,
            patient,
            target_coord: node.coord,
            cross_domain_delta: 0.0,
            grounded: true,
        })?;
        Some((binding, utterance))
    }

    fn unfold_triple(
        &self,
        actor: &str,
        verb: &str,
        patient: &str,
        cross_domain_delta: f64,
        assembler: &HabitChunkAssembler<'_>,
    ) -> Option<AssembledUtterance> {
        if !cross_domain_delta.is_finite() || cross_domain_delta >= 0.55 {
            return None;
        }
        let (&a, &v, &b) = (
            self.ids.get(actor)?,
            self.ids.get(verb)?,
            self.ids.get(patient)?,
        );
        let node = self.nodes.iter().find(|n| {
            n.bindings
                .iter()
                .any(|c| c.words == [a, v, b] && self.resonance(n, c, 0, a) * self.resonance(n, c, 2, b) > 0.)
        })?;
        assembler.assemble_single(&StepBinding {
            actor,
            verb,
            patient,
            target_coord: node.coord,
            cross_domain_delta,
            grounded: true,
        })
    }

    fn unfold_chain(
        &self,
        chain: &RelationBezierChain,
        assembler: &HabitChunkAssembler<'_>,
    ) -> Option<(Vec<String>, AssembledUtterance)> {
        if chain.path.len() < 3 {
            return None;
        }
        let step_nodes = &chain.path[..chain.path.len() - 1];
        let shares_port = |x: &ConcreteBinding, y: &ConcreteBinding| {
            x.words[0] == y.words[0]
                || x.words[0] == y.words[2]
                || x.words[2] == y.words[0]
                || x.words[2] == y.words[2]
        };

        // Select a concrete closed binding sequence along the abstract Bezier relation loop.
        let mut best: Option<(usize, Vec<(usize, &ConcreteBinding)>)> = None;
        if step_nodes.len() == 3 {
            let [n0, n1, n2] = [step_nodes[0], step_nodes[1], step_nodes[2]];
            for b0 in &self.nodes[n0].bindings {
                for b1 in &self.nodes[n1].bindings {
                    if !shares_port(b0, b1) {
                        continue;
                    }
                    for b2 in &self.nodes[n2].bindings {
                        if !shares_port(b1, b2) {
                            continue;
                        }
                        let closes_root = shares_port(b2, b0);
                        let shared_actors = usize::from(b0.words[0] == b1.words[0])
                            + usize::from(b1.words[0] == b2.words[0])
                            + usize::from(b2.words[0] == b0.words[0]);
                        let score = usize::from(closes_root) * 10 + shared_actors * 3 + 1;
                        if best.as_ref().is_none_or(|(s, _)| score > *s) {
                            best = Some((score, vec![(n0, b0), (n1, b1), (n2, b2)]));
                        }
                    }
                }
            }
        }
        if best.is_none() && step_nodes.len() >= 2 {
            let [n0, n1] = [step_nodes[0], step_nodes[1]];
            for b0 in &self.nodes[n0].bindings {
                for b1 in &self.nodes[n1].bindings {
                    if shares_port(b0, b1) {
                        let score = usize::from(b0.words[0] == b1.words[0]) * 3 + 1;
                        if best.as_ref().is_none_or(|(s, _)| score > *s) {
                            best = Some((score, vec![(n0, b0), (n1, b1)]));
                        }
                    }
                }
            }
        }

        let (_, picked) = best?;
        let mut labels = Vec::with_capacity(picked.len());
        let mut bindings = Vec::with_capacity(picked.len());
        for (nid, b) in picked {
            let [actor, verb, patient] = b.words.map(|i| self.words[i].text.as_str());
            labels.push(format!("{actor}/{verb}/{patient}"));
            bindings.push(StepBinding {
                actor,
                verb,
                patient,
                target_coord: self.nodes[nid].coord,
                cross_domain_delta: 0.0,
                grounded: true,
            });
        }
        let utterance = assembler.assemble_chain(&bindings, self.nodes[step_nodes[0]].coord)?;
        Some((labels, utterance))
    }

    fn unfold_associative(
        &self,
        node: usize,
        partial_cue: (usize, &str),
        cross_domain_delta: f64,
    ) -> Expansion<'_> {
        let (role, cue) = partial_cue;
        if !cross_domain_delta.is_finite() || cross_domain_delta >= 0.55 {
            return Expansion {
                structural: true,
                candidates: vec![],
                attribute: 0.0,
            };
        }
        let Some(&cue) = self.ids.get(cue) else {
            return Expansion::default();
        };
        let Some(r) = self.nodes.get(node).filter(|_| role == 0 || role == 2) else {
            return Expansion::default();
        };
        let mut ranked = BTreeMap::<usize, f64>::new();
        for binding in r.bindings.iter().filter(|c| c.words[role] == cue) {
            let score = self.resonance(r, binding, role, cue);
            if score > 0. {
                let row = ranked.entry(binding.words[2 - role]).or_default();
                *row = row.max(score);
            }
        }
        let mut candidates = ranked
            .into_iter()
            .map(|(i, s)| (self.words[i].text.as_str(), s))
            .collect::<Vec<_>>();
        candidates.sort_by(|(w, a), (v, b)| b.total_cmp(a).then(w.cmp(v)));
        candidates.truncate(5);
        let attribute = candidates.first().map_or(0., |x| x.1);
        Expansion {
            structural: true,
            candidates,
            attribute,
        }
    }
}

#[derive(Default)]
struct Expansion<'a> {
    structural: bool,
    candidates: Vec<(&'a str, f64)>,
    attribute: f64,
}

#[derive(Clone)]
struct RelationBezierChain {
    endpoint: usize,
    path: Vec<usize>,
    controls: Vec<Point>,
    sample: Vec<Point>,
    cost: f64,
}

impl RelationBezierChain {
    fn close(reg: &RelationRegister, root: usize, goal: usize) -> Option<(Self, usize)> {
        if root == goal || !reg.neighbors[goal].contains(&root) {
            return None;
        }
        let mut pool = Vec::new();
        for &middle in &reg.neighbors[root] {
            if middle == goal || !reg.neighbors[middle].contains(&goal) {
                continue;
            }
            // Goal is the last reasoning step; the fourth point verifies return to the root.
            let path = vec![root, middle, goal, root];
            let controls = path
                .iter()
                .map(|&id| reg.nodes[id].coord)
                .collect::<Vec<_>>();
            let sample = (0..=16)
                .map(|i| at(&controls, &weights(3, i as f64 / 16.)))
                .collect::<Vec<_>>();
            let closure = norm3(sub3(sample[0], sample[16]));
            let length = sample
                .windows(2)
                .map(|w| norm3(sub3(w[1], w[0])))
                .sum::<f64>();
            let bend = sample
                .windows(3)
                .map(|w| norm3(add3(sub3(w[2], scale3(w[1], 2.)), w[0])))
                .sum::<f64>();
            if closure > 1e-12 || length < 1e-9 {
                continue;
            }
            pool.push(Self {
                endpoint: goal,
                path,
                controls,
                sample,
                cost: closure + bend / length,
            });
        }
        let count = pool.len();
        // Only interior intersections count; the shared root is not consensus evidence.
        let mut consensus = vec![0.; count];
        for (i, a) in pool.iter().enumerate() {
            for (j, b) in pool.iter().enumerate().skip(i + 1) {
                let mut best = f64::INFINITY;
                for (i0, p) in a.sample.iter().enumerate().skip(4).take(9) {
                    for (j0, q) in b.sample.iter().enumerate().skip(4).take(9) {
                        if i0.abs_diff(j0) > 3 {
                            continue;
                        }
                        best = best.min(norm3(sub3(*p, *q)));
                    }
                }
                let hit = (1. - best / 0.10).max(0.).powi(2);
                consensus[i] += hit;
                consensus[j] += hit;
            }
        }
        for (candidate, evidence) in pool.iter_mut().zip(consensus) {
            candidate.cost /= 1. + evidence / count.max(1) as f64;
        }
        pool.into_iter()
            .min_by(|a, b| a.cost.total_cmp(&b.cost).then(a.path.cmp(&b.path)))
            .map(|a| (a, count))
    }
}

fn sandbox_bridge() -> Result<(f64, Vec<String>, Point), String> {
    let mut memory = TextbookMemoryOrgan1::new(0x444d);
    for &line in sandbox::LINES {
        memory.store_lesson_line(line);
    }
    let lex = SelfMinedLexicon::mine(memory.rooms.iter().map(|r| r.text.as_str()));
    let view = TokenView::build(&memory, &lex);
    let g = Graph::macro_graph(&memory, &view, &lex.paradigms(&view));
    let c = Controller::new(&g, mine(&g).0);
    let (a, b) = (
        g.id("橘子").ok_or("missing sandbox source")?,
        g.id("手机").ok_or("missing sandbox destination")?,
    );
    let bridge = c.probe(&g, a, b);
    if !matches!(bridge.outcome, Outcome::Closed) {
        return Err("missing verified analogy bridge".into());
    }
    let delta = bridge
        .distance
        .ok_or("missing analogy domain distance")?
        .delta;
    let anchors = bridge.anchors.iter().map(|&i| g.name(i).into()).collect();
    let target = c.rooms[bridge.rooms[bridge.rooms.len() - 1]]
        .position(&g, b)
        .ok_or("missing target coordinate")?;
    Ok((delta, anchors, target))
}

pub(super) fn audit(frozen: &Grade4Frozen) -> Result<(), Box<dyn std::error::Error>> {
    let corpus = ScienceCorpus::load(frozen.memory())?.with_commonsense()?;
    let mut sense = corpus.physical_profiles(frozen, false)?;
    let Feedback::DemonstrateIndependentCausal(teacher) = AutomatedTeacher.directions() else {
        return Err("no independent relation curriculum".into());
    };
    let elementary = Grade4Frozen::elementary_directions();
    let trusted = elementary
        .iter()
        .chain(teacher.iter().flatten())
        .cloned()
        .collect();
    frozen.screen_review_inputs(&trusted, &BTreeSet::new())?;
    sense.teach(&trusted)?;
    let mut rooms = OrientedRooms::default();
    rooms.teach(&elementary)?;
    for lesson in teacher {
        rooms.teach(&lesson)?;
    }
    let register = RelationRegister::fold(
        rooms
            .bindings()
            .map(|(room, t, slots)| (room, [t.0.as_str(), t.1.as_str(), t.2.as_str()], slots)),
        &corpus.memory,
        &sense,
    );
    let before = register.coord_bits();
    let mut routes = Vec::new();
    for (root, adjacent) in register.neighbors.iter().enumerate() {
        for &goal in adjacent {
            if let Some((chain, n)) = RelationBezierChain::close(&register, root, goal) {
                routes.push((chain, n));
            }
        }
    }
    let searched = routes.iter().map(|r| r.1).sum::<usize>();
    for round in 1.. {
        let before_count = routes.len();
        routes.sort_by(|(a, _), (b, _)| a.cost.total_cmp(&b.cost).then(a.path.cmp(&b.path)));
        let mut distinct: Vec<(RelationBezierChain, usize)> = Vec::new();
        for (chain, count) in routes.drain(..) {
            // Do not combine paths with different concrete anchor sequences merely
            // because two sampled points touch. Only whole-track duplicates can retire.
            if !distinct.iter().any(|(other, _)| {
                chain.path == other.path
                    && chain
                        .sample
                        .iter()
                        .zip(&other.sample)
                        .all(|(&p, &q)| norm3(sub3(p, q)) < 1e-9)
            }) {
                distinct.push((chain, count));
            }
        }
        routes = distinct;
        let removed = before_count - routes.len();
        println!(
            "[REL round {round}] candidates={searched} active={} retired={removed}",
            routes.len()
        );
        if removed == 0 {
            break;
        }
    }
    let (delta, anchors, target) = sandbox_bridge()?;
    let hippo_grad = hippo_generator::gradient_error();
    println!("[HIPPO gradient] {hippo_grad:.3e}");
    if !hippo_grad.is_finite() || hippo_grad >= 1e-7 {
        return Err("HIPPO chunk score head finite-difference gate failed".into());
    }
    let corpus_prefix = MemoryPrefix::capture(&corpus.memory);
    let habit_bank = HippocampalHabitBank::mine(&corpus.memory, |r| corpus.source(r));
    corpus_prefix.verify(&corpus.memory)?;
    println!(
        "[HIPPO bank] scanned_rooms={} anchor_chunks={} left_halves={} right_halves={} verb_frames={} (read-only, 0 bits modified)",
        habit_bank.scanned_rooms,
        habit_bank.anchor_chunk_count(),
        habit_bank.left_half_count(),
        habit_bank.right_half_count(),
        habit_bank.verb_frame_count()
    );
    let assembler = HabitChunkAssembler::new(&habit_bank);

    let mut counts = [0; 3];
    let mut hippo_counts = [0usize; 2];
    let mut mode_counts = [0usize; 3]; // [direct_frame, half_stitch, borrowed_3d]
    let mut printed_hippo_unfolds = BTreeSet::<(String, String, String)>::new();
    for (chain, _) in &routes {
        assert_eq!(
            chain.controls,
            chain
                .path
                .iter()
                .map(|&i| register.nodes[i].coord)
                .collect::<Vec<_>>()
        );
        for binding in &register.nodes[chain.endpoint].bindings {
            counts[0] += 1;
            let [a, v, b] = binding.words.map(|i| register.words[i].text.as_str());
            let Some((decoded, utterance)) =
                register.unfold_grounded(chain, [a, b], &assembler)
            else {
                println!("[HIPPO miss] fold={a}/{v}/{b} path={:?}", chain.path);
                continue;
            };
            assert_eq!(decoded.words, binding.words);
            counts[1] += 1;
            hippo_counts[0] += 1;
            hippo_counts[1] += usize::from(utterance.closed_loop_ok);
            match utterance.frames[0].mode {
                AssemblyMode::DirectFrame => mode_counts[0] += 1,
                AssemblyMode::HalfStitch => mode_counts[1] += 1,
                AssemblyMode::Borrowed3d => mode_counts[2] += 1,
            }
            let local = register.unfold_associative(chain.endpoint, (0, a), 0.0);
            counts[2] += usize::from(local.candidates.iter().any(|(word, _)| *word == b));
            if counts[1] <= 12 {
                println!(
                    "[REL unfold] fold={a}/{v}/{b} room={} path={:?} controls={:?} cost={:.6} grounded=「{}」 associative={:?}",
                    binding.room, chain.path, chain.controls, chain.cost, utterance.text, local.candidates
                );
            }
            if printed_hippo_unfolds.len() < 12
                && printed_hippo_unfolds.insert((a.into(), v.into(), b.into()))
            {
                let f = &utterance.frames[0];
                let chunk_hint = utterance
                    .chunks
                    .first()
                    .map(|c| format!("{}:「{}」#{}", c.anchor, c.text, c.witness_room))
                    .unwrap_or_else(|| "none".into());
                let lr_rooms = match (f.left_witness_room, f.right_witness_room) {
                    (Some(l), Some(r)) => format!("L#{l}/R#{r}"),
                    (None, Some(r)) => format!("R#{r}"),
                    (Some(l), None) => format!("L#{l}"),
                    (None, None) => format!("#{}", f.witness_room),
                };
                println!(
                    "[HIPPO unfold] fold={a}/{v}/{b} mode={} frame={}({} support={} borrowed={} score={:.3}) witness={} 「{}」 chunk={} relu2={:.4} assembled=「{}」 closed_loop={}",
                    f.mode.label(),
                    f.pattern,
                    f.verb,
                    f.support,
                    f.borrowed,
                    f.score,
                    lr_rooms,
                    f.witness_text,
                    chunk_hint,
                    utterance.resonance_score,
                    utterance.text,
                    if utterance.closed_loop_ok { "ok" } else { "fail" }
                );
            }
        }
    }

    let mut printed_chains = 0usize;
    let mut seen_chain_texts = BTreeSet::new();
    for (chain, _) in &routes {
        if let Some((steps, utterance)) = register.unfold_chain(chain, &assembler) {
            if printed_chains < 8 && seen_chain_texts.insert(utterance.text.clone()) {
                printed_chains += 1;
                println!(
                    "[HIPPO chain] path={:?} steps={:?} witness_rooms={:?} assembled=「{}」 root_attn={:.4} closed_loop={}",
                    chain.path,
                    steps,
                    utterance.witness_rooms,
                    utterance.text,
                    utterance.resonance_score,
                    if utterance.closed_loop_ok { "ok" } else { "fail" }
                );
            }
        }
    }
    if printed_hippo_unfolds.len() < 8 || printed_chains < 5 {
        return Err(format!(
            "insufficient hippocampal assembly traces: unfolds={} chains={}",
            printed_hippo_unfolds.len(),
            printed_chains
        )
        .into());
    }

    let blocked = register.unfold_associative(0, (0, "橘子"), delta);
    let blocked_chunk = assembler.assemble_single(&StepBinding {
        actor: "橘子",
        verb: "剥皮",
        patient: "手机",
        target_coord: target,
        cross_domain_delta: delta,
        grounded: true,
    });
    if !blocked.structural
        || !blocked.candidates.is_empty()
        || blocked.attribute.to_bits() != 0
        || blocked_chunk.is_some()
    {
        return Err("relation bridge leaked a concrete attribute".into());
    }
    let blocked_chunk_score: f64 = blocked_chunk.map_or(0.0, |u| u.resonance_score);
    let alien_cases = [
        ("琼玛", "菲索拉", "格涅鲁"),
        ("玻璃", "凝结", "月光"),
        ("火炉", "吹散", "衣服"),
        ("水滴", "烘干", "书页"),
    ];
    let mut abstained = 0usize;
    for (a, v, b) in alien_cases {
        let reg_res = register.unfold_triple(a, v, b, 0.0, &assembler);
        let direct_res = assembler.assemble_single(&StepBinding {
            actor: a,
            verb: v,
            patient: b,
            target_coord: [0.0; 3],
            cross_domain_delta: 0.0,
            grounded: false,
        });
        if reg_res.is_none() && direct_res.is_none() {
            abstained += 1;
        }
    }
    if abstained != alien_cases.len() || blocked_chunk_score.to_bits() != 0 {
        return Err("HIPPO guard failed cross-domain or alien/absurd abstention".into());
    }
    println!(
        "[REL cross] 橘子→手机 anchors={anchors:?} Δ={delta:.6} structure-only target={target:?}; 剥皮 / 酸甜 scores={:+.1}",
        blocked.attribute
    );
    println!(
        "[HIPPO guard] 橘子→手机 Δ={delta:.3} concrete_chunk_score={blocked_chunk_score:+.1} (剥皮/酸甜 blocked); alien/absurd={abstained}/{} abstained",
        alien_cases.len()
    );
    corpus_prefix.verify(&corpus.memory)?;
    let after = register.coord_bits();
    assert_eq!(before.len(), after.len());
    let max_flipped_bits = before
        .iter()
        .flatten()
        .zip(after.iter().flatten())
        .map(|(a, b)| (a ^ b).count_ones())
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_flipped_bits, 0,
        "sealed abstract relation coordinates changed"
    );
    if counts[0] == 0 || counts[1] == 0 || counts[2] == 0 {
        return Err("relation round-trip lacks real closed binding evidence".into());
    }
    println!(
        "[REL summary] words={} relations={} closed={} grounded={}/{} associative@5={}/{} max_flipped_bits={max_flipped_bits} overlap=0 hippo_assembled={}/{} hippo_closed_loop={}/{} direct_frame={}/{} half_stitch={}/{} borrowed_3d={}/{}",
        register.words.len(),
        before.len(),
        routes.len(),
        counts[1],
        counts[0],
        counts[2],
        counts[0],
        hippo_counts[0],
        counts[0],
        hippo_counts[1],
        counts[0],
        mode_counts[0],
        counts[0],
        mode_counts[1],
        counts[0],
        mode_counts[2],
        counts[0]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immutable_curve_and_both_inverse_modes() {
        let mut memory = TextbookMemoryOrgan1::new(71);
        for line in [
            "货船载着木箱。",
            "木船载着青菜。",
            "船工抬起木箱。",
            "渔夫抬起青菜。",
            "客船接走旅客。",
            "渔船接走船工。",
        ] {
            memory.store_lesson_line(line);
        }
        let bank = HippocampalHabitBank::mine(&memory, |_| 0);
        let assembler = HabitChunkAssembler::new(&bank);
        let sense = PhysicalSensoryOrgan::default();
        let slots = [[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]];
        let distinct = [[0., 1., 0.], [0., 0., 1.], [-1., 0., 0.]];
        let rows = [
            (0, ["小舟", "载着", "货物"], slots),
            (0, ["小舟", "载着", "渔网"], slots),
            (1, ["船工", "抬起", "渔网"], distinct),
            (1, ["船工", "抬起", "货物"], distinct),
            (0, ["小舟", "接走", "船工"], slots),
            (0, ["小舟", "接走", "旅客"], slots),
        ];
        let r = RelationRegister::fold(rows, &memory, &sense);
        let before = r.coord_bits();
        let goal = r
            .nodes
            .iter()
            .position(|n| r.words[n.bindings[0].words[1]].text == "载着")
            .unwrap();
        let root = (0..r.nodes.len()).find(|&i| i != goal).unwrap();
        let (chain, n) = RelationBezierChain::close(&r, root, goal).unwrap();
        assert!(n > 0);
        assert_eq!(chain.controls[1], r.nodes[chain.path[1]].coord);
        let (_, utterance) = r
            .unfold_grounded(&chain, ["小舟", "渔网"], &assembler)
            .unwrap();
        assert_eq!(utterance.text, "小舟载着渔网");
        assert!(utterance.closed_loop_ok);
        assert!(r
            .unfold_grounded(&chain, ["船工", "渔网"], &assembler)
            .is_none());
        let local = r.unfold_associative(goal, (0, "小舟"), 0.1);
        assert_eq!(local.candidates.len(), 2);
        let blocked = r.unfold_associative(goal, (0, "小舟"), 0.55);
        assert!(blocked.structural && blocked.candidates.is_empty());
        assert_eq!(blocked.attribute.to_bits(), 0);
        assert_eq!(before, r.coord_bits());
    }
}
