//! A small, inspectable cloze experiment. All lexical decisions come from raw text.
//! The two alternatives in a local 3D room are exchangeable, with no designated polarity.
use super::{backprop_real_sentence, RealRoom3D, MAX_SLOTS};
use crate::hippocampus::{HippocampusPrefix, SlimHippocampus};
use crate::math3d::{align_so3_single, dot3, mat3x3_mul_vec3, norm3, unit3, FastRng};
use crate::matrix81_learning_sim::Matrix81Workbench;
use crate::relation_inference_sim::Highway3x3;
use crate::school_grade1::{add3, scale3, sub3};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

pub(crate) mod events;

const LESSONS: &str = include_str!("../../../data/self_explanation.txt");
type Vector = [f64; 3];
type Pair = [String; 2];

fn clauses(s: &str) -> impl Iterator<Item = &str> {
    s.split(['，', '。', '；', '！', '？'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

#[derive(Default)]
struct Contexts {
    left: BTreeSet<Option<char>>,
    right: BTreeSet<Option<char>>,
    frames: BTreeSet<(String, String)>,
}

// Small-corpus counterpart of the flywheel's boundary-entropy filter. Retain
// overlapping spans: a segmentation decision must not erase a shared anchor.
fn reusable_spans(memory: &SlimHippocampus) -> BTreeMap<String, Contexts> {
    spans_from(memory.rooms.iter().map(|r| r.text.as_str()))
}

fn spans_from<'a>(lines: impl Iterator<Item = &'a str>) -> BTreeMap<String, Contexts> {
    let mut spans = BTreeMap::<String, Contexts>::new();
    for text in lines.flat_map(clauses) {
        let bounds: Vec<_> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain([text.len()])
            .collect();
        for (i, &start) in bounds.iter().enumerate() {
            for &end in bounds.iter().skip(i + 2) {
                let left = &text[..start];
                let right = &text[end..];
                let ctx = spans.entry(text[start..end].to_owned()).or_default();
                ctx.left.insert(left.chars().next_back());
                ctx.right.insert(right.chars().next());
                ctx.frames.insert((left.to_owned(), right.to_owned()));
            }
        }
    }
    spans.retain(|_, ctx| ctx.left.len() > 1 && ctx.right.len() > 1);
    spans
}

// Require two independent substitution frames. Prefer the reusable unit
// covering the most characters when several nested cuts describe the same split.
fn discover_pairs(spans: &BTreeMap<String, Contexts>) -> Vec<Pair> {
    let mut frames = BTreeMap::<_, Vec<&String>>::new();
    for (word, ctx) in spans {
        for frame in &ctx.frames {
            if frame.0.chars().count() + frame.1.chars().count() >= 2 {
                frames.entry(frame).or_default().push(word);
            }
        }
    }
    let mut support = BTreeMap::<Pair, usize>::new();
    for words in frames.values() {
        for (i, a) in words.iter().enumerate() {
            for b in &words[i + 1..] {
                *support.entry([(*a).clone(), (*b).clone()]).or_default() += 1;
            }
        }
    }
    let mut ranked: Vec<_> = support
        .into_iter()
        .filter(|(_, n)| *n >= 2)
        .map(|(p, _)| p)
        .collect();
    ranked.sort_by_cached_key(|p| {
        std::cmp::Reverse(
            p.iter()
                .map(|w| w.chars().count() * spans[w].frames.len())
                .sum::<usize>(),
        )
    });
    let mut accepted = Vec::<Pair>::new();
    for p in ranked {
        let nested = accepted.iter().any(|q| {
            p.iter()
                .all(|w| q.iter().any(|v| w.contains(v) || v.contains(w)))
        });
        if !nested {
            accepted.push(p);
        }
    }
    accepted
}

fn hits(words: &[String], text: &str) -> Vec<String> {
    let mut found: Vec<_> = words
        .iter()
        .flat_map(|w| text.match_indices(w).map(move |(pos, _)| (pos, w)))
        .collect();
    found.sort_by_key(|(pos, w)| (*pos, std::cmp::Reverse(w.len())));
    let mut end = 0;
    let mut out = Vec::new();
    for (pos, word) in found {
        if pos >= end {
            end = pos + word.len();
            out.push(word.clone());
        }
    }
    out
}

#[derive(Debug)]
struct Example<'a> {
    rid: usize,
    left: &'a str,
    dst: usize,
    value: String,
}

fn examples<'a>(memory: &'a SlimHippocampus, pairs: &[Pair]) -> Vec<Example<'a>> {
    let mut rows = Vec::new();
    for (rid, room) in memory.rooms.iter().enumerate() {
        let parts = clauses(&room.text).collect::<Vec<_>>();
        for window in parts.windows(2) {
            for (dst, p) in pairs.iter().enumerate() {
                if let [value] = hits(p, window[1]).as_slice() {
                    rows.push(Example {
                        rid,
                        left: window[0],
                        dst,
                        value: value.clone(),
                    });
                }
            }
        }
    }
    rows
}

#[derive(Clone, Debug)]
struct Link {
    rid: usize,
    src: usize,
    from: String,
    dst: usize,
    to: String,
}

struct Discovery {
    groups: Vec<Vec<String>>,
    links: Vec<Link>,
}

// Mine an additional input space when recurring spans predict a contrast
// without already belonging to a discovered pair. A span may participate
// in multiple spaces. Require independent attestations, not repeated lines.
fn discover_inputs(
    spans: &BTreeMap<String, Contexts>,
    pairs: &[Pair],
    rows: &[Example],
) -> Discovery {
    let mut groups: Vec<_> = pairs.iter().map(|p| p.to_vec()).collect();
    let mut links = Vec::new();
    for (dst, target) in pairs.iter().enumerate() {
        let incoming: Vec<_> = rows.iter().filter(|row| row.dst == dst).collect();
        for (src, p) in pairs.iter().enumerate() {
            if src == dst {
                continue;
            }
            let mut observed = Vec::new();
            for row in &incoming {
                if let [word] = hits(p, row.left).as_slice() {
                    observed.push(Link {
                        rid: row.rid,
                        src,
                        from: word.clone(),
                        dst,
                        to: row.value.clone(),
                    });
                }
            }
            if p.iter().all(|word| {
                observed
                    .iter()
                    .filter(|e| &e.from == word)
                    .map(|e| &e.to)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == 1
            }) && target
                .iter()
                .all(|word| observed.iter().any(|e| &e.to == word))
            {
                links.extend(observed);
            }
        }
        let mut candidates = Vec::new();
        for w in spans.keys() {
            let seen: Vec<_> = incoming.iter().filter(|r| r.left.contains(w)).collect();
            if seen.iter().map(|r| r.left).collect::<BTreeSet<_>>().len() < 2
                || seen.iter().any(|r| r.value != seen[0].value)
                || seen
                    .iter()
                    .any(|r| links.iter().any(|e| e.dst == dst && e.rid == r.rid))
            {
                continue;
            }
            candidates.push(w.clone());
        }
        // An ambiguous co-occurrence can only support a span already
        // independently observed without the competing fragments.
        let isolated: BTreeSet<_> = incoming
            .iter()
            .filter_map(|row| {
                let found = hits(&candidates, row.left);
                (found.len() == 1).then(|| found[0].clone())
            })
            .collect();
        candidates.retain(|w| isolated.contains(w));
        let src = groups.len();
        let mut assignments = Vec::new();
        for row in &incoming {
            let matched = hits(&candidates, row.left);
            if let [word] = matched.as_slice() {
                assignments.push(Link {
                    rid: row.rid,
                    src,
                    from: word.clone(),
                    dst,
                    to: row.value.clone(),
                });
            }
        }
        if target
            .iter()
            .all(|w| assignments.iter().any(|e| &e.to == w))
        {
            let words: BTreeSet<_> = assignments.iter().map(|e| e.from.clone()).collect();
            groups.push(words.into_iter().collect());
            links.extend(assignments);
        }
    }
    Discovery { groups, links }
}

// Only the temporary workbench gets repeated passes. Each example supervises
// the following clause, never a reverse copy of that clause into the input.
#[derive(Clone)]
struct Brain {
    context: ContextIndex,
    rooms: Vec<RealRoom3D>,
    links: Vec<Link>,
    paths: BTreeMap<(usize, usize), Highway3x3>,
    biases: Vec<Vector>,
    changes: Vec<Change>,
}

#[derive(Clone)]
struct Change {
    src: usize,
    via: usize,
    dst: usize,
    frame: String,
    subjects: BTreeSet<usize>,
    rotation: [[f64; 3]; 3],
    evidence: Vec<(usize, Vector, String)>,
}

fn train(
    memory: &SlimHippocampus,
    discovery: Discovery,
    rows: &[Example],
    seed: u64,
) -> Result<Brain, Box<dyn Error>> {
    let n = discovery.groups.len();
    if n > MAX_SLOTS {
        return Err(format!("local experiment exceeds {MAX_SLOTS} slots ({n})").into());
    }
    let mut rng = FastRng::new(seed);
    let mut rooms: Vec<_> = discovery
        .groups
        .into_iter()
        .enumerate()
        .map(|(id, words)| RealRoom3D::new_random(format!("R#{id}"), words, &mut rng))
        .collect();
    let mut wb = Matrix81Workbench::new(n);
    let mut biases = vec![[0.0; 3]; n];
    let mut attention = vec![0.0; n];
    for _ in 0..160 {
        for e in &discovery.links {
            let frame = [
                super::Occurrence::isolated(&e.from, e.src),
                super::Occurrence::isolated(&e.to, e.dst),
            ];
            attention[e.dst] = 1.0;
            backprop_real_sentence(
                &mut rooms,
                &mut wb,
                &mut biases,
                &frame,
                &attention,
                0.05,
                0.07,
                0.00035,
            );
            attention[e.dst] = 0.0;
        }
    }
    for room in &mut rooms {
        room.frozen = true;
    }
    let paths = wb
        .excavate_blocks(0.20)
        .0
        .into_iter()
        .map(|(dst, src, _, w)| {
            (
                (src, dst),
                Highway3x3 {
                    src_room: src,
                    dst_room: dst,
                    w,
                },
            )
        })
        .collect();
    let context = ContextIndex::from_memory(memory);
    let mut brain = Brain {
        context,
        rooms,
        links: discovery.links,
        paths,
        biases,
        changes: Vec::new(),
    };
    let snaps: Vec<_> = brain.rooms.iter().map(RealRoom3D::snapshot_bits).collect();
    for &(src, via) in brain.paths.keys() {
        let mut observations = BTreeMap::<(usize, String), Vec<_>>::new();
        for row in rows {
            if let Some((anchors, _, frame)) =
                ordered_anchors(&brain.context, memory, row.left, &brain.rooms[src].members)
            {
                if let Some((before, after)) = brain.states(src, via, &anchors[0], &anchors[1]) {
                    if before != after {
                        let delta = brain.difference(via, &before, &after);
                        observations.entry((row.dst, frame)).or_default().push((
                            row.rid,
                            delta,
                            row.value.clone(),
                        ));
                    }
                }
            }
        }
        for ((dst, frame), evidence) in observations {
            if via == dst || evidence.len() < 2 {
                continue;
            }
            wb.reset();
            attention[dst] = 1.0;
            for _ in 0..100 {
                for (_, delta, value) in &evidence {
                    let mut h = [0.0; 81];
                    h[via * 3..via * 3 + 3].copy_from_slice(delta);
                    h[dst * 3..dst * 3 + 3].copy_from_slice(&brain.rooms[dst].vectors[value]);
                    wb.train_frame_with_attention(
                        &h,
                        &[via, dst],
                        &attention,
                        0.05,
                        0.00035,
                        false,
                    );
                }
            }
            attention[dst] = 0.0;
            if wb.block_norm(dst, via) < 0.20 {
                continue;
            }
            let transfer = Highway3x3 {
                src_room: via,
                dst_room: dst,
                w: wb.slice_3x3(dst, via),
            };
            // One learned contrast axis per local room. The corresponding
            // displacement in the other room fixes a minimal SO(3) rotation.
            let axis = evidence[0].1;
            let rotation = align_so3_single(axis, transfer.apply(axis));
            if evidence.iter().all(|(_, direction, v)| {
                brain
                    .read(dst, mat3x3_mul_vec3(&rotation, *direction))
                    .as_ref()
                    == Some(v)
            }) {
                let subjects = evidence
                    .iter()
                    .filter_map(|(rid, _, _)| {
                        let clause = clauses(&memory.rooms[*rid].text).next()?;
                        brain
                            .context
                            .shared_prefix(clause)
                            .map(|s| s.chars().count())
                    })
                    .collect();
                brain.changes.push(Change {
                    src,
                    via,
                    dst,
                    frame,
                    subjects,
                    rotation,
                    evidence,
                });
            }
        }
    }
    if brain
        .rooms
        .iter()
        .zip(&snaps)
        .any(|(room, snap)| room.diff_bits(snap) != 0)
    {
        return Err("frozen vectors changed".into());
    }
    Ok(brain)
}

impl Brain {
    fn read(&self, dst: usize, q: Vector) -> Option<String> {
        if norm3(q) < 1e-8 {
            return None;
        }
        let ranked = self.rooms[dst].rank_members(q);
        let (_, _, cos) = ranked.first()?;
        let score = cos.max(0.0).powi(2);
        if score <= ranked.get(1)?.2.max(0.0).powi(2) {
            return None;
        }
        Some(ranked[0].0.clone())
    }

    fn project(&self, src: usize, dst: usize, word: &str) -> Option<(String, usize)> {
        let hw = self.paths.get(&(src, dst))?;
        let q = add3(hw.apply(self.rooms[src].vectors[word]), self.biases[dst]);
        let value = self.read(dst, q)?;
        // A generated transition needs actual independent support. Never
        // substitute another word if the learned projection misses.
        let rid = self
            .links
            .iter()
            .filter(|e| e.src == src && e.dst == dst && e.from == word && e.to == value)
            .map(|e| e.rid)
            .min()?;
        Some((value, rid))
    }

    fn states(&self, src: usize, via: usize, a: &str, b: &str) -> Option<(String, String)> {
        Some((self.project(src, via, a)?.0, self.project(src, via, b)?.0))
    }

    fn difference(&self, via: usize, a: &str, b: &str) -> Vector {
        let v = &self.rooms[via].vectors;
        unit3(sub3(v[b], v[a]))
    }
}

fn build(memory: &SlimHippocampus, seed: u64, verbose: bool) -> Result<Brain, Box<dyn Error>> {
    let spans = reusable_spans(memory);
    let pairs = discover_pairs(&spans);
    let rows = examples(memory, &pairs);
    let discovery = discover_inputs(&spans, &pairs, &rows);
    let brain = train(memory, discovery, &rows, seed)?;
    if verbose {
        println!(
            "海马体 {} 句，{} 个复用片段，{} 个有向块，{} 个变化块",
            memory.rooms.len(),
            spans.len(),
            brain.paths.len(),
            brain.changes.len()
        );
        for room in &brain.rooms {
            println!("{} {}", room.name, room.members.join(" / "));
        }
        for c in &brain.changes {
            println!(
                "R#{} → ΔR#{} → R#{}，{}，{} 条训练句",
                c.src,
                c.via,
                c.dst,
                c.frame,
                c.evidence.len()
            );
        }
    }
    Ok(brain)
}

#[derive(Debug)]
struct Step {
    room: usize,
    word: String,
    rid: usize,
}

#[derive(Debug)]
struct Explanation {
    prior: Option<usize>,
    anchors: [String; 2],
    states: [Step; 2],
    chain: Vec<Step>,
    text: String,
}

impl Explanation {
    fn endpoint(&self) -> &str {
        self.chain.last().map_or("", |step| &step.word)
    }

    fn show(&self, memory: &SlimHippocampus) {
        println!("  {}", self.text);
        if let Some(rid) = self.prior {
            println!("  [M{}] {}", rid + 1, memory.rooms[rid].text);
        }
        for step in self.states.iter().chain(&self.chain) {
            println!(
                "  R#{} {} [M{}] {}",
                step.room,
                step.word,
                step.rid + 1,
                memory.rooms[step.rid].text
            );
        }
    }
}

// Use independently attested sentence beginnings as variable spans. Keep
// all remaining characters, including material outside the two arguments.
#[derive(Clone)]
struct ContextIndex(BTreeMap<String, Vec<usize>>);

impl ContextIndex {
    fn from_memory(memory: &SlimHippocampus) -> Self {
        let mut index = BTreeMap::<String, Vec<usize>>::new();
        for (rid, room) in memory.rooms.iter().enumerate() {
            if clauses(&room.text).count() != 1 {
                continue;
            }
            for (end, _) in room.text.char_indices().skip(2) {
                index
                    .entry(room.text[..end].to_owned())
                    .or_default()
                    .push(rid);
            }
        }
        Self(index)
    }

    fn shared_prefix<'a>(&self, text: &'a str) -> Option<&'a str> {
        text.char_indices()
            .map(|(i, _)| i)
            .chain([text.len()])
            .skip(2)
            .map(|end| &text[..end])
            .take_while(|key| self.0.contains_key(*key))
            .last()
    }
}

fn ordered_anchors(
    context: &ContextIndex,
    memory: &SlimHippocampus,
    event: &str,
    words: &[String],
) -> Option<([String; 2], Option<usize>, String)> {
    let event = event.trim_end_matches('。');
    let mut rest = event;
    let mut frame = String::new();
    while !rest.is_empty() {
        if let Some(word) = words
            .iter()
            .filter(|w| rest.starts_with(*w))
            .max_by_key(|w| w.len())
        {
            frame.push('□');
            rest = &rest[word.len()..];
        } else if let Some(prefix) = context.shared_prefix(rest) {
            frame.push('◇');
            rest = &rest[prefix.len()..];
        } else {
            let c = rest.chars().next()?;
            frame.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    let observed = hits(words, event);
    match &observed[..] {
        [a, b] => Some(([a.clone(), b.clone()], None, frame)),
        [b] => {
            let prefix = context.shared_prefix(event)?;
            let mut prior = BTreeMap::new();
            for &rid in context.0.get(prefix)? {
                let text = &memory.rooms[rid].text;
                if let [a] = hits(words, text).as_slice() {
                    prior.insert(a.clone(), rid);
                }
            }
            if prior.len() != 1 {
                return None;
            }
            let (a, rid) = prior.pop_first()?;
            Some(([a, b.clone()], Some(rid), frame))
        }
        _ => None,
    }
}

impl Brain {
    fn explain(&self, memory: &SlimHippocampus, event: &str) -> Option<Explanation> {
        let mut hypotheses = Vec::new();
        for change in &self.changes {
            let room = &self.rooms[change.src];
            let Some((anchors, prior, frame)) =
                ordered_anchors(&self.context, memory, event, &room.members)
            else {
                continue;
            };
            // A new span can occupy the leading slot only when both
            // arguments are explicit and the entire remaining frame fits.
            let unseen = prior.is_none()
                && self.context.shared_prefix(event).is_none()
                && change.frame.strip_prefix('◇').is_some_and(|suffix| {
                    frame.strip_suffix(suffix).is_some_and(|prefix| {
                        change.subjects.contains(&prefix.chars().count())
                            && event.starts_with(prefix)
                    })
                });
            if frame != change.frame && !unseen {
                continue;
            }
            let [a, b] = &anchors;
            let Some((first, old_id)) = self.project(change.src, change.via, a) else {
                continue;
            };
            let Some((last, new_id)) = self.project(change.src, change.via, b) else {
                continue;
            };
            if first == last {
                continue;
            }
            let delta = self.difference(change.via, &first, &last);
            let Some(value) = self.read(change.dst, mat3x3_mul_vec3(&change.rotation, delta))
            else {
                continue;
            };
            let Some(&(rid, _, _)) = change
                .evidence
                .iter()
                .find(|(_, direction, v)| dot3(*direction, delta) > 0.0 && *v == value)
            else {
                continue;
            };
            let states = [
                Step {
                    room: change.via,
                    word: first,
                    rid: old_id,
                },
                Step {
                    room: change.via,
                    word: last,
                    rid: new_id,
                },
            ];
            let mut chain = vec![Step {
                room: change.dst,
                word: value,
                rid,
            }];
            let mut visited = BTreeSet::from([change.src, change.via, change.dst]);
            // There is no requested target slot or answer word in this pass.
            // Keep a trace only while the evidence supports a unique continuation.
            loop {
                let tail = chain.last()?;
                let mut next = Vec::new();
                for &(src, dst) in self.paths.keys() {
                    if src != tail.room || visited.contains(&dst) {
                        continue;
                    }
                    if let Some((word, rid)) = self.project(src, dst, &tail.word) {
                        next.push(Step {
                            room: dst,
                            word,
                            rid,
                        });
                    }
                }
                if next.len() != 1 {
                    break;
                }
                let step = next.pop()?;
                visited.insert(step.room);
                chain.push(step);
            }
            let mut result = Explanation {
                prior,
                anchors,
                states,
                chain,
                text: String::new(),
            };
            result.text = result.compose(memory, event)?;
            hypotheses.push(result);
        }
        if hypotheses.len() == 1 {
            hypotheses.pop()
        } else {
            None
        }
    }
}

impl Explanation {
    // Reuse the consequent of each evidence sentence, leaving the
    // supporting story's antecedent out of the spoken account.
    fn compose(&self, memory: &SlimHippocampus, event: &str) -> Option<String> {
        let mut sentences = Vec::new();
        for state in &self.states {
            sentences.push(memory.rooms[state.rid].text.clone());
        }
        let mut narrative = Vec::new();
        if let Some(id) = self.prior {
            narrative.push(memory.rooms[id].text.trim_end_matches('。'));
        }
        narrative.push(event.trim_end_matches('。'));
        for step in &self.chain {
            let tail = clauses(&memory.rooms[step.rid].text)
                .skip(1)
                .find(|s| s.contains(&step.word))?;
            narrative.push(tail);
        }
        sentences.push(format!("{}。", narrative.join("，")));
        Some(sentences.concat())
    }
}

// The observed clause is available only here, after inference. Read the
// recombined account back as text, with the predicted consequences hidden.
fn replay(brain: &Brain, memory: &SlimHippocampus, r: &Explanation) -> bool {
    let Some(sentence) = r.text.trim_end_matches('。').rsplit('。').next() else {
        return false;
    };
    let spoken = clauses(sentence).collect::<Vec<_>>();
    let start = usize::from(r.prior.is_some());
    if spoken.len() != start + 1 + r.chain.len() {
        return false;
    }
    if r.prior.is_some() && !spoken[0].contains(&r.anchors[0]) {
        return false;
    }
    let Some(other) = brain.explain(memory, spoken[start]) else {
        return false;
    };
    other.anchors == r.anchors
        && other.chain.len() == r.chain.len()
        && other
            .chain
            .iter()
            .zip(&spoken[start + 1..])
            .all(|(step, part)| hits(&brain.rooms[step.room].members, part) == [step.word.as_str()])
}

fn closes(
    brain: &Brain,
    memory: &SlimHippocampus,
    r: &Explanation,
    event: &str,
    observed: &str,
) -> bool {
    let Some(last) = r.chain.last() else {
        return false;
    };
    // Matching the last word alone would accept an explicitly negated
    // observation. Require the entire predicate after the shared subject
    // to occur in a separately attested consequence.
    let common: String = event
        .chars()
        .zip(observed.chars())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a)
        .collect();
    let subject = brain.context.shared_prefix(event).unwrap_or(&common);
    let Some(predicate) = observed.trim_end_matches('。').strip_prefix(subject) else {
        return false;
    };
    !subject.is_empty()
        && hits(&brain.rooms[last.room].members, predicate) == [r.endpoint()]
        && brain.links.iter().any(|e| {
            e.dst == last.room
                && e.to == last.word
                && clauses(&memory.rooms[e.rid].text)
                    .skip(1)
                    .any(|s| s.ends_with(predicate))
        })
        && replay(brain, memory, r)
}

const EPISODE: &str = "韩信被刘邦封为大将军，韩信很高兴。";
const CONTROLS: &[&str] = &[
    "韩信从小兵变成了大将军，韩信很高兴。",
    "韩信从大将军变成了小兵，韩信很伤心。",
    "周宁从技术总监变成了普通员工，周宁很伤心。",
    "赵强从小兵变成了大将军，赵强很高兴。",
    "韩信现在是小兵原来是大将军，韩信很伤心。",
    "韩信并没有从小兵变成船长，",
    "韩信并没有从小兵变成大将军，",
    "韩信见到了小兵和大将军，",
    "韩信从小兵变成了小兵，",
    "韩信从小兵变成了水手，",
    "周宁被刘邦封为大将军，",
    "小王从画师变成了乐手，",
];

fn check(memory: &SlimHippocampus, brain: &Brain, fact: &str, verbose: bool) -> bool {
    let (event, observed) = fact.split_once('，').expect("missing evaluation boundary");
    let answer = brain.explain(memory, event);
    let pass = match &answer {
        Some(r) => !observed.is_empty() && closes(brain, memory, r, event, observed),
        None => observed.is_empty(),
    };
    if verbose {
        let outcome = answer.as_ref().map_or("证据不足", Explanation::endpoint);
        println!("  {}  {event} → {outcome}", if pass { "✓" } else { "×" });
    }
    pass
}

fn endpoint_after_lessons(lines: &[String], event: &str) -> Result<String, Box<dyn Error>> {
    let memory = SlimHippocampus::from_corpus(lines.iter().map(String::as_str), 31);
    let brain = build(&memory, 31, false)?;
    Ok(brain
        .explain(&memory, event)
        .map_or_else(|| "证据不足".to_string(), |r| r.endpoint().to_owned()))
}

fn interventions(
    memory: &SlimHippocampus,
    brain: &Brain,
    event: &str,
    prediction: &Explanation,
) -> Result<(), Box<dyn Error>> {
    if let Some(rid) = prediction.prior {
        let mut cut = brain.clone();
        for ids in cut.context.0.values_mut() {
            ids.retain(|id| *id != rid);
        }
        if cut.explain(memory, event).is_some() {
            return Err("prior removal failed".into());
        }
        println!("  遮住 M{} 的早期经历 → 证据不足", rid + 1);
    }
    // Cut every traversed edge separately. The set of cuts and the target
    // to be permuted both come from the trace, never from a topic list.
    for two in prediction.chain.windows(2) {
        let (src, dst) = (two[0].room, two[1].room);
        let mut cut = brain.clone();
        cut.paths.remove(&(src, dst));
        if cut
            .explain(memory, event)
            .is_some_and(|r| r.endpoint() == prediction.endpoint())
        {
            return Err("endpoint survived path removal".into());
        }
        let lines: Vec<_> = memory
            .rooms
            .iter()
            .filter(|r| {
                hits(&brain.rooms[src].members, &r.text).is_empty()
                    || hits(&brain.rooms[dst].members, &r.text).is_empty()
            })
            .map(|r| r.text.clone())
            .collect();
        let result = endpoint_after_lessons(&lines, event)?;
        println!(
            "  切断 R#{src} → R#{dst} 后原结论消失。删去 {} 句重新学习，末端为 {result}",
            memory.rooms.len() - lines.len()
        );
        if result == prediction.endpoint() {
            return Err("conclusion survived evidence deletion".into());
        }
    }

    let endpoint = prediction.chain.last().ok_or("empty trace")?;
    let alternatives = &brain.rooms[endpoint.room].members;
    let previous = prediction
        .chain
        .iter()
        .rev()
        .nth(1)
        .ok_or("no intermediate state")?;
    let changed: Vec<_> = memory
        .rooms
        .iter()
        .map(|r| {
            if hits(&brain.rooms[previous.room].members, &r.text).is_empty() {
                return r.text.clone();
            }
            let words = hits(alternatives, &r.text);
            if let [w] = words.as_slice() {
                if let Some(other) = alternatives.iter().find(|v| *v != w) {
                    return r.text.replace(w, other);
                }
            }
            r.text.clone()
        })
        .collect();
    let flipped = endpoint_after_lessons(&changed, event)?;
    println!("  交换末端两种表达后重学 → {flipped}");
    if !alternatives.contains(&flipped) || flipped == endpoint.word {
        return Err("permutation failed".into());
    }
    Ok(())
}

// The brain and its context index are frozen before admitting the episode.
// Only the event crosses into the solver. The observation is used for audit.
fn explain_stored(
    brain: &Brain,
    memory: &SlimHippocampus,
    rid: usize,
) -> Result<(), Box<dyn Error>> {
    let text = memory.room_text(rid).ok_or("missing episode")?;
    let (event, outcome) = text.rsplit_once('，').ok_or("missing observed clause")?;
    let Some(r) = brain.explain(memory, event) else {
        println!("  {text} → 证据不足");
        return Ok(());
    };
    r.show(memory);
    if closes(brain, memory, &r, event, outcome) {
        println!("  M{} 解释回读一致，观察结果：{outcome}", rid + 1);
    } else {
        println!(
            "  M{} 未闭环。推断为{}，观察结果为{outcome}",
            rid + 1,
            r.endpoint()
        );
    }
    Ok(())
}

pub(crate) fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut memory = SlimHippocampus::from_corpus(LESSONS.lines(), 31);
    let snapshot = HippocampusPrefix::capture(&memory);
    let brain = build(&memory, 31, true)?;
    if let [event] = args {
        events::inspect(&memory, &brain, event.split('，').next().unwrap_or(event))?;
        println!("\n独立的因果解释回检");
        if event.contains('，') {
            let rid = memory.ingest_line(event).ok_or("empty episode")?;
            explain_stored(&brain, &memory, rid)?;
            snapshot.verify(&memory)?;
        } else if let Some(r) = brain.explain(&memory, event) {
            r.show(&memory);
        } else {
            println!("证据不足");
        }
        return Ok(());
    }
    if !args.is_empty() {
        return Err("usage: test-self-explanation [event]".into());
    }
    // Hold the entire episode out, including during span and frame discovery.
    let (event, observed) = EPISODE.split_once('，').unwrap();
    events::inspect(&memory, &brain, event)?;
    let prediction = brain
        .explain(&memory, event)
        .ok_or("no supported explanation")?;
    println!("\n遮住结果：{event}");
    prediction.show(&memory);
    let shortcut = memory
        .rooms
        .iter()
        .filter(|r| {
            r.text.contains(prediction.endpoint())
                && prediction.anchors.iter().any(|w| r.text.contains(w))
        })
        .count();
    println!("  结论与任一输入职位同句 {shortcut} 次。揭晓：{observed}");
    if shortcut != 0 || !closes(&brain, &memory, &prediction, event, observed) {
        return Err("episode did not close".into());
    }
    for conflicting in ["韩信很伤心。", "韩信并不高兴。", "刘邦很高兴。"] {
        if closes(&brain, &memory, &prediction, event, conflicting) {
            return Err(format!("unsupported closure: {conflicting}").into());
        }
        println!("  未闭环：{conflicting}");
    }
    let mut passed = 0;
    let seeds = [31, 57, 101, 2048, 20261213];
    for seed in seeds {
        let other = build(&memory, seed, false)?;
        let count = std::iter::once(EPISODE)
            .chain(CONTROLS.iter().copied())
            .filter(|fact| check(&memory, &other, fact, seed == seeds[0]))
            .count();
        println!("  seed {seed}：{count}/{}", CONTROLS.len() + 1);
        passed += count;
    }
    let mut average_equal = false;
    for room in &brain.rooms {
        let [a, b] = &prediction.anchors;
        if let (Some(&v), Some(&w)) = (room.vectors.get(a), room.vectors.get(b)) {
            average_equal = scale3(add3(v, w), 0.5) == scale3(add3(w, v), 0.5);
        }
    }
    println!("同房均值交换前后完全相等：{average_equal}");
    interventions(&memory, &brain, event, &prediction)?;
    let rid = memory.ingest_line(EPISODE).ok_or("episode append failed")?;
    println!("\n从海马体取回原句，遮住末句重建：");
    explain_stored(&brain, &memory, rid)?;
    println!(
        "原句回存后，旧海马体漂移 {} bits",
        snapshot.verify(&memory)?
    );
    if passed != seeds.len() * (CONTROLS.len() + 1) {
        return Err("control failure".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_episode_requires_independent_evidence_and_direction() {
        run(&[]).unwrap();
    }
}
