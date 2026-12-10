use std::collections::{BTreeMap, BTreeSet};

use super::{
    homework::{reverse, voice, CrossTask, Frame, HomeworkGenerator, Replacement, Triple},
    judge::{EpistemicJudge, ErrorReason, Verdict},
    oriented_causal::OrientedRooms,
    role_projection::Roles,
    science_corpus::{admissions, ScienceCorpus},
    split::VConflictSplitRoom,
    svo_miner::Mining,
    teacher::{Feedback, Teacher},
};
use crate::domain_mining::cohesion::Graph;
use crate::school_grade4::{
    room_rotation::{orthogonality, Mat3},
    Grade4Frozen,
};

#[derive(Debug, Default, Eq, PartialEq)]
struct Delta {
    splits: usize,
    svo: usize,
    teacher: usize,
    bridges: usize,
    resolved: usize,
    accepted: usize,
    skipped: usize,
    pending: usize,
    new_rooms: usize,
}
impl Delta {
    fn writes(&self) -> usize {
        self.splits + self.svo + self.teacher + self.bridges + self.accepted
    }
    fn saturated(&self) -> bool {
        self.writes() == 0 && self.resolved == 0 && self.new_rooms == 0
    }
}

struct Review {
    physics: OrientedRooms,
    sensory: super::physical_sensory::PhysicalSensoryOrgan,
    splits: Vec<VConflictSplitRoom>,
    accepted: BTreeMap<(Frame, String), [f64; 3]>,
    receipts: BTreeMap<(usize, usize, usize), Mat3>,
    resolved: BTreeSet<Triple>,
}

fn label(t: &Triple) -> String {
    format!("{}（反向：{}）", voice(t), voice(&reverse(t)))
}

impl Review {
    fn bits(&self) -> Vec<u64> {
        let mut bits = self.physics.bits();
        bits.extend(self.sensory.bits());
        bits.extend(
            [
                self.splits.len(),
                self.accepted.len(),
                self.receipts.len(),
                self.resolved.len(),
            ]
            .map(|n| n as u64),
        );
        bits.extend(self.splits.iter().flat_map(VConflictSplitRoom::bits));
        bits.extend(self.accepted.values().flat_map(|v| v.map(f64::to_bits)));
        bits.extend(
            self.receipts
                .values()
                .flat_map(|r| r.iter().flatten().map(|v| v.to_bits())),
        );
        bits
    }
}

fn domain_bits(g: &Graph<'_>, domains: &HomeworkGenerator<'_>) -> Vec<u64> {
    domains
        .controller
        .rooms
        .iter()
        .flat_map(|room| {
            let mut bits = vec![
                room.members.len() as u64,
                room.residual.to_bits(),
                room.frozen as u64,
            ];
            bits.extend(room.members.iter().map(|&k| k as u64));
            bits.extend(
                room.coords
                    .values()
                    .flatten()
                    .chain(room.mapping.iter().flatten())
                    .map(|x| x.to_bits()),
            );
            debug_assert!(room.members.iter().all(|&x| room.position(g, x).is_some()));
            bits
        })
        .collect()
}

struct Pool<'a> {
    frozen: &'a Grade4Frozen,
    domains: &'a HomeworkGenerator<'a>,
    sandbox: &'a HomeworkGenerator<'a>,
    replacements: &'a [Replacement],
    crosses: &'a [Vec<CrossTask>; 2],
    demonstrations: &'a [Vec<Triple>],
    checked: &'a BTreeSet<Triple>,
    probes: &'a [Triple],
    mining: &'a Mining,
    corpus: &'a ScienceCorpus,
    quarantine: &'a BTreeSet<Triple>,
    roles: &'a Roles<'a>,
}

impl Pool<'_> {
    fn predictions(&self, state: &Review) -> Vec<Vec<u64>> {
        let judge = EpistemicJudge {
            frozen: self.frozen,
            physics: &state.physics,
            sensory: Some(&state.sensory),
            domains: self.domains,
            roles: self.roles,
        };
        self.probes
            .iter()
            .flat_map(|t| [judge.causal(t).bits, judge.causal(&reverse(t)).bits])
            .chain(
                self.replacements
                    .iter()
                    .map(|t| EpistemicJudge::replacement(self.domains, &state.splits, t).bits),
            )
            .chain(
                [self.domains, self.sandbox]
                    .into_iter()
                    .zip(self.crosses)
                    .flat_map(|(g, tasks)| tasks.iter().map(|t| EpistemicJudge::cross(g, t).bits)),
            )
            .collect()
    }

    fn round(
        &self,
        state: &mut Review,
        teacher: &impl Teacher,
        show: bool,
    ) -> Result<Delta, String> {
        let mut rows = scan(self.frozen, self.corpus, self.domains);
        rows.raw.retain(|t, _| !self.quarantine.contains(t));
        if rows != *self.mining {
            return Err("read-only SVO corpus changed between rounds".into());
        }
        if rows
            .raw
            .keys()
            .chain(self.demonstrations.iter().flatten())
            .any(|t| !self.checked.contains(t))
        {
            return Err("review input changed after the overlap gate".into());
        }
        let mut delta = Delta::default();
        let before = state.physics.counts();
        let mut old_unknown = BTreeSet::new();
        let mut approved = Vec::new();
        {
            let judge = EpistemicJudge {
                frozen: self.frozen,
                physics: &state.physics,
                sensory: Some(&state.sensory),
                domains: self.domains,
                roles: self.roles,
            };
            for t in self.probes {
                if judge.causal(t).unknown() {
                    old_unknown.insert(t.clone());
                }
            }
            let admitted = admissions(&rows);
            let teacher_directions: BTreeSet<_> =
                self.demonstrations.iter().flatten().cloned().collect();
            let mut written_sources = [0_usize; 4];
            for (t, ws) in rows.eligible() {
                if state.physics.taught(t)
                    || state.physics.taught(&reverse(t))
                    || teacher_directions.contains(t)
                    || teacher_directions.contains(&reverse(t))
                {
                    delta.skipped += 1;
                } else if let Some(reason) = admitted
                    .get(t)
                    .filter(|a| matches!(teacher.attested(a.witnesses.len()), Feedback::Approve))
                {
                    let origin = ws.iter().map(|w| self.corpus.source(w.room)).max().unwrap();
                    if show && approved.len() < 30 {
                        let witnesses = reason
                            .witnesses
                            .iter()
                            .map(|w| (self.corpus.label(w.room), w.room, w.text.as_str()))
                            .collect::<Vec<_>>();
                        println!(
                            "[SR final admitted] {t:?} exact={} origin={origin} {witnesses:?}",
                            reason.exact
                        );
                    }
                    written_sources[origin] += 1;
                    approved.push(t.clone());
                } else {
                    delta.pending += 1;
                }
            }
            if !approved.is_empty() {
                delta.svo += state.physics.teach(&approved)?;
                if show {
                    println!(
                        "[SR final writes] base={} science={} wikihow={} qa={}",
                        written_sources[0],
                        written_sources[1],
                        written_sources[2],
                        written_sources[3]
                    );
                }
            }
        }
        for lesson in self.demonstrations {
            if lesson.iter().all(|t| state.physics.taught(t)) {
                delta.skipped += lesson.len();
                continue;
            }
            if show {
                for t in lesson.iter().filter(|t| !state.physics.taught(t)) {
                    println!("[SR Homework & Grading] 老师独立示范：{}", voice(t));
                }
            }
            delta.teacher += state.physics.teach(lesson)?;
        }
        // Recheck independently observed directions only against the now sealed state.
        let judge = EpistemicJudge {
            frozen: self.frozen,
            physics: &state.physics,
            sensory: Some(&state.sensory),
            domains: self.domains,
            roles: self.roles,
        };
        for t in old_unknown {
            if !judge.causal(&t).unknown() && state.resolved.insert(t) {
                delta.resolved += 1;
            }
        }

        let sealed_splits = state.splits.len();
        for t in self.replacements {
            let key = (t.frame.clone(), t.candidate.clone());
            if state.accepted.contains_key(&key) {
                delta.skipped += 1;
                continue;
            }
            let current = EpistemicJudge::replacement(self.domains, &state.splits, t);
            if matches!(
                &current.verdict,
                Verdict::False(ErrorReason::SameTemplateVConflict { .. })
            ) {
                delta.skipped += 1;
                continue;
            }
            match teacher.replacement(t) {
                Feedback::Approve
                    if matches!(
                        EpistemicJudge::replacement(
                            self.domains,
                            &state.splits[..sealed_splits],
                            t
                        )
                        .verdict,
                        Verdict::True
                    ) =>
                {
                    let id = self
                        .domains
                        .graph
                        .id(&t.candidate)
                        .ok_or("approved token missing")?;
                    let x = self.domains.controller.rooms[t.domain]
                        .position(self.domains.graph, id)
                        .ok_or("approved position missing")?;
                    state.accepted.insert(key, x);
                    delta.accepted += 1;
                    if show {
                        println!(
                            "[SR Homework & Grading] ✔ 批准并封存 3D：{}",
                            t.frame.fill(&t.candidate)
                        );
                    }
                }
                Feedback::RejectVConflict {
                    reason,
                    negative_context,
                    valid_peers,
                } => {
                    let bad = t.frame.fill(&t.candidate);
                    if show {
                        current.print(&bad);
                    }
                    let Some(split) = VConflictSplitRoom::fit(
                        self.domains,
                        t.frame.clone(),
                        t.domain,
                        negative_context,
                        &t.candidate,
                        &valid_peers,
                    ) else {
                        if show {
                            println!(
                                "[SR Homework & Grading] ✘ {bad}：{reason}；坐标未能分开，仍待复习"
                            );
                        }
                        delta.pending += 1;
                        continue;
                    };
                    let corrected = split
                        .peers
                        .iter()
                        .find(|p| **p != t.original)
                        .map_or(t.original.clone(), Clone::clone);
                    state.splits.push(split);
                    delta.splits += 1;
                    let answer = EpistemicJudge::replacement(self.domains, &state.splits, t);
                    let fix = Replacement {
                        candidate: corrected,
                        ..t.clone()
                    };
                    let fixed = EpistemicJudge::replacement(self.domains, &state.splits, &fix);
                    if !matches!(
                        &answer.verdict,
                        Verdict::False(ErrorReason::SameTemplateVConflict { .. })
                    ) || !matches!(fixed.verdict, Verdict::True)
                    {
                        return Err("teacher correction failed independent 3D re-exam".into());
                    }
                    if show {
                        println!(
                            "[SR Homework & Grading] ✘ {bad}：{reason}；重造：{}",
                            fix.frame.fill(&fix.candidate)
                        );
                        answer.print(&bad);
                        fixed.print(&fix.frame.fill(&fix.candidate));
                    }
                }
                _ => {
                    delta.pending += 1;
                }
            }
        }
        for (id, (domains, tasks)) in [self.domains, self.sandbox]
            .into_iter()
            .zip(self.crosses)
            .enumerate()
        {
            for t in tasks.iter().filter(|t| t.attr.is_none()) {
                let key = (id, t.from, t.to);
                if state.receipts.contains_key(&key) {
                    delta.skipped += 1;
                    continue;
                }
                let answer = EpistemicJudge::cross(domains, t);
                if let Some(r) = answer.rotation.filter(|r| orthogonality(r) < 1e-12) {
                    if matches!(teacher.closed_analogy(true), Feedback::Approve) {
                        state.receipts.insert(key, r);
                        delta.bridges += 1;
                        if show {
                            println!(
                                "[SR Homework & Grading] ✔ 封存已闭环类比：{}",
                                domains.cross_sentence(t)
                            );
                        }
                    }
                } else {
                    delta.pending += 1;
                }
            }
        }
        let after = state.physics.counts();
        delta.bridges += after.1 - before.1;
        delta.new_rooms = delta.splits + delta.accepted + after.0 - before.0;
        Ok(delta)
    }
}

fn exam_with_judge(
    frozen: &Grade4Frozen,
    state: &Review,
    checked: &BTreeSet<Triple>,
    domains: &HomeworkGenerator<'_>,
    roles: &Roles<'_>,
    show: bool,
    physical: bool,
) -> Result<((usize, Vec<u64>), Vec<Vec<u64>>), String> {
    let probe_bits = std::cell::RefCell::new(Vec::new());
    let judge = EpistemicJudge {
        frozen,
        physics: &state.physics,
        sensory: Some(&state.sensory),
        domains,
        roles,
    };
    let mut judge = judge;
    if !physical {
        judge.sensory = None;
    }
    let tier2 = std::cell::Cell::new(0);
    let exam = frozen.review_exam(checked, |a, v, b| {
        let triple = (a.to_owned(), v.to_owned(), b.to_owned());
        let answer = judge.causal(&triple);
        if answer.projected {
            tier2.set(tier2.get() + 1);
        }
        if show {
            answer.print(&voice(&triple));
        }
        probe_bits.borrow_mut().push(answer.bits);
        answer.score
    })?;
    if show {
        println!("[SR Tier 2 C14b] projected={}", tier2.get());
    }
    Ok((exam, probe_bits.into_inner()))
}

fn scan(frozen: &Grade4Frozen, corpus: &ScienceCorpus, domains: &HomeworkGenerator<'_>) -> Mining {
    let mut rows = Mining::scan(
        &corpus.memory,
        domains.lexicon,
        domains.graph,
        |tagger, text| frozen.review_action(tagger, text),
    );
    for witnesses in rows.raw.values_mut() {
        for w in witnesses {
            w.group = corpus.group(w.room);
        }
    }
    rows
}

fn stage_mining(
    frozen: &Grade4Frozen,
    memory: &crate::school_grade1::TextbookMemoryOrgan1,
) -> Mining {
    use crate::domain_mining::lexicon::{SelfMinedLexicon, TokenView};
    let lexicon = SelfMinedLexicon::mine(memory.rooms.iter().map(|r| r.text.as_str()));
    let view = TokenView::build(memory, &lexicon);
    let graph = Graph::macro_graph(memory, &view, &lexicon.paradigms(&view));
    Mining::scan(memory, &lexicon, &graph, |tagger, text| {
        frozen.review_action(tagger, text)
    })
}

fn geometry_exam(
    frozen: &Grade4Frozen,
    checked: &BTreeSet<Triple>,
    physics: &OrientedRooms,
    stage: &str,
) -> Result<(usize, Vec<u64>), String> {
    frozen.review_exam(checked, |a, v, b| {
        let (s, proof) = match physics.evidence(a, v, b) {
            Ok(Some(e)) => (e.score, e.trace),
            Ok(None) => (0.0, "无同房动词配对及角色锚点".into()),
            Err(_) => (0.0, "房间方向冲突".into()),
        };
        println!("[SR stage {stage}] {a}/{v}/{b} {s:+.6}；{proof}");
        s
    })
}

fn source_counts(corpus: &ScienceCorpus, rows: &Mining) -> [usize; 4] {
    let mut counts = [0; 4];
    for witnesses in rows.raw.values() {
        for source in witnesses
            .iter()
            .map(|w| corpus.source(w.room))
            .collect::<BTreeSet<_>>()
        {
            counts[source] += 1;
        }
    }
    counts
}

pub fn run(
    frozen: &Grade4Frozen,
    corpus: &ScienceCorpus,
    science: &ScienceCorpus,
    domains: &HomeworkGenerator<'_>,
    sandbox: &HomeworkGenerator<'_>,
    teacher: &impl Teacher,
    (reading, mathematics): (
        &super::review_reading::ReviewReading,
        &super::review_math::ReviewMath,
    ),
) -> Result<(), String> {
    let mut rows = scan(frozen, corpus, domains);
    let mut science_rows = stage_mining(frozen, &science.memory);
    let replacements = domains.substitutions(frozen.memory());
    let source_examples = domains.controller.examples(domains.graph);
    let real = domains
        .cross_tasks(source_examples)
        .into_iter()
        .take(16)
        .collect();
    let toy = sandbox
        .cross_tasks(sandbox.controller.examples(sandbox.graph))
        .into_iter()
        .take(16)
        .collect();
    let crosses = [real, toy];
    let Feedback::DemonstrateIndependentCausal(demos) = teacher.directions() else {
        return Err("missing independent lesson".into());
    };
    let elementary = Grade4Frozen::elementary_directions();
    let trusted: BTreeSet<_> = demos.iter().flatten().chain(&elementary).cloned().collect();
    let mut base_rows = stage_mining(frozen, frozen.memory());
    let candidates_to_check = rows
        .raw
        .keys()
        .chain(science_rows.raw.keys())
        .chain(base_rows.raw.keys())
        .cloned()
        .collect();
    let quarantine = frozen.screen_review_inputs(&trusted, &candidates_to_check)?;
    rows.raw.retain(|t, _| !quarantine.contains(t));
    science_rows.raw.retain(|t, _| !quarantine.contains(t));
    base_rows.raw.retain(|t, _| !quarantine.contains(t));
    let checked = rows
        .raw
        .keys()
        .chain(science_rows.raw.keys())
        .chain(base_rows.raw.keys())
        .cloned()
        .chain(trusted.iter().cloned())
        .collect::<BTreeSet<_>>();
    let mut probes = checked.iter().cloned().collect::<Vec<_>>();
    let candidates = [
        ("暖气", "烘干", "纸张"),
        ("热风", "烘干", "毛巾"),
        ("暖气", "烘干", "手套"),
        ("玻璃", "凝结", "月光"),
        ("火炉", "吹散", "衣服"),
        ("水滴", "烘干", "书页"),
    ];
    probes.extend(candidates.map(|(a, v, b)| (a.into(), v.into(), b.into())));
    let public_probes: BTreeSet<Triple> = candidates
        .into_iter()
        .map(|(a, v, b)| (a.into(), v.into(), b.into()))
        .collect();
    if public_probes
        .iter()
        .any(|t| checked.contains(t) || checked.contains(&reverse(t)))
    {
        return Err("zero-shot probe overlaps review teaching".into());
    }
    let checked_with_probes = checked
        .union(&public_probes)
        .cloned()
        .collect::<BTreeSet<_>>();
    let (base_ok, base_bits) = frozen.review_exam(&checked_with_probes, |a, v, b| {
        frozen.original_review_score(a, v, b)
    })?;
    println!(
        "[SR overlap] overlap=0, checked={} triples against both held-out directions",
        checked_with_probes.len()
    );
    rows.audit();
    let roles = Roles::build(&rows, corpus.memory.rooms.len());
    let base_roles = Roles::build(&base_rows, frozen.memory().rooms.len());
    let science_roles = Roles::build(&science_rows, science.memory.rooms.len());
    println!("[SR corpus stages] base rooms={} candidates={} profiles={} | science rooms={} candidates={} profiles={} origins={:?} | commonsense rooms={} candidates={} profiles={} origins={:?} | quarantined={}",
        frozen.memory().rooms.len(),base_rows.raw.len(),base_roles.profile_count(),
        science.memory.rooms.len(),science_rows.raw.len(),science_roles.profile_count(),source_counts(science,&science_rows),
        corpus.memory.rooms.len(),rows.raw.len(),roles.profile_count(),source_counts(corpus,&rows),quarantine.len());
    let mut oriented = OrientedRooms::default();
    if oriented.teach(&elementary)? != elementary.len() {
        return Err("incomplete oriented elementary curriculum".into());
    }
    let (oriented_ok, oriented_bits) =
        geometry_exam(frozen, &checked_with_probes, &oriented, "oriented-only")?;
    let (n_basic, b_basic) = oriented.counts();
    let mut science_written = [0usize; 4];
    let mut science_lesson = Vec::new();
    for (t, admission) in admissions(&science_rows) {
        if trusted.contains(t)
            || trusted.contains(&reverse(t))
            || !matches!(
                teacher.attested(admission.witnesses.len()),
                Feedback::Approve
            )
        {
            continue;
        }
        let witnesses = &science_rows.raw[t];
        let origin = witnesses
            .iter()
            .map(|w| science.source(w.room))
            .max()
            .unwrap();
        science_written[origin] += 1;
        if science_lesson.len() < 30 {
            println!(
                "[SR science admitted] {t:?} origin={} witnesses={:?}",
                origin,
                admission
                    .witnesses
                    .iter()
                    .map(|w| (science.label(w.room), w.room, w.text.as_str()))
                    .collect::<Vec<_>>()
            );
        }
        science_lesson.push(t.clone());
    }
    if oriented.teach(&science_lesson)? != science_lesson.len() {
        return Err("incomplete science lesson".into());
    }
    for lesson in &demos {
        oriented.teach(lesson)?;
    }
    let (science_ok, science_bits) =
        geometry_exam(frozen, &checked_with_probes, &oriented, "science")?;
    println!("[SR science writes] origins={science_written:?} | lesson rooms/bridges={n_basic}/{b_basic} → {:?}, teacher demos held fixed in both extended stages",oriented.counts());
    println!(
        "[SR pool] {} corpus candidates, {} replacement proposals, {} lesson triples",
        rows.raw.len(),
        replacements.len(),
        demos.iter().map(Vec::len).sum::<usize>()
    );
    let mut sensory = corpus
        .physical_profiles(frozen, true)
        .map_err(|e| e.to_string())?;
    let trained = sensory.teach(&trusted)?;
    println!(
        "[PHYS teach] screened={} accepted={} rejected={}",
        trusted.len(),
        trained.0,
        trained.1
    );
    sensory.audit()?;
    let mut state = Review {
        sensory,
        physics: oriented,
        splits: Vec::new(),
        accepted: BTreeMap::new(),
        receipts: BTreeMap::new(),
        resolved: BTreeSet::new(),
    };
    let pool = Pool {
        frozen,
        domains,
        sandbox,
        replacements: &replacements,
        crosses: &crosses,
        demonstrations: &demos,
        checked: &checked,
        probes: &probes,
        mining: &rows,
        corpus,
        quarantine: &quarantine,
        roles: &roles,
    };
    let initial_domains = domain_bits(domains.graph, domains);
    let snapshot = frozen.memory().clone();
    for t in rows
        .raw
        .keys()
        .filter(|t| {
            EpistemicJudge {
                frozen,
                physics: &state.physics,
                sensory: Some(&state.sensory),
                domains,
                roles: &roles,
            }
            .causal(t)
            .unknown()
        })
        .take(4)
    {
        println!("[SR Homework & Grading] 方向疑问：{}", label(t));
        for t in [t.clone(), reverse(t)] {
            EpistemicJudge {
                frozen,
                physics: &state.physics,
                sensory: Some(&state.sensory),
                domains,
                roles: &roles,
            }
            .causal(&t)
            .print(&voice(&t));
        }
    }
    let mut saturated = false;
    for round in 1..=16 {
        let d = pool.round(&mut state, teacher, true)?;
        println!("[SR Round {round}] ΔV={} ΔC_svo={} ΔC_teacher={} ΔB={} ΔU={} approved={} skipped={} unresolved={} sealed_rooms={}",d.splits,d.svo,d.teacher,d.bridges,d.resolved,d.accepted,d.skipped,d.pending,d.new_rooms);
        if d.saturated() {
            println!("[Self-Review SATURATED] 已嚼烂饱和停机于 Round {round}；未证实项仍保留未知");
            saturated = true;
            break;
        }
    }
    if !saturated {
        return Err("review did not reach a fixed point".into());
    }
    let ((before_phys_ok, before_phys_bits), _) = exam_with_judge(
        frozen,
        &state,
        &checked_with_probes,
        domains,
        &roles,
        false,
        false,
    )?;
    let ((after_ok, after_bits), after_judge) = exam_with_judge(
        frozen,
        &state,
        &checked_with_probes,
        domains,
        &roles,
        true,
        true,
    )?;
    for (stage, correct, bits) in [
        ("old", base_ok, &base_bits),
        ("oriented-only", oriented_ok, &oriented_bits),
        ("science", science_ok, &science_bits),
        ("commonsense+Tier2", before_phys_ok, &before_phys_bits),
        ("+PHYS", after_ok, &after_bits),
    ] {
        let abstain = bits.iter().filter(|&&b| f64::from_bits(b) == 0.0).count();
        println!(
            "[SR C14b stages] {stage} {correct}/{} misses={} abstain={abstain} overlap=0",
            bits.len(),
            bits.len() - correct - abstain
        );
    }
    for (i, &old) in base_bits.iter().enumerate() {
        let [old, only, science, after] =
            [old, oriented_bits[i], science_bits[i], after_bits[i]].map(f64::from_bits);
        let prior = f64::from_bits(before_phys_bits[i]);
        println!(
            "[SR C14b item {:02}] {old:+.6} → {only:+.6} → {science:+.6} → {prior:+.6} → {after:+.6}",
            i + 1
        );
    }
    let (n, b) = state.physics.counts();
    println!("[SR oriented conflicts] {}", state.physics.conflict_count());
    println!(
        "[SR rooms] causal={n} physical bridges={b} SO(3) max={:.3e} V-splits={} analogies={}",
        state.physics.bridge_error(),
        state.splits.len(),
        state.receipts.len()
    );
    if !(state.physics.bridge_error() < 1e-12) {
        return Err("review rotation escaped SO(3)".into());
    }
    let judge = EpistemicJudge {
        frozen,
        physics: &state.physics,
        sensory: Some(&state.sensory),
        domains,
        roles: &roles,
    };
    let unsupported = candidates[3..]
        .iter()
        .map(|&(a, v, b)| (a.into(), v.into(), b.into()))
        .collect::<BTreeSet<Triple>>();
    for t in &public_probes {
        for t in [t.clone(), reverse(t)] {
            let result = judge.causal(&t);
            if (unsupported.contains(&t) || unsupported.contains(&reverse(&t)))
                && (!result.unknown() || result.score.to_bits() != 0)
            {
                return Err("unsupported causal probe was not rejected".into());
            }
            result.print(&voice(&t));
        }
    }
    for t in demos.iter().filter_map(|l| l.first()).take(2) {
        judge.causal(t).print(&voice(t));
        judge.causal(&reverse(t)).print(&voice(&reverse(t)));
    }
    for (g, ts) in [domains, sandbox].into_iter().zip(&crosses) {
        for t in ts.iter().take(4) {
            EpistemicJudge::cross(g, t).print(&g.cross_sentence(t));
        }
    }
    if let (Some(from), Some(to), Some(attr)) = (
        sandbox.graph.id("橘子"),
        sandbox.graph.id("手机"),
        sandbox.graph.id("剥皮"),
    ) {
        let analogy = CrossTask {
            from,
            to,
            attr: None,
        };
        let invalid = CrossTask {
            from,
            to,
            attr: Some(attr),
        };
        let ok = EpistemicJudge::cross(sandbox, &analogy);
        let bad = EpistemicJudge::cross(sandbox, &invalid);
        ok.print(&sandbox.cross_sentence(&analogy));
        bad.print(&sandbox.cross_sentence(&invalid));
        if !matches!(ok.verdict, Verdict::True)
            || !matches!(
                bad.verdict,
                Verdict::False(ErrorReason::CrossDomainAttributeLeak { .. })
            )
        {
            return Err("sandbox did not show property isolation".into());
        }
    } else {
        return Err("missing sandbox audit terms".into());
    }
    println!("\n[G4 Review Graduation Summary]");
    frozen.review_unchanged_courses();
    let subject_trace = frozen.audit_subject_reviews(reading, mathematics, true)?;
    let subject_bits = (reading.bits(), mathematics.bits());
    let old_wrong = base_bits.len()
        - base_ok
        - base_bits
            .iter()
            .filter(|&&b| f64::from_bits(b) == 0.)
            .count();
    let new_wrong = after_bits.len()
        - after_ok
        - after_bits
            .iter()
            .filter(|&&b| f64::from_bits(b) == 0.)
            .count();
    println!(
        "[Review C14b] {base_ok}/{} wrong={old_wrong} → {after_ok}/{} wrong={new_wrong}; overlap=0",
        base_bits.len(),
        after_bits.len()
    );
    let frozen_review = state.bits();
    let preds = pool.predictions(&state);
    for k in 1..=2 {
        let d = pool.round(&mut state, teacher, false)?;
        let ((right, exam_bits), exam_judge) = exam_with_judge(
            frozen,
            &state,
            &checked_with_probes,
            domains,
            &roles,
            false,
            true,
        )?;
        if !d.saturated()
            || state.bits() != frozen_review
            || (reading.bits(), mathematics.bits()) != subject_bits
            || frozen.audit_subject_reviews(reading, mathematics, false)? != subject_trace
            || reading.neutral()? != 24
            || pool.predictions(&state) != preds
            || right != after_ok
            || exam_bits != after_bits
            || exam_judge != after_judge
            || domain_bits(domains.graph, domains) != initial_domains
        {
            return Err(format!(
                "saturated review drift at stress round +{k}: {d:?}"
            ));
        }
        frozen.verify_mining(&snapshot)?;
        println!("[SR Stress +{k}] rooms=0 writes=0 bit flips=0 judge scores/verdict drift=0 ({} probes + {} sealed causal scores; also C14/C16 scores/routes/results rechecked)",preds.len(),exam_bits.len());
    }
    Ok(())
}
