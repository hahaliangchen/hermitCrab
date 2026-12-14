//! Bind new ground occurrences to their original spans. Addresses identify
//! evidence within one question only: no sentence, offset or word key is
//! retained in the learned 3x3 matrices.
use super::*;
use independent::{ActiveDVec, DualDynamicAttn};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Address {
    row: Option<usize>,
    start: usize,
    end: usize,
    slot: usize,
    ordinal: usize,
}

#[derive(Default)]
pub(in super::super) struct Evidence {
    seen: BTreeSet<Address>,
    overflow: BTreeMap<usize, usize>,
    // Keep separate occurrences even for the same channel and vector.
    atoms: Vec<(Address, usize, Vector)>,
}

impl Evidence {
    pub(in super::super) fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    fn observe<'a>(
        &mut self,
        row: Option<usize>,
        start: usize,
        word: &str,
        grounded: &[(usize, Vector)],
        info: impl Fn(usize) -> Option<&'a blocks::RoomInfo>,
        original: bool,
    ) {
        for (k, &(slot, vector)) in grounded.iter().enumerate() {
            let Some(ch) =
                independent::frontier_channel_for_room(slot, info(slot), &mut self.overflow)
            else {
                continue;
            };
            let ordinal = grounded[..k].iter().filter(|(s, _)| *s == slot).count();
            let address = Address {
                row,
                start,
                end: start + word.len(),
                slot,
                ordinal,
            };
            if crate::math3d::norm3(vector) > 1e-9 && self.seen.insert(address) && !original {
                self.atoms.push((address, ch, vector));
            }
        }
    }

    fn collect(
        &mut self,
        g: &Graph,
        r: &Reader,
        bank: &chunks::AbstractRelationBank,
        original: bool,
    ) {
        let book = r.encoder.book.as_deref();
        let info = |id| {
            bank.room_meta
                .get(&id)
                .or_else(|| g.local_meta.get(&id))
                .or_else(|| book.and_then(|b| b.chunks.meta.get(&id)))
                .or_else(|| book.and_then(|b| b.meta.get(&id)))
        };
        for (i, row) in g.rows.iter().enumerate() {
            let Some(split) = row.iter().position(|t| t.text == "？") else {
                continue;
            };
            // Match pack_active_passage: a shared question has one owner.
            for (side, tokens) in [(None, &row[..split]), (Some(i), &row[split + 1..])] {
                if side.is_none() && i != 0 {
                    continue;
                }
                let mut start = 0;
                for t in tokens {
                    self.observe(side, start, &t.text, &t.grounded, info, original);
                    start += t.text.len();
                }
            }
        }
    }

    pub(in super::super) fn extend(
        &self,
        query: &ActiveDVec,
        sentences: &[ActiveDVec],
    ) -> (ActiveDVec, Vec<ActiveDVec>) {
        let lift = |v: &ActiveDVec| ActiveDVec {
            channels: v
                .channels
                .iter()
                .map(|(&ch, xs)| (2 * ch, xs.clone()))
                .collect(),
            lex_seq: v.lex_seq.clone(),
            max_channel: (2 * v.max_channel).saturating_sub(1),
        };
        let mut q = lift(query);
        let mut ss: Vec<_> = sentences.iter().map(lift).collect();
        for &(addr, ch, v) in &self.atoms {
            let target = match addr.row {
                None => &mut q,
                Some(i) => &mut ss[i],
            };
            target.push(2 * ch + 1, v);
        }
        (q, ss)
    }

    // Same ordering as additions(): query, sentence, channel, occurrence.
    #[cfg(test)]
    pub(in super::super) fn origins(
        &self,
    ) -> Vec<(Option<usize>, usize, usize, usize, usize, usize, Vector)> {
        let mut origins: Vec<_> = self
            .atoms
            .iter()
            .map(|(a, ch, v)| (a.row, a.start, a.end, a.slot, a.ordinal, 2 * ch + 1, *v))
            .collect();
        origins.sort_by_key(|x| (x.0, x.5));
        origins
    }

    #[cfg(test)]
    pub(in super::super) fn additions(&self, n: usize) -> (ActiveDVec, Vec<ActiveDVec>) {
        self.extend(&ActiveDVec::default(), &vec![ActiveDVec::default(); n])
    }
}

impl Detail {
    pub(in super::super) fn discover(
        r: &Reader,
        text: &[String],
        q: &str,
        g: &Graph,
        bank: &chunks::AbstractRelationBank,
        disputed: &[bool],
        stats: &mut Stats,
        class: Option<&known::Classroom>,
    ) -> Result<Evidence> {
        stats.requested += 1;
        let opening = r.open(text);
        let view = opening.as_ref();
        let lex = view.map_or(&r.memory.lexicon, |v| v.lexicon(&r.memory.lexicon));
        let mut layout = Layout::new(lex, text, q);
        let mut evidence = Evidence::default();
        let mut depth = 0;
        loop {
            let cuts = layout.differences(lex, disputed);
            if cuts.is_empty() {
                break;
            }
            let Some(next) = layout.expand(&cuts) else {
                stats.full += 1;
                break;
            };
            if depth == 0 {
                evidence.collect(g, r, bank, true);
                stats.opened += 1;
            }
            depth += 1;
            stats.passes += 1;
            stats.splits += cuts.len();
            layout = next;
            let mut graph = layout.graph(r, text, q, view, class)?;
            graph.apply_abstract(bank, r.encoder.book.as_deref());
            let before = evidence.atoms.len();
            evidence.collect(&graph, r, bank, false);
            let added = &evidence.atoms[before..];
            stats.atoms += added.len();
            if r.verbose {
                println!("关系重读 {q} 层 {depth} 拆分 {cuts:?} 新增 {}", added.len());
                for (a, ch, _) in added {
                    println!(
                        "  关系原子 {:?} 字节 {}..{} 房 {} 同房序号 {} 通道 {}",
                        a.row, a.start, a.end, a.slot, a.ordinal, ch
                    );
                }
            }
        }
        Ok(evidence)
    }

    pub(in super::super) fn fit_relations(
        &mut self,
        reader: &Reader,
        read: &Lessons,
        train: &[[String; 3]],
        lessons: &[Lesson],
        bank: &chunks::AbstractRelationBank,
        upper: &Field,
        middle: Option<&Field>,
        dual: &DualDynamicAttn,
        packed: &[TrainingPassage],
    ) -> Result<()> {
        let mut model = dual.with_relation_ports();
        let mut errors = Vec::new();
        let mut views = Vec::new();
        let mut stats = Stats::default();
        for (([title, q, _], lesson), (base, _, query, sentences, truth)) in
            train.iter().zip(lessons).zip(packed)
        {
            let g = &lesson.graph;
            let initial: Vec<_> = dual
                .forward_passage(base, query, sentences)
                .3
                .iter()
                .map(|&v| v > 0.5)
                .collect();
            let demands = g.compile(upper);
            let mut cost = Cost::default();
            let (_, bottom) = sparse_read(reader, g, middle, &demands, &mut cost);
            let disputed = disputed_rows(reader, g, &initial, &demands, &bottom, &mut cost);
            // Keep the exact exam view as a guard. Even a solved question
            // can teach another path when private positional shortcuts are
            // withdrawn. Never pass the key to discovery or the split policy.
            let all = vec![true; truth.len()];
            let live = disputed.contains(&true);
            let evidence = if live {
                Self::discover(
                    reader,
                    &read[title],
                    q,
                    g,
                    bank,
                    &disputed,
                    &mut stats,
                    None,
                )?
            } else {
                Evidence::default()
            };
            let actual = evidence.extend(query, sentences);
            if !evidence.is_empty() && disputed != all {
                views.push((base, actual.0.clone(), actual.1.clone(), truth, None, true));
            }
            let add = if disputed == all {
                evidence
            } else {
                Self::discover(reader, &read[title], q, g, bank, &all, &mut stats, None)?
            };
            let low = g.lower(&reader.switch);
            let alternative = (0..low.len())
                .map(|i| {
                    let row = g.enrich(&g.incoming(&low, middle, i), i);
                    independent::score_without_shortcuts(upper, &row).unwrap_or(base[i])
                })
                .collect::<Vec<_>>();
            errors.push(Trace {
                base,
                truth,
                live,
                actual,
                intact: Evidence::default().extend(query, sentences),
                alternate: alternative.clone(),
            });
            if !add.is_empty() {
                let (qv, ss) = add.extend(query, sentences);
                views.push((base, qv, ss, truth, Some(alternative), disputed == all));
            }
        }
        // The live route and the transfer exercise have different targets
        // for optimization. Never let an auxiliary view veto an improvement
        // on the real path, or undo a verified decision on it.
        for transfer in [false, true] {
            let check = |m: &DualDynamicAttn| {
                let mut result = Check {
                    lower: vec![],
                    upper: vec![],
                    loss: 0.,
                };
                for (base, q, ss, truth, alternative, live) in &views {
                    if *live {
                        let y = m.forward_passage(base, q, ss).3;
                        for (&s, &label) in y.iter().zip(truth.iter()) {
                            result.upper.push((s > 0.5) == label);
                            if !transfer {
                                result.loss += 0.5 * (s - f64::from(label)).powi(2);
                            }
                        }
                    }
                    if transfer {
                        if let Some(input) = alternative {
                            let y = m.forward_passage(input, q, ss).3;
                            for (&s, &label) in y.iter().zip(truth.iter()) {
                                result.loss += 0.5 * (s - f64::from(label)).powi(2);
                            }
                        }
                    }
                }
                result
            };
            let mut before = check(&model);
            let initial_loss = before.loss;
            let mut accepted = 0;
            for (base, q, ss, truth, alt, live) in &views {
                let input = if transfer {
                    let Some(a) = alt else { continue };
                    a.as_slice()
                } else if *live {
                    base.as_slice()
                } else {
                    continue;
                };
                // Process one question at a time. Stop on closure or
                // when no positive step reduces the whole-question loss.
                loop {
                    let y = model.forward_passage(input, q, ss).3;
                    if y.iter().zip(truth.iter()).all(|(&s, &t)| (s > 0.5) == t) {
                        break;
                    }
                    let loss = |scores: &[f64]| {
                        scores
                            .iter()
                            .zip(truth.iter())
                            .map(|(&s, &t)| 0.5 * (s - f64::from(t)).powi(2))
                            .sum::<f64>()
                    };
                    let local = loss(&y);
                    let step = known::backtrack(|rate| {
                        let mut trial = model.clone();
                        trial.step_relations(input, q, ss, truth, rate);
                        if loss(&trial.forward_passage(input, q, ss).3) >= local {
                            return false;
                        }
                        let after = check(&trial);
                        if !after.preserves(&before) {
                            return false;
                        }
                        before = after;
                        model = trial;
                        accepted += 1;
                        true
                    });
                    if step == 0. || transfer {
                        break;
                    }
                }
            }
            println!(
                "关系反哺 {} 训练视图 {} 新原子 {} 接受更新 {} 整题损失 {:.6} -> {:.6}",
                if transfer { "遮捷径" } else { "原题" },
                views
                    .iter()
                    .filter(|v| if transfer { v.4.is_some() } else { v.5 })
                    .count(),
                stats.atoms,
                accepted,
                initial_loss,
                before.loss
            );
        }
        learn_mistakes(&mut model, &errors);
        self.relations = Some(model);
        Ok(())
    }
}

// Temporary training-only views. The intact path exposes mistakes even
// if positive evidence already fixed them. Actual rereads guard the fix.
struct Trace<'a> {
    base: &'a [f64],
    truth: &'a [bool],
    live: bool,
    actual: (ActiveDVec, Vec<ActiveDVec>),
    intact: (ActiveDVec, Vec<ActiveDVec>),
    alternate: Vec<f64>,
}

fn squared_loss(y: &[f64], truth: &[bool]) -> f64 {
    y.iter()
        .zip(truth)
        .map(|(&v, &t)| 0.5 * (v - f64::from(t)).powi(2))
        .sum()
}

fn learn_mistakes(model: &mut DualDynamicAttn, traces: &[Trace<'_>]) {
    let verify = |m: &DualDynamicAttn| {
        let mut check = Check {
            lower: vec![],
            upper: vec![],
            loss: 0.,
        };
        for case in traces {
            if !case.live {
                continue;
            }
            let (q, ss) = &case.actual;
            let y = m.forward_passage(case.base, q, ss).3;
            check.loss += squared_loss(&y, case.truth);
            check
                .upper
                .extend(y.iter().zip(case.truth).map(|(&s, &t)| (s > 0.5) == t));
        }
        check
    };
    let mut guard = verify(model);
    let original = guard.loss;
    let mut promoted = [0usize; 2];
    let mut attempted = [0usize; 2];
    for alt in [false, true] {
        for case in traces {
            let (q, ss) = &case.intact;
            let input = if alt {
                case.alternate.as_slice()
            } else {
                case.base
            };
            let (_, mut alpha, _, mut y) = model.forward_passage(input, q, ss);
            for (i, &label) in case.truth.iter().enumerate() {
                if (y[i] > 0.5) == label {
                    continue;
                }
                attempted[label as usize] += 1;
                let Some(cause) = model.suspect(q, ss, &alpha, i, label) else {
                    continue;
                };
                let loss = squared_loss(&y, case.truth);
                let prior = cause.retained(&model.mistakes);
                known::backtrack(|rate| {
                    let mut trial = model.clone();
                    trial.mistakes.record(&cause, rate);
                    let keep = cause.retained(&trial.mistakes);
                    if !(0. < keep && keep < prior) {
                        return false;
                    }
                    let (_, next_alpha, _, next) = trial.forward_passage(input, q, ss);
                    let new_loss = squared_loss(&next, case.truth);
                    if !(new_loss < loss
                        && (next[i] - f64::from(label)).abs() < (y[i] - f64::from(label)).abs())
                        || y.iter()
                            .zip(&next)
                            .zip(case.truth)
                            .any(|((&old, &new), &t)| (old > 0.5) == t && (new > 0.5) != t)
                    {
                        return false;
                    }
                    let after = verify(&trial);
                    if !after.preserves(&guard) {
                        return false;
                    }
                    let (hop, r, c) = cause.key;
                    println!("错因验证 {} {} {:?} 关系 {}→{} 来源 {:?} 目标 {} 贡献 {:+.6} 保留 {:.6}→{:.6} 整题损失 {:.6}→{:.6}",
                        if alt {"遮捷径"}else{"原题"},if label {"漏选"}else{"多选"},
                        hop,r/2,c/2,cause.source,i,cause.contribution,prior,keep,loss,new_loss);
                    guard = after;
                    *model = trial;
                    alpha = next_alpha;
                    y = next;
                    promoted[label as usize] += 1;
                    true
                });
            }
        }
    }
    println!(
        "旧关系纠错 多选/漏选 观察 {:?} 验证 {:?} 矩阵 {} 原题复读损失 {:.6}→{:.6}",
        attempted,
        promoted,
        model.mistakes.len(),
        original,
        guard.loss
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    const X: Vector = [1., 0., 0.];
    const Y: Vector = [0., 1., 0.];

    fn synthetic<'a>(base: &'a [f64], truth: &'a [bool], direction: Vector) -> Trace<'a> {
        let mut q = ActiveDVec::default();
        q.push(2, X);
        let mut sentence = ActiveDVec::default();
        sentence.push(2, direction);
        let intact = (q, vec![sentence]);
        Trace {
            base,
            truth,
            live: true,
            actual: intact.clone(),
            intact,
            alternate: base.to_vec(),
        }
    }

    #[test]
    fn errors_teach_signed_attribution_without_rewriting_the_old_relation() {
        for (label, base, direction) in [(false, [0.497], X), (true, [0.502], [-1., 0., 0.])] {
            let truth = [label];
            let examples = [synthetic(&base, &truth, direction)];
            let mut m = DualDynamicAttn::new().with_relation_ports();
            let old = m.clone();
            let (q, ss) = &examples[0].actual;
            let first = m.forward_passage(&base, q, ss).3[0];
            assert_ne!(first > 0.5, label);
            learn_mistakes(&mut m, &examples);
            assert_eq!(m.mistakes.len(), 1);
            assert_eq!(m.m1, old.m1);
            let after = m.forward_passage(&base, q, ss).3[0];
            assert_eq!(after > 0.5, label);
            assert!((after - base[0]).abs() > 0.);
            assert!((after - base[0]).abs() < (first - base[0]).abs());
            // Orthogonal operands sharing the same two channels are untouched.
            let mut other = ActiveDVec::default();
            other.push(2, Y);
            let other_ss = [other.clone()];
            assert_eq!(
                old.forward_passage(&base, &other, &other_ss),
                m.forward_passage(&base, &other, &other_ss)
            );
        }
    }

    #[test]
    fn an_incompatible_verified_case_vetoes_the_shared_gate() {
        let mut m = DualDynamicAttn::new().with_relation_ports();
        let samples = [
            synthetic(&[0.497], &[false], X),
            synthetic(&[0.4961841], &[true], X),
        ];
        let (q, ss) = &samples[1].actual;
        assert!(m.forward_passage(samples[1].base, q, ss).3[0] > 0.5);
        learn_mistakes(&mut m, &samples);
        assert!(m.mistakes.is_empty());
    }

    #[test]
    fn repeated_occurrences_survive_but_rediscovery_never_votes_twice() {
        let mut e = Evidence::default();
        let slot = blocks::FRONTIER_GROUND_BASE;
        let ground = [(slot, X), (slot, Y), (1, X)];
        e.observe(None, 0, "甲乙", &ground, |_| None, true);
        // The same parent is unchanged. Settled slot 1 is never admitted.
        e.observe(None, 0, "甲乙", &ground, |_| None, false);
        assert!(e.is_empty());
        for _ in 0..2 {
            e.observe(None, 0, "甲", &ground, |_| None, false);
            e.observe(None, 3, "甲", &ground, |_| None, false);
            e.observe(Some(0), 0, "甲", &ground, |_| None, false);
        }
        assert_eq!(e.atoms.len(), 6);
        let (q, ss) = e.additions(1);
        assert_eq!(q.channels.len(), 1);
        assert_eq!(q.channels.values().next().unwrap(), &[X, Y, X, Y]);
        assert_eq!(ss[0].channels.values().next().unwrap(), &[X, Y]);
    }

    #[test]
    fn new_blocks_learn_without_moving_earlier_knowledge() {
        let base = [0.46, 0.1];
        let mut q = ActiveDVec::default();
        q.push(1, X);
        q.lex_seq.push(Y);
        let mut ss = vec![ActiveDVec::default(); 2];
        ss[0].push(1, Y);
        ss[1].push(2, Y);
        let primary = DualDynamicAttn::new();
        let original = primary.forward_passage(&base, &q, &ss);
        let mut m = primary.with_relation_ports();
        let before = m.clone();
        let mut evidence = Evidence::default();
        let (clean_q, clean_ss) = evidence.extend(&q, &ss);
        assert_eq!(original, m.forward_passage(&base, &clean_q, &clean_ss));
        evidence.observe(
            Some(0),
            0,
            "甲",
            &[(blocks::FRONTIER_GROUND_BASE, X)],
            |_| None,
            false,
        );
        let (new_q, new_ss) = evidence.extend(&q, &ss);
        assert_eq!(new_q.lex_seq, q.lex_seq);
        assert_eq!(new_ss[0].channels[&2], vec![Y]);
        assert_eq!(original, m.forward_passage(&base, &new_q, &new_ss));
        m.step_relations(&base, &new_q, &new_ss, &[true, false], 1.);
        for (old, new) in [
            (&before.m1, &m.m1),
            (&before.m2, &m.m2),
            (&before.m2_bwd, &m.m2_bwd),
        ] {
            for (key, w) in new {
                if (key.0 | key.1) & 1 == 0 {
                    assert_eq!(old.get(key), Some(w));
                }
            }
        }
        assert_eq!(m.rel_m1, before.rel_m1);
        assert_eq!(m.q_gate_fwd_w, before.q_gate_fwd_w);
        assert_eq!(m.q_gate_bwd_w, before.q_gate_bwd_w);
        assert_eq!(original, m.forward_passage(&base, &clean_q, &clean_ss));
        let y = m.forward_passage(&base, &new_q, &new_ss).3;
        assert!(y[0] > original.3[0]);
        assert_eq!(
            m.predict_passage_folded(&base, &new_q, &new_ss),
            y.iter().map(|s| *s > 0.5).collect::<Vec<_>>()
        );
    }
}
