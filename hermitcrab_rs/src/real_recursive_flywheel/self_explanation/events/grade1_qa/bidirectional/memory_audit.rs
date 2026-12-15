//! Read-only diagnostic on actual teaching inputs. No exam key, training
//! target, room, attention parameter or route is edited by the probes.
use super::*;
use crate::real_recursive_flywheel::self_explanation as se;

// Count supports before the pair threshold. The counts are diagnostics,
// and never used to admit new pairs or to construct target labels.
#[test]
#[ignore = "inspect discovery support and compare with the event corpus"]
fn trace_memory_thresholds() -> Result<()> {
    use crate::hippocampus::TokenSlotRole;
    for mode in ["原课", "加生活短读", "加生活问答", "韩信对照"] {
        let mut read = lessons("read")?;
        let mut train = load::<3>("train")?;
        if mode.starts_with("加") {
            supplement(&mut read, &mut train, mode == "加生活问答")?;
        }
        let h = if mode == "韩信对照" {
            SlimHippocampus::from_corpus(LESSONS.lines(), 31)
        } else {
            SlimHippocampus::from_corpus(
                read.values()
                    .flatten()
                    .map(String::as_str)
                    .chain(train.iter().map(|r| r[1].as_str())),
                31,
            )
        };
        let spans = se::reusable_spans(&h);
        let mut counts = BTreeMap::<_, Vec<_>>::new();
        for (word, c) in &spans {
            for f in &c.frames {
                if f.0.chars().count() + f.1.chars().count() >= 2 {
                    counts.entry(f).or_default().push(word);
                }
            }
        }
        let mut support = BTreeMap::new();
        for group in counts.values() {
            for (i, a) in group.iter().enumerate() {
                for b in &group[i + 1..] {
                    *support.entry((a, b)).or_insert(0usize) += 1;
                }
            }
        }
        let brain = build(&h, 31, false)?;
        println!(
            "条件 {mode} 片段 {} 共框词对 {} 最大支持 {} 合格对 {} 关系房 {} 跨房路径 {} 变化块 {}",
            spans.len(),
            support.len(),
            support.values().max().unwrap_or(&0),
            se::discover_pairs(&spans).len(),
            brain.rooms.len(),
            brain.paths.len(),
            brain.changes.len()
        );
        println!("共框 {support:?}");
        let mut freq: BTreeMap<String, [usize; 2]> = BTreeMap::new();
        for r in &h.rooms {
            for slot in h.analyze_structure(&r.text).roles {
                match slot {
                    TokenSlotRole::Skeleton { word, .. } => freq.entry(word).or_default()[0] += 1,
                    TokenSlotRole::Substitutable { word, .. } => {
                        freq.entry(word).or_default()[1] += 1
                    }
                    _ => {}
                }
            }
        }
        let mut words = h.vocab_words().to_vec();
        words.sort_by_key(|w| std::cmp::Reverse(h.df[h.word_to_id[w] as usize]));
        for w in words.iter().take(10) {
            println!(
                "高频 {w} 房数 {}/{} 固定及可替换位置 {:?}",
                h.df[h.word_to_id[w] as usize],
                h.rooms.len(),
                freq[w]
            );
        }
        if mode == "韩信对照" {
            let course = known::Course::fit(&h, &stories(STORIES), 31)?;
            let enc = course.inspect();
            heads(
                enc,
                &stories(COMPOSITION)
                    .iter()
                    .map(|s| [String::new(), s.event.to_string()])
                    .collect::<Vec<_>>(),
            );
        }
    }
    Ok(())
}

fn inventory(h: &SlimHippocampus, seed: u64) -> Result<()> {
    let sets: Vec<_> = h
        .rooms
        .iter()
        .flat_map(|r| h.extract_relation_sets(&r.text))
        .collect();
    let words = h.vocab_words();
    println!(
        "记忆 句房 {} 词形 {} 多字 {} 词位 {} 多房词 {} 可替换组 {} 涉及词 {}",
        h.rooms.len(),
        words.len(),
        words.iter().filter(|w| w.chars().count() > 1).count(),
        h.postings.iter().map(Vec::len).sum::<usize>(),
        h.df.iter().filter(|&&f| f > 1).count(),
        sets.len(),
        sets.iter()
            .map(|s| &s.slot_word)
            .collect::<BTreeSet<_>>()
            .len()
    );
    for s in sets {
        println!(
            "可替换 {} {} {:?}",
            s.slot_word,
            s.frame_label,
            s.members.iter().map(|v| &v.0).collect::<Vec<_>>()
        );
    }
    let spans = se::reusable_spans(h);
    let pairs = se::discover_pairs(&spans);
    let rows = se::examples(h, &pairs);
    let brain = build(h, seed, false)?;
    println!(
        "分房 可复用片段 {} 成对 {} 相邻分句样本 {} 关系房 {} 关系记录 {} 跨房路径 {} 变化块 {}",
        spans.len(),
        pairs.len(),
        rows.len(),
        brain.rooms.len(),
        brain.links.len(),
        brain.paths.len(),
        brain.changes.len()
    );
    println!("边界片段 {:?}", spans.keys().collect::<Vec<_>>());
    for (i, r) in brain.rooms.iter().enumerate() {
        println!("房{i} {:?}", r.members);
    }
    Ok(())
}

// Check each original view directly, before event-level masking and arbitration.
// Only change operands on a private copy of this input.
fn heads(enc: &Encoder, qs: &[[String; 2]]) {
    let fields: Vec<_> = enc.frozen.iter().flat_map(|l| &l.fields).collect();
    let (mut tokens, mut priors, mut inferred, mut contexts, mut calls) = (0, 0, 0, 0, 0);
    let mut changed = [0; 4];
    let mut positions = 0;
    for [_, q] in qs {
        let t = enc.surface(q, false);
        for w in &t {
            tokens += 1;
            priors += w.prior.len();
            inferred += w.inferred.len();
            contexts += w.tags.len();
            positions += usize::from(w.memory.is_some());
        }
        let baseline: Vec<_> = fields.iter().map(|f| f.terms(&t, None).unwrap()).collect();
        calls += fields.len();
        for (k, n) in changed.iter_mut().enumerate() {
            let mut masked = t.clone();
            for w in &mut masked {
                match k {
                    0 => w.prior.clear(),
                    1 => w.inferred.clear(),
                    2 => w.tags.clear(),
                    _ => w.memory = None,
                }
            }
            for (f, old) in fields.iter().zip(&baseline) {
                *n += usize::from(&f.terms(&masked, None).unwrap() != old);
            }
        }
    }
    println!("问句工作台 问题 {} 词位 {tokens} 房向量 {priors} 推理标签 {inferred} 上下文标签 {contexts} 位置 {positions} 全读出 {calls} 遮房向量/推理标签/上下文/海马体位置改变分数 {changed:?}",qs.len());
}

#[test]
#[ignore = "compare first-organ segmentation of probe questions without any grading keys"]
fn trace_primer_segments() -> Result<()> {
    let read = lessons("primer/read")?;
    let train = load::<3>("primer/train")?;
    let h = SlimHippocampus::from_corpus(
        read.values()
            .flatten()
            .map(String::as_str)
            .chain(train.iter().map(|r| r[1].as_str())),
        31,
    );
    for name in ["primer/check", "primer/follow"] {
        let passages = lessons(&format!("{name}_read"))?;
        for [title, q] in load::<2>(name)? {
            let tokens = h.segment_surface(&q);
            let widths = passages[&title]
                .iter()
                .map(|s| h.segment_surface(s).iter().filter(|t| t.is_word()).count())
                .collect::<Vec<_>>();
            println!(
                "启蒙切分 {q} {:?} 候选句词数 {widths:?}",
                tokens.iter().map(|t| t.as_str()).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

// Compare the actual question boundaries, ignoring punctuation-only tokens.
// These measurements never feed candidates or segmentation back into learning.
#[test]
#[ignore = "audit block reuse and word boundaries in both courses"]
fn trace_block_boundaries() -> Result<()> {
    let mut previous = None;
    for (prefix, sets) in [
        ("primer/", ["check", "follow"]),
        ("", ["review", "transfer"]),
    ] {
        let read = lessons(&format!("{prefix}read"))?;
        let train = load::<3>(&format!("{prefix}train"))?;
        let reader = Reader::learn(
            &read, &train, 31, false, None, 2, true, true, true, previous,
        )?;
        let h = &reader.memory;
        let enc = reader.course.as_ref().unwrap().inspect();
        let spans = se::reusable_spans(h);
        let members = se::discover_pairs(&spans)
            .into_iter()
            .flatten()
            .collect::<BTreeSet<_>>();
        let absent = members
            .iter()
            .filter(|s| !h.word_to_id.contains_key(*s))
            .collect::<Vec<_>>();
        println!(
            "词界房 {prefix} 成员 {} 无海马体词ID {absent:?}",
            members.len()
        );
        let clean = |s: &str| {
            s.chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
        };
        let mut groups = vec![(
            "train",
            train
                .iter()
                .map(|r| [r[0].clone(), r[1].clone()])
                .collect::<Vec<_>>(),
        )];
        for set in sets {
            groups.push((set, load::<2>(&format!("{prefix}{set}"))?));
        }
        for (set, questions) in groups {
            let mut different = 0;
            let mut mixed = 0;
            let mut missing = 0;
            let mut embedded = 0;
            let passages = match set {
                "check" | "follow" => lessons(&format!("{prefix}{set}_read"))?,
                "transfer" => lessons("new_read")?,
                _ => read.clone(),
            };
            for [title, q] in &questions {
                let opening = reader.open(&passages[title]);
                let tokens = enc.opened(q, false, opening.as_ref());
                let event = tokens
                    .iter()
                    .map(|t| clean(&t.text))
                    .filter(|w| !w.is_empty())
                    .collect::<Vec<_>>();
                let row = pair_in(h, &reader.encoder, q, "", opening.as_ref())?;
                assert!(tokens
                    .iter()
                    .map(|t| &t.text)
                    .eq(row.iter().map(|t| &t.text)));
                let selection = row
                    .iter()
                    .map(|t| clean(&t.text))
                    .filter(|w| !w.is_empty())
                    .collect::<Vec<_>>();
                assert_eq!(event.concat(), clean(q));
                assert_eq!(selection.concat(), clean(q));
                different += usize::from(event != selection);
                mixed += usize::from(
                    tokens
                        .iter()
                        .any(|t| !clean(&t.text).is_empty() && clean(&t.text) != t.text),
                );
                missing +=
                    usize::from(row.iter().any(|t| {
                        !clean(&t.text).is_empty() && !h.word_to_id.contains_key(&t.text)
                    }));
                embedded += usize::from(
                    members
                        .iter()
                        .any(|w| q.contains(w) && !selection.contains(w)),
                );
                println!(
                    "词界例 {prefix}{set} {q} 事件 {} 选句 {}",
                    event.join("|"),
                    selection.join("|")
                );
            }
            println!("词界表 {prefix}{set} {} 不同 {different} 混标点 {mixed} 选句含生词 {missing} 成员有字面无整词 {embedded}", questions.len());
        }
        previous = Some(Box::new(reader));
    }
    Ok(())
}

#[test]
#[ignore = "compare event and reading token boundaries on the same open passage"]
fn trace_primer_oov() -> Result<()> {
    let read = lessons("primer/read")?;
    let train = load::<3>("primer/train")?;
    let reader = Reader::learn(&read, &train, 31, false, None, 2, true, true, true, None)?;
    let h = &reader.memory;
    let snap = HippocampusPrefix::capture(h);
    let enc = reader.course.as_ref().unwrap().inspect();
    let describe = |tokens: &[Token]| {
        tokens
            .iter()
            .map(|t| {
                (
                    t.text.clone(),
                    t.tags.len(),
                    t.prior.len(),
                    t.inferred.len(),
                    t.memory.is_some(),
                    h.word_to_id.contains_key(&t.text),
                )
            })
            .collect::<Vec<_>>()
    };
    for name in ["primer/check", "primer/follow"] {
        let passages = lessons(&format!("{name}_read"))?;
        for [title, q] in load::<2>(name)? {
            let passage = &passages[&title];
            let graph = Graph::new(&reader, passage, &q)?;
            let mut opened = reader.open(passage);
            let event = enc.opened(&q, false, opened.as_ref());
            let mut audit_cost = Cost::default();
            let selected = reader.cycle.as_ref().unwrap().answer(
                &reader,
                passage,
                &q,
                &mut audit_cost,
            )?;
            if audit_cost.paused.is_some() {
                println!("生词核查 {q} 暂停(未完成)");
                continue;
            }
            let width = event.len();
            assert!(event
                .iter()
                .map(|t| &t.text)
                .eq(graph.rows[0][..width].iter().map(|t| &t.text)));
            println!("生词核查 {q} 提交 {selected}");
            for t in &graph.rows[0][..width] {
                if let Some(v) = &opened {
                    if !h.word_to_id.contains_key(&t.text)
                        && v.memory
                            .as_ref()
                            .is_some_and(|m| m.word_to_id.contains_key(&t.text))
                    {
                        println!(
                            "临时定位 {} 坐标 {:?} 记忆 {:?}",
                            t.text, t.grounded, t.memory
                        );
                    }
                }
            }
            println!("事件词位 {:?}", describe(&event));
            println!("选句词位 {:?}", describe(&graph.rows[0][..width]));
            println!(
                "选句原文 {:?}",
                graph
                    .rows
                    .iter()
                    .map(|row| row[width..]
                        .iter()
                        .map(|t| t.text.as_str())
                        .collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            );
            if let Some(v) = &mut opened {
                if !v.coords.is_empty() {
                    let baseline = scores(&reader, &graph);
                    v.coords.clear();
                    let no_coords =
                        scores(&reader, &Graph::with_view(&reader, passage, &q, Some(v))?);
                    v.index = None;
                    let split_only =
                        scores(&reader, &Graph::with_view(&reader, passage, &q, Some(v))?);
                    let frozen = scores(&reader, &Graph::with_view(&reader, passage, &q, None)?);
                    println!("同权重对照 {q} 完整 {baseline:?} 去临时坐标 {no_coords:?} 仅分词 {split_only:?} 无临时记忆 {frozen:?}");
                }
            }
            // A fresh memory for each control. Never feed the passage or
            // answers into the actual reader's training data.
            let mut shadow = SlimHippocampus::from_corpus(
                read.values()
                    .flatten()
                    .map(String::as_str)
                    .chain(train.iter().map(|r| r[1].as_str())),
                31,
            );
            shadow.ingest_stream(
                passage
                    .iter()
                    .map(String::as_str)
                    .chain(std::iter::once(q.as_str())),
            );
            // Re-run the existing raw-clause discovery only on the copy.
            // Report candidates, without creating a room or changing a token.
            let spans = se::reusable_spans(&shadow);
            for [a, b] in se::discover_pairs(&spans) {
                if [a.as_str(), b.as_str()]
                    .iter()
                    .any(|&w| q.contains(w) && !h.word_to_id.contains_key(w))
                {
                    let shared = spans[&a]
                        .frames
                        .intersection(&spans[&b].frames)
                        .filter(|(l, r)| l.chars().count() + r.chars().count() >= 2)
                        .collect::<Vec<_>>();
                    println!("旁路共框 {a} / {b} {shared:?}");
                }
            }
            println!(
                "旁路流式摄入 {:?}",
                shadow
                    .segment_surface(&q)
                    .iter()
                    .map(|t| t.as_str())
                    .collect::<Vec<_>>()
            );
        }
    }
    snap.verify(h)?;
    Ok(())
}

#[test]
#[ignore = "measure frozen primer room operands without opening the grading keys"]
fn trace_primer_rooms() -> Result<()> {
    let read = lessons("primer/read")?;
    let train = load::<3>("primer/train")?;
    let reader = Reader::learn(&read, &train, 31, false, None, 2, true, true, true, None)?;
    inventory(&reader.memory, 31)?;
    let enc = reader.course.as_ref().unwrap().inspect();
    let practice: Vec<_> = train
        .iter()
        .map(|[t, q, _]| [t.clone(), q.clone()])
        .collect();
    heads(enc, &practice);
    heads(enc, &load("primer/check")?);
    let mut exam = load("review")?;
    exam.extend(load("transfer")?);
    exam.extend(load("life/check")?);
    heads(enc, &exam);
    Ok(())
}

fn scores(r: &Reader, g: &Graph) -> Vec<f64> {
    let cycle = r.cycle.as_ref().unwrap();
    let raw = g.lower(&r.switch);
    (0..raw.len())
        .map(|i| {
            let incoming = g.incoming(&raw, cycle.middle.as_ref(), i);
            score(&cycle.upper, &g.enrich(&incoming, i))
        })
        .collect()
}

#[derive(Default)]
struct Changes {
    scores: usize,
    bits: usize,
}
impl Changes {
    fn compare(&mut self, a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (&x, &y) in a.iter().zip(b) {
            self.scores += usize::from(x.to_bits() != y.to_bits());
            self.bits += usize::from((x > 0.5) != (y > 0.5));
        }
    }
}

#[test]
#[ignore = "diagnostic on both grade-one curricula, no grading keys"]
fn trace_grade1_memory() -> Result<()> {
    let seed = 31;
    for extra in [false, true] {
        let mut read = lessons("read")?;
        let mut train = load::<3>("train")?;
        let original = train.len();
        if extra {
            supplement(&mut read, &mut train, true)?;
        }
        println!(
            "课堂 篇 {} 句 {} 问 {}",
            read.len(),
            read.values().map(Vec::len).sum::<usize>(),
            train.len()
        );
        let mut reader = Reader::learn(
            &read,
            &train,
            seed,
            false,
            extra.then_some(original),
            2,
            false,
            true,
            true,
            None,
        )?;
        let snapshot = HippocampusPrefix::capture(&reader.memory);
        inventory(&reader.memory, seed)?;
        let enc = reader.course.as_ref().unwrap().inspect();
        println!("关系编码器 词形 {} 上下文键 {} 房词 {} 推断词 {} 选句编码器 上下文键 {} 房词 {} 推断词 {}",
            enc.vocab.len(),enc.contexts.len(),enc.prior.len(),enc.inferred.len(),
            reader.encoder.contexts.len(),reader.encoder.prior.len(),reader.encoder.inferred.len());
        heads(
            enc,
            &train
                .iter()
                .map(|[title, q, _]| [title.clone(), q.clone()])
                .collect::<Vec<_>>(),
        );
        // Same lexicon and positions on an independent control. Disable the
        // room coordinates only. The real memory is kept intact.
        let mut control = SlimHippocampus::from_corpus(
            read.values()
                .flatten()
                .map(String::as_str)
                .chain(train.iter().map(|r| r[1].as_str())),
            seed,
        );
        snapshot.verify(&control)?;
        for p in control.postings.iter_mut().flatten() {
            p.vec3 = [0.; 3];
        }
        for r in &mut control.rooms {
            r.e1 = [0.; 3];
            r.e2 = [0.; 3];
        }
        let mut qs = load::<2>("review")?;
        qs.extend(load::<2>("transfer")?);
        qs.extend(load::<2>("life/check")?);
        read.extend(lessons("new_read")?);
        read.extend(lessons("life/check_read")?);
        heads(enc, &qs);
        let mut masked_index = Some(Arc::new(LocalIndex::build(&control)));
        let mut changes: [Changes; 3] = Default::default();
        let (mut total, mut tags, mut linked, mut recall_changes) = (0, 0, 0, 0);
        for [title, q] in &qs {
            let passage = &read[title];
            let h = &reader.memory;
            let recall = h.recall_top_k(q, 5);
            recall_changes += usize::from(recall != control.recall_top_k(q, 5));
            println!(
                "独立召回 {q} {:?} 分词 {:?}",
                recall
                    .iter()
                    .map(|(i, _)| h.room_text(*i).unwrap())
                    .collect::<Vec<_>>(),
                h.segment_surface(q)
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
            );
            let mut g = Graph::new(&reader, passage, q)?;
            let baseline = scores(&reader, &g);
            assert_eq!(
                baseline.iter().map(|&x| x > 0.5).collect::<Vec<_>>(),
                g.dense(
                    &reader.switch,
                    reader.cycle.as_ref().unwrap().middle.as_ref(),
                    &reader.cycle.as_ref().unwrap().upper
                )
            );
            total += baseline.len();
            tags += g.attached;
            linked += g
                .links
                .iter()
                .flatten()
                .map(|l| l.sources.len())
                .sum::<usize>();
            std::mem::swap(&mut reader.memory, &mut control);
            std::mem::swap(&mut reader.encoder.memory, &mut masked_index);
            let masked = Graph::new(&reader, passage, q)?;
            std::mem::swap(&mut reader.encoder.memory, &mut masked_index);
            std::mem::swap(&mut reader.memory, &mut control);
            changes[0].compare(&baseline, &scores(&reader, &masked));
            let links = std::mem::take(&mut g.links);
            g.links.resize_with(passage.len(), Vec::new);
            changes[1].compare(&baseline, &scores(&reader, &g));
            g.links = links;
            assert_eq!(
                g.rows
                    .iter()
                    .flatten()
                    .map(|w| w.prior.len())
                    .sum::<usize>(),
                g.attached
            );
            for t in g.rows.iter_mut().flatten() {
                t.prior.clear();
            }
            let no_tags = scores(&reader, &g);
            changes[2].compare(&baseline, &no_tags);
            for ((s, x), y) in passage.iter().zip(&baseline).zip(no_tags) {
                println!("选句 {q} {s} 原分 {x:.6} 遮片段 {y:.6}");
            }
        }
        snapshot.verify(&reader.memory)?;
        println!("选句工作台 问 {} 候选 {total} 挂接片段 {tags} 共词边 {linked} 遮坐标后独立召回分数或排名变化 {recall_changes}",qs.len());
        for (name, c) in ["海马体坐标", "跨句共词边", "答案片段"].iter().zip(changes)
        {
            println!("遮挡 {name} 改分 {} 改选 {}", c.scores, c.bits);
        }
    }
    Ok(())
}
