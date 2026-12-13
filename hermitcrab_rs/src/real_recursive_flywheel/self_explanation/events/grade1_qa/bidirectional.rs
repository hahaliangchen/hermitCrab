//! Linked QA workbenches. Each possible source is an actual sentence,
//! addressed by a shared occurrence, never a teacher-provided semantic slot.
//! Inference pulls lower scores on demand. Training differentiates the
//! upper decision through the same links into the lower 81x81 row.
use super::*;
mod reread;
pub(super) mod seminar;

struct Link {
    at: usize,
    sources: Vec<usize>,
}

#[derive(Default)]
struct Graph {
    rows: Vec<Vec<Token>>,
    links: Vec<Vec<Link>>,
    reading: Option<known::Reading>,
    attached: usize,
    previous: usize,
}

fn score(field: &Field, t: &[Token]) -> f64 {
    field.terms(t, None).expect("validated question window")[0].0
}

fn gain(z: f64) -> f64 {
    relu2(z).min(1.)
}

impl Graph {
    fn new(reader: &Reader, text: &[String], q: &str) -> Result<Self> {
        let opened = reader.open(text);
        Self::with_view(reader, text, q, opened.as_ref())
    }

    fn with_view(
        reader: &Reader,
        text: &[String],
        q: &str,
        view: Option<&blocks::Opening>,
    ) -> Result<Self> {
        Self::with_class(reader, text, q, view, None)
    }
    fn with_class(
        reader: &Reader,
        text: &[String],
        q: &str,
        view: Option<&blocks::Opening>,
        class: Option<&known::Classroom>,
    ) -> Result<Self> {
        let rows = text
            .iter()
            .map(|s| pair_in(&reader.memory, &reader.encoder, q, s, view))
            .collect::<Result<Vec<_>>>()?;
        // Exclude the common question prefix. Otherwise all pairs would
        // appear connected, even if the sentences have no shared word.
        let words = blocks::words(
            view.map_or(&reader.memory.lexicon, |v| &v.memory.lexicon),
            q,
        );
        Self::assemble(reader, text, q, view, &words, rows, class)
    }

    fn assemble(
        reader: &Reader,
        text: &[String],
        q: &str,
        view: Option<&blocks::Opening>,
        words: &[String],
        mut rows: Vec<Vec<Token>>,
        class: Option<&known::Classroom>,
    ) -> Result<Self> {
        let start = words.len();
        let reading = reader
            .course
            .as_ref()
            .map(|c| c.read_class(q, Some((words, view)), class))
            .transpose()?;
        let attached = reading.as_ref().map_or(0, |r| {
            rows.iter_mut()
                .zip(text)
                .map(|(row, s)| annotate(row, start, r, s))
                .sum()
        });
        let prior = prior_reading(
            reader.primer.as_deref(),
            reader.course.as_ref(),
            q,
            words,
            text,
        )?;
        let previous = prior.as_ref().map_or(0, |r| {
            rows.iter_mut()
                .zip(text)
                .map(|(row, s)| annotate(row, start, r, s))
                .sum()
        });
        let mut postings = BTreeMap::<&str, BTreeSet<usize>>::new();
        for (i, row) in rows.iter().enumerate() {
            for w in &row[start..] {
                postings.entry(&w.text).or_default().insert(i);
            }
        }
        let links = rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .skip(start)
                    .filter_map(|(at, w)| {
                        let hits = &postings[w.text.as_str()];
                        (hits.len() > 1).then(|| Link {
                            at,
                            sources: hits.iter().copied().filter(|&s| s != i).collect(),
                        })
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            rows,
            links,
            reading,
            attached,
            previous,
        })
    }

    fn lower(&self, field: &Field) -> Vec<f64> {
        self.rows.iter().map(|t| score(field, t)).collect()
    }

    // Dense reference and upper training use the normal independent atom
    // path. Equal surfaces have identical raw addresses within one encoder.
    // Each incoming edge remains a separate operand. No source answers or
    // cross-space vector sums are passed into this workbench.
    fn enrich(&self, raw: &[f64], i: usize) -> Vec<Token> {
        let mut t = self.rows[i].clone();
        for link in &self.links[i] {
            for &s in &link.sources {
                t[link.at].incoming.push(words::Edge {
                    frame: independent::Frame::Reading,
                    source: link.at,
                    depth: 0,
                    rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                    gain: gain(raw[s]),
                });
            }
        }
        t
    }

    fn incoming(&self, raw: &[f64], middle: Option<&Field>, root: usize) -> Vec<f64> {
        let Some(mid) = middle else {
            return raw.to_vec();
        };
        let mut hidden = raw.to_vec();
        hidden[root] = 0.;
        (0..raw.len())
            .map(|i| {
                if i == root {
                    0.
                } else {
                    score(mid, &self.enrich(&hidden, i))
                }
            })
            .collect()
    }

    fn dense(&self, low: &Field, middle: Option<&Field>, upper: &Field) -> Vec<bool> {
        let raw = self.lower(low);
        (0..raw.len())
            .map(|i| {
                upper
                    .predict(&self.enrich(&self.incoming(&raw, middle, i), i))
                    .is_some()
            })
            .collect()
    }

    fn demand(&self, upper: &Field, i: usize) -> Demand<'_> {
        let t = &self.rows[i];
        let links = &self.links[i];
        let mut terms = Vec::new();
        for link in links {
            let response = independent::reading_response(upper, t, link.at);
            terms.push((response, link.sources.as_slice()));
        }
        Demand {
            base: score(upper, t),
            terms,
        }
    }
    fn compile(&self, upper: &Field) -> Vec<Demand<'_>> {
        (0..self.rows.len())
            .map(|i| self.demand(upper, i))
            .collect()
    }
}

struct Demand<'a> {
    base: f64,
    terms: Vec<(independent::Response, &'a [usize])>,
}
impl Demand<'_> {
    // Never allow A -> B -> A. A root cannot endorse itself by
    // relaying through a neighbor. Chain the actual derivatives back
    // along each remaining branch, with no gradient into the root.
    fn chain(&self, raw: &[f64], middle: Option<&[Demand]>, root: usize, grad: &mut [f64]) -> f64 {
        let Some(mid) = middle else {
            return self.forward(raw, grad);
        };
        let mut masked = raw.to_vec();
        masked[root] = 0.;
        let mut jac = BTreeMap::new();
        let mut values = vec![0.; raw.len()];
        for &j in self.terms.iter().flat_map(|(_, src)| src.iter()) {
            jac.entry(j).or_insert_with(|| {
                let mut row = vec![0.; raw.len()];
                values[j] = mid[j].forward(&masked, &mut row);
                row
            });
        }
        let mut weights = vec![0.; raw.len()];
        let value = self.forward(&values, &mut weights);
        for (j, row) in jac {
            for (v, g) in grad.iter_mut().zip(row) {
                *v += weights[j] * g;
            }
        }
        value
    }
    // d upper score / d each independent lower score. Contributions to
    // one parameter accumulate only after differentiation in its frame.
    fn forward(&self, raw: &[f64], grad: &mut [f64]) -> f64 {
        let mut value = self.base;
        for (term, ids) in &self.terms {
            for &s in *ids {
                let z = raw[s];
                let g = gain(z);
                value += term.value(g);
                if z > 0. && z < 1. {
                    grad[s] += 2. * z * term.derivative(g);
                }
            }
        }
        value
    }

    fn resolve(
        &self,
        cache: &mut [Option<f64>],
        mut pull: impl FnMut(usize) -> f64,
        cost: &mut Cost,
    ) -> bool {
        let mut value = self.base;
        let (mut lo, mut hi) = (0., 0.);
        let mut pending = vec![];
        for (term, ids) in &self.terms {
            let (l, h) = term.bounds();
            for &s in *ids {
                cost.links += 1;
                if let Some(g) = cache[s] {
                    value += term.value(g);
                } else {
                    lo += l;
                    hi += h;
                    pending.push((s, term, l, h));
                }
            }
        }
        pending.sort_by(|a, b| (b.3 - b.2).total_cmp(&(a.3 - a.2)));
        // A small contribution can still flip the decision. Stop only
        // when the entire remaining interval lies on one side.
        let eps = 1e-10 * (1. + value.abs() + hi - lo);
        for (s, term, l, h) in pending {
            if value + lo > 0.5 + eps {
                return true;
            }
            if value + hi < 0.5 - eps {
                return false;
            }
            let g = *cache[s].get_or_insert_with(|| {
                cost.pulls += 1;
                gain(pull(s))
            });
            value += term.value(g);
            lo -= l;
            hi -= h;
        }
        value > 0.5
    }
}

#[derive(Default)]
pub(super) struct Cost {
    pub(super) capture: bool,
    pub(super) draft: Option<(Vec<bool>, Vec<bool>)>,
    close: reread::Stats,
    pub(super) control: Option<(String, String)>,
    previous: usize,
    prior_changed: usize,
    branch_proposed: usize,
    branch_changed: usize,
    reused: usize,
    reopened: usize,
    positions: usize,
    peers: usize,
    memory_changed: usize,
    visited: usize,
    dense: usize,
    alternatives: usize,
    proposals: usize,
    confirmed: usize,
    attached: usize,
    requests: usize,
    masked: usize,
    rows: usize,
    linked: usize,
    links: usize,
    pulls: usize,
    audited: usize,
    changed: usize,
    revised: usize,
    middle: usize,
    bottom: usize,
}
impl Cost {
    pub(super) fn report(&self) {
        self.close.report();
        if self.visited > 0 {
            if self.previous > 0 {
                println!("启蒙关系挂接 {}", self.previous);
                if self.audited > 0 {
                    println!("同权重遮启蒙关系改选 {}", self.prior_changed);
                }
            }
            println!(
                "复核分支 提议题数 {} 改读出题数 {}",
                self.branch_proposed, self.branch_changed
            );
            println!(
                "海马体 位置 {} 结构候选 {} 关系复用 {} 重开 {}",
                self.positions, self.peers, self.reused, self.reopened
            );
            if self.audited > 0 {
                println!("同权重遮海马体选句输入改变 {}", self.memory_changed);
            }
            println!(
                "关系调度 {} 异路复现 {} 提议 {} 原文确认 {} 挂接 {} 提问 {}",
                self.visited,
                self.alternatives,
                self.proposals,
                self.confirmed,
                self.attached,
                self.requests
            );
            if self.audited > 0 {
                println!("关系调度核对 {}/{}", self.visited, self.dense);
                println!("同权重遮关系改变选句 {}", self.masked);
            }
        }
        if self.audited > 0 {
            println!("递归开销 上层 {} 词位路径 {} 可达下层 {} 实查下层 {} 全量核对 {} 断流改变 {} 反传改变 {}",self.rows,self.links,self.linked,self.pulls,self.audited,self.changed,self.revised);
        }
        println!(
            "实际注意力调用 上层 {} 中层 {} 底层 {}",
            self.rows, self.middle, self.bottom
        );
    }
}

struct Lesson {
    graph: Graph,
    truth: Vec<bool>,
    order: Vec<usize>,
}
struct Check {
    lower: Vec<bool>,
    upper: Vec<bool>,
    loss: f64,
}
impl Check {
    fn preserves(&self, old: &Self) -> bool {
        self.loss < old.loss
            && [(&self.lower, &old.lower), (&self.upper, &old.upper)]
                .into_iter()
                .all(|(new, prev)| prev.iter().zip(new).all(|(&p, &n)| !p || n))
    }
}

fn rehearse(low: &mut Field, middle: Option<&Field>, upper: &Field, lessons: &[Lesson]) {
    let demands: Vec<_> = lessons.iter().map(|l| l.graph.compile(upper)).collect();
    let mids: Vec<_> = lessons
        .iter()
        .map(|l| middle.map(|mid| l.graph.compile(mid)))
        .collect();
    let assess = |trial: &Field, mut descent: Option<&mut Vec<f64>>| {
        let mut check = Check {
            lower: vec![],
            upper: vec![],
            loss: 0.,
        };
        for ((lesson, rows), mid) in lessons.iter().zip(&demands).zip(&mids) {
            let raw = lesson.graph.lower(trial);
            let mut down = vec![0.; raw.len()];
            for (i, r) in rows.iter().enumerate() {
                let label = lesson.truth[i];
                let mut grad = vec![0.; raw.len()];
                let z = r.chain(&raw, mid.as_deref(), i, &mut grad);
                if let Some(hidden) = mid {
                    let v = hidden[i].forward(&raw, &mut vec![0.; raw.len()]);
                    check.lower.push((v > 0.5) == label);
                }
                check.lower.push((raw[i] > 0.5) == label);
                check.upper.push((z > 0.5) == label);
                let residual = f64::from(label) - z;
                check.loss += residual * residual;
                for (d, g) in down.iter_mut().zip(grad) {
                    *d += residual * g;
                }
            }
            if let Some(delta) = descent.as_deref_mut() {
                for (t, weight) in lesson.graph.rows.iter().zip(down) {
                    if weight == 0. {
                        continue;
                    }
                    let (_, g) = independent::row_gradient(trial, t, None, 0).unwrap();
                    for (d, a) in delta.iter_mut().zip(g) {
                        *d += weight * a;
                    }
                }
            }
        }
        check
    };
    tune(low, "底层", assess);
}

// A middle row sees a different set of messages for each destination.
// Mask the destination before differentiating, just as in inference.
fn middle_check(
    low: &Field,
    mid: &Field,
    top: &Field,
    lessons: &[Lesson],
    mut dx: Option<&mut Vec<f64>>,
) -> Check {
    let mut check = Check {
        lower: vec![],
        upper: vec![],
        loss: 0.,
    };
    for lesson in lessons {
        let g = &lesson.graph;
        let raw = g.lower(low);
        let hidden = g.compile(mid);
        for (i, demand) in g.compile(top).iter().enumerate() {
            let mut masked = raw.clone();
            masked[i] = 0.;
            let mut unused = vec![0.; raw.len()];
            let z = hidden[i].forward(&raw, &mut unused);
            let bit = lesson.truth[i];
            check.lower.push((z > 0.5) == bit);
            let activations: Vec<_> = hidden
                .iter()
                .map(|m| m.forward(&masked, &mut unused))
                .collect();
            let mut down = vec![0.; raw.len()];
            let value = demand.forward(&activations, &mut down);
            let residual = f64::from(bit) - value;
            check.upper.push((value > 0.5) == bit);
            check.loss += residual * residual;
            if let Some(delta) = dx.as_deref_mut() {
                for (j, weight) in down.into_iter().enumerate() {
                    if j == i || weight == 0. {
                        continue;
                    }
                    let (_, grad) =
                        independent::row_gradient(mid, &g.enrich(&masked, j), None, 0).unwrap();
                    for (v, d) in delta.iter_mut().zip(grad) {
                        *v += residual * weight * d;
                    }
                }
            }
        }
    }
    check
}

fn tune(low: &mut Field, level: &str, assess: impl Fn(&Field, Option<&mut Vec<f64>>) -> Check) {
    for round in 1..=3 {
        let mut dx = vec![0.; low.blocks[0].len() * 9];
        let before = assess(low, Some(&mut dx));
        let len = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
        if len < 1e-12 || !len.is_finite() {
            break;
        }
        for x in &mut dx {
            *x /= len.max(1.);
        }
        let mut loss = before.loss;
        let step = known::backtrack(|rate| {
            let mut trial = low.clone();
            known::adjust(&mut trial.blocks[0], &dx, rate);
            let after = assess(&trial, None);
            if !after.preserves(&before) {
                return false;
            }
            loss = after.loss;
            *low = trial;
            true
        });
        println!(
            "上层回传 {round} {level}步长 {step:.6} 训练误差 {:.6} -> {loss:.6}",
            before.loss
        );
        if step == 0. {
            break;
        }
    }
}

// A teacher-approved selection may nominate only a fragment the student
// actually emitted. Each lower layer can veto it. Keep the original
// sentence as provenance, never the number of practice repetitions.
fn credits(
    low: &Field,
    mid: &Field,
    top: &Field,
    lessons: &[Lesson],
    read: &Lessons,
    train: &[[String; 3]],
) -> BTreeMap<(String, usize), String> {
    let mut accepted = BTreeMap::new();
    let mut passed = [0; 3];
    for (l, [title, q, _]) in lessons.iter().zip(train) {
        let g = &l.graph;
        let raw = g.lower(low);
        let upper = g.dense(low, Some(mid), top);
        for (i, s) in read[title].iter().enumerate() {
            if !upper[i] || !l.truth[i] {
                continue;
            }
            passed[0] += 1;
            if mid.predict(&g.enrich(&raw, i)).is_none() {
                continue;
            }
            passed[1] += 1;
            if raw[i] <= 0.5 {
                continue;
            }
            passed[2] += 1;
            for (text, frame, _) in &g.reading.as_ref().unwrap().tags {
                if s.contains(text)
                    && g.rows[i]
                        .iter()
                        .any(|w| w.prior.iter().any(|a| a.0 == *frame))
                {
                    accepted
                        .entry((q.clone(), frame / 2))
                        .or_insert_with(|| s.clone());
                }
            }
        }
    }
    println!(
        "逐层反哺 已核准选句 上层/中层/底层 {passed:?} 可复核提议 {}",
        accepted.len()
    );
    accepted
}

pub(super) struct Loop {
    guards: Vec<Lesson>,
    feedback: bool,
    detail: Option<reread::Detail>,
    upper: Field,
    middle: Option<Field>,
    before: Option<Field>,
}

// One middle readout per sentence. Its per-source contributions are
// computed lazily and kept separate so a new root can omit its own term.
struct Middle<'a> {
    demand: Demand<'a>,
    parts: BTreeMap<(usize, usize), f64>,
}
impl Middle<'_> {
    fn excluding(
        &mut self,
        root: usize,
        bottom: &mut [Option<f64>],
        mut read: impl FnMut(usize) -> f64,
    ) -> f64 {
        let mut value = self.demand.base;
        for (slot, (term, sources)) in self.demand.terms.iter().enumerate() {
            for &s in *sources {
                if s == root {
                    continue;
                }
                value += *self.parts.entry((slot, s)).or_insert_with(|| {
                    let g = *bottom[s].get_or_insert_with(|| gain(read(s)));
                    term.value(g)
                });
            }
        }
        value
    }
}

impl Loop {
    pub(super) fn fit(
        reader: &mut Reader,
        read: &Lessons,
        train: &[[String; 3]],
        balanced: bool,
        rounds: usize,
        audit: bool,
        hops: usize,
        feedback: bool,
    ) -> Result<Self> {
        let mut lessons = Vec::new();
        for [title, q, a] in train {
            let passage = &read[title];
            let truth = labels(passage, a)?;
            let order = schedule(&truth, balanced);
            lessons.push(Lesson {
                graph: Graph::new(reader, passage, q)?,
                truth,
                order,
            });
        }
        let before = audit.then(|| reader.switch.clone());
        let mut middle = None;
        for depth in 1..=hops {
            println!("反馈层 {depth}");
            let stub = Story {
                event: "",
                rest: vec![],
            };
            let mut examples = Vec::new();
            let mut labels = Vec::new();
            for l in &lessons {
                let raw = l.graph.lower(&reader.switch);
                let encoded: Vec<_> = (0..raw.len())
                    .map(|i| {
                        l.graph
                            .enrich(&l.graph.incoming(&raw, middle.as_ref(), i), i)
                    })
                    .collect();
                for &i in &l.order {
                    let t = encoded[i].clone();
                    examples.push((t.clone(), t, &stub));
                    labels.push(l.truth[i]);
                }
            }
            let old = reader.primer.as_ref().and_then(|p| p.cycle.as_ref());
            let upper = independent::continue_switch(
                &examples,
                &reader.encoder,
                &labels,
                reader.encoder.seed,
                rounds,
                old.and_then(|c| {
                    if depth == hops {
                        Some(&c.upper)
                    } else {
                        c.middle.as_ref()
                    }
                }),
            );
            if feedback {
                if let Some(mid) = middle.as_mut() {
                    tune(mid, "中层", |trial, dx| {
                        middle_check(&reader.switch, trial, &upper, &lessons, dx)
                    });
                }
            }
            rehearse(&mut reader.switch, middle.as_ref(), &upper, &lessons);
            if depth == hops {
                if feedback {
                    if let (Some(course), Some(mid)) = (&mut reader.course, &middle) {
                        let approved = credits(&reader.switch, mid, &upper, &lessons, read, train);
                        course.consolidate(&mut reader.memory, Some(&approved));
                    }
                }
                let detail = if reader.reread {
                    reread::Detail::fit(reader, read, train, &lessons, rounds)?
                } else {
                    None
                };
                return Ok(Self {
                    guards: lessons,
                    feedback,
                    detail,
                    upper,
                    before,
                    middle,
                });
            }
            middle = Some(upper);
        }
        unreachable!("at least one hop")
    }

    pub(super) fn answer(
        &self,
        reader: &Reader,
        text: &[String],
        q: &str,
        cost: &mut Cost,
    ) -> Result<String> {
        let mut graph = Graph::new(reader, text, q)?;
        cost.previous += graph.previous;
        if let Some(r) = &graph.reading {
            cost.reused += r.reused;
            cost.branch_proposed += usize::from(r.branch_proposed);
            cost.branch_changed += usize::from(r.branch_changed);
            cost.reopened += r.reopened;
            for (.., peer) in graph.rows.iter().flatten().filter_map(|t| t.memory) {
                cost.positions += 1;
                cost.peers += usize::from(peer.is_some());
            }
            cost.visited += r.visited;
            cost.dense += r.dense;
            if reader.verbose {
                println!(
                    "  提交前 {q} 片段 {:?} 原文确认 {} 挂接 {} 待问 {:?}",
                    r.tags.iter().map(|v| v.0.as_str()).collect::<Vec<_>>(),
                    r.confirmed,
                    graph.attached,
                    r.question
                );
            }
            cost.alternatives += r.alternatives;
            cost.proposals += r.tags.len();
            cost.confirmed += r.confirmed;
            cost.attached += graph.attached;
            cost.requests += usize::from(r.question.is_some());
        }
        let demands = graph.compile(&self.upper);
        let mut cache = vec![None; text.len()];
        let mut reached = vec![false; text.len()];
        for links in &graph.links {
            for link in links {
                for &s in &link.sources {
                    reached[s] = true;
                }
            }
        }
        cost.linked += if self.middle.is_some() {
            graph
                .links
                .iter()
                .map(|links| {
                    links
                        .iter()
                        .flat_map(|l| l.sources.iter())
                        .collect::<BTreeSet<_>>()
                        .len()
                })
                .sum::<usize>()
        } else {
            reached.iter().filter(|&&x| x).count()
        };
        cost.rows += text.len();
        let mut mids = BTreeMap::new();
        let mut bottom = vec![None; text.len()];
        let mut chosen = vec![];
        for (i, d) in demands.iter().enumerate() {
            // Middle predictions depend on the excluded destination. The
            // lower scores and the middle blocks themselves do not.
            if self.middle.is_some() {
                cache.fill(None);
            }
            let low = |s: usize| score(&reader.switch, &graph.rows[s]);
            chosen.push(d.resolve(
                &mut cache,
                |j| {
                    let Some(mid) = &self.middle else {
                        return low(j);
                    };
                    mids.entry(j)
                        .or_insert_with(|| Middle {
                            demand: graph.demand(mid, j),
                            parts: BTreeMap::new(),
                        })
                        .excluding(i, &mut bottom, low)
                },
                cost,
            ));
        }
        cost.middle += mids.len();
        cost.bottom += (if self.middle.is_some() {
            &bottom
        } else {
            &cache
        })
        .iter()
        .flatten()
        .count();
        let mut final_bits = chosen.clone();
        let mut intact = chosen.clone();
        if reader.reread {
            if let Some(detail) = &self.detail {
                let empty = !chosen.iter().any(|&b| b);
                let disputed: Vec<_> = chosen
                    .iter()
                    .zip(&demands)
                    .enumerate()
                    .map(|(i, (&yes, d))| {
                        empty
                            || (d.base > 0.5) != yes
                            || bottom[i].map_or_else(
                                || {
                                    // A selected root may not have been requested
                                    // as a source by any other sentence.
                                    if !yes {
                                        return false;
                                    }
                                    cost.bottom += 1;
                                    score(&reader.switch, &graph.rows[i]) <= 0.5
                                },
                                |g| (g > 0.25) != yes,
                            )
                    })
                    .collect();
                if disputed.iter().any(|&b| b) {
                    intact = detail.resolve(
                        reader,
                        text,
                        q,
                        &disputed,
                        &mut final_bits,
                        &mut cost.close,
                        self.before.as_ref().map(|_| &graph),
                        None,
                    )?;
                }
            }
        }
        if let Some(before) = &self.before {
            let render = |bits: &[bool]| {
                text.iter()
                    .zip(bits)
                    .filter_map(|(s, b)| b.then_some(s.as_str()))
                    .collect::<String>()
            };
            cost.control = Some((render(&chosen), render(&intact)));
            // Separate diagnostics only. Neither reference can change the
            // answer, its search budget, or the teacher's training batch.
            let dense = graph.dense(&reader.switch, self.middle.as_ref(), &self.upper);
            if dense != chosen {
                return Err(format!("sparse/dense disagreement on {q}").into());
            }
            cost.audited += text.len();
            cost.changed += chosen
                .iter()
                .zip(&demands)
                .filter(|(b, d)| **b != (d.base > 0.5))
                .count();
            cost.revised += chosen
                .iter()
                .zip(graph.dense(before, self.middle.as_ref(), &self.upper))
                .filter(|(b, old)| **b != *old)
                .count();
            if reader.course.is_some() {
                let saved: Vec<_> = graph
                    .rows
                    .iter_mut()
                    .flatten()
                    .map(|t| t.memory.take())
                    .collect();
                cost.memory_changed += chosen
                    .iter()
                    .zip(graph.dense(&reader.switch, self.middle.as_ref(), &self.upper))
                    .filter(|(b, old)| **b != *old)
                    .count();
                for (t, value) in graph.rows.iter_mut().flatten().zip(saved) {
                    t.memory = value;
                }
            }
            if graph.previous > 0 {
                let boundary = reader.course.as_ref().unwrap().frame_count();
                for t in graph.rows.iter_mut().flatten() {
                    t.prior.retain(|(id, _)| *id < boundary);
                }
                cost.prior_changed += chosen
                    .iter()
                    .zip(graph.dense(&reader.switch, self.middle.as_ref(), &self.upper))
                    .filter(|(b, old)| **b != *old)
                    .count();
            }
            if graph.attached > 0 {
                for token in graph.rows.iter_mut().flatten() {
                    token.prior.clear();
                }
                cost.masked += chosen
                    .iter()
                    .zip(graph.dense(&reader.switch, self.middle.as_ref(), &self.upper))
                    .filter(|(b, old)| **b != *old)
                    .count();
            }
        }
        if cost.capture {
            cost.draft = Some((final_bits.clone(), chosen));
        }
        Ok(text
            .iter()
            .zip(final_bits)
            .filter_map(|(s, yes)| yes.then_some(s.as_str()))
            .collect())
    }
}

#[cfg(test)]
mod memory_audit;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn question_prefix_is_never_a_bridge_and_reverse_matches_differences() -> Result<()> {
        let read = lessons("read")?;
        let train = load("train")?;
        let reader = Reader::learn(&read, &train, 31, false, None, 2, true, false, false, None)?;
        let cycle = reader.cycle.as_ref().unwrap();
        let unrelated = Graph::new(&reader, &["甲乙。".into(), "丙丁。".into()], "甲乙丙丁？")?;
        assert!(unrelated.links.iter().all(|links| links.is_empty()));
        let mut signal = false;
        let mut through_middle = false;
        let mut cost = Cost::default();
        for [title, q] in load("review")? {
            let g = Graph::new(&reader, &read[&title], &q)?;
            let raw = vec![0.4; g.rows.len()];
            let mid = g.compile(cycle.middle.as_ref().unwrap());
            for (i, d) in g.compile(&cycle.upper).iter().enumerate() {
                let mut partial = vec![0.; g.rows.len()];
                let f = d.forward(&raw, &mut partial);
                assert!((f - score(&cycle.upper, &g.enrich(&raw, i))).abs() < 1e-9);
                assert_eq!(partial[i], 0.);
                for (s, &v) in partial.iter().enumerate() {
                    if v.abs() < 1e-9 {
                        continue;
                    }
                    signal = true;
                    let shifted = |delta| {
                        let mut x = raw.clone();
                        x[s] += delta;
                        score(&cycle.upper, &g.enrich(&x, i))
                    };
                    let numerical = (shifted(1e-5) - shifted(-1e-5)) / 2e-5;
                    assert!((v - numerical).abs() < 1e-6);
                }
                partial.fill(0.);
                let z = d.chain(&raw, Some(&mid), i, &mut partial);
                let dense = |s: usize, delta: f64| {
                    let mut x = raw.clone();
                    x[s] += delta;
                    let v = g.incoming(&x, cycle.middle.as_ref(), i);
                    score(&cycle.upper, &g.enrich(&v, i))
                };
                assert!((z - dense(i, 0.)).abs() < 1e-9);
                assert_eq!(partial[i], 0.);
                assert_eq!(dense(i, 0.), dense(i, 0.4));
                for (s, &v) in partial.iter().enumerate() {
                    if v.abs() < 1e-9 {
                        continue;
                    }
                    through_middle = true;
                    let numeric = (dense(s, 1e-5) - dense(s, -1e-5)) / 2e-5;
                    assert!((v - numeric).abs() < 1e-6);
                }
            }
            cycle.answer(&reader, &read[&title], &q, &mut cost)?;
        }
        assert!(signal && through_middle);
        let mut lessons = vec![];
        for [title, q, a] in train.iter().take(6) {
            lessons.push(Lesson {
                graph: Graph::new(&reader, &read[title], q)?,
                truth: labels(&read[title], a)?,
                order: vec![],
            });
        }
        let middle = cycle.middle.as_ref().unwrap();
        let mut delta = vec![0.; middle.blocks[0].len() * 9];
        middle_check(
            &reader.switch,
            middle,
            &cycle.upper,
            &lessons,
            Some(&mut delta),
        );
        let (idx, &best) = delta
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        assert!(best.abs() > 1e-10);
        let error = |step: f64| {
            let mut trial = middle.clone();
            trial.blocks[0][idx / 9][idx % 9 / 3][idx % 3] += step;
            middle_check(&reader.switch, &trial, &cycle.upper, &lessons, None).loss
        };
        let num = (error(1e-6) - error(-1e-6)) / 2e-6;
        assert!(
            (num + 2. * best).abs() < 1e-5 * (1. + num.abs()),
            "{num} vs {}",
            -2. * best
        );
        assert_eq!(cost.rows, cost.audited);
        assert!(cost.pulls > 0 && cost.pulls < cost.linked);
        assert!(cost.middle <= cost.rows && cost.bottom <= cost.rows);
        Ok(())
    }

    #[test]
    fn lower_and_upper_replay_veto_regression() {
        let old = Check {
            lower: vec![true, false],
            upper: vec![false, true],
            loss: 1.,
        };
        let mut trial = Check {
            lower: vec![false, true],
            upper: vec![true, true],
            loss: 0.5,
        };
        assert!(!trial.preserves(&old));
        trial.lower[0] = true;
        assert!(trial.preserves(&old));
        trial.upper[1] = false;
        assert!(!trial.preserves(&old));
    }
}
