//! Linked QA workbenches. Each possible source is an actual sentence,
//! addressed by a shared occurrence, never a teacher-provided semantic slot.
//! Inference pulls lower scores on demand. Training differentiates the
//! upper decision through the same links into the lower 81x81 row.
use super::*;
pub(super) mod assembly;
pub(super) mod inference;
mod reread;
#[cfg(test)]
mod attenuation;
#[cfg(test)]
mod bridge_probe;
#[cfg(test)]
mod direction;
pub(super) mod seminar;

struct Link {
    at: usize,
    frame: independent::Frame,
    sources: Vec<usize>,
}

#[derive(Default)]
struct Graph {
    rows: Vec<Vec<Token>>,
    /// Pre-abstraction Layer-0 rows for frozen `switch` whenever `A#k` higher-layer
    /// abstract relations are attached to `rows` for `middle` & `upper`.
    base_rows: Option<Vec<Vec<Token>>>,
    links: Vec<Vec<Link>>,
    local_meta: BTreeMap<usize, blocks::RoomInfo>,
    reading: Option<known::Reading>,
    attached: usize,
    previous: usize,
    role_bridges: usize,
    intersection: chunks::IntersectionStats,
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
        let mut rows = Vec::with_capacity(text.len());
        let mut intersection = chunks::IntersectionStats::default();
        for s in text {
            let (row, st) = pair_in_stats(&reader.memory, &reader.encoder, q, s, view)?;
            rows.push(row);
            intersection.add(st);
        }
        // Exclude the common question prefix. Otherwise all pairs would
        // appear connected, even if the sentences have no shared word.
        let words = blocks::words(
            view.map_or(&reader.memory.lexicon, |v| {
                v.lexicon(&reader.memory.lexicon)
            }),
            q,
        );
        let mut g = Self::assemble(reader, text, q, view, &words, rows, class)?;
        g.intersection = intersection;
        Ok(g)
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
                let mut out = Vec::new();
                for (at, w) in row.iter().enumerate().skip(start) {
                    let hits = &postings[w.text.as_str()];
                    if hits.len() <= 1 {
                        continue;
                    }
                    let prev: Vec<_> = hits.iter().copied().filter(|&s| s < i).collect();
                    if !prev.is_empty() {
                        out.push(Link {
                            at,
                            frame: independent::Frame::ReadingPrev,
                            sources: prev,
                        });
                    }
                    let next: Vec<_> = hits.iter().copied().filter(|&s| s > i).collect();
                    if !next.is_empty() {
                        out.push(Link {
                            at,
                            frame: independent::Frame::ReadingNext,
                            sources: next,
                        });
                    }
                }
                out
            })
            .collect();
        Ok(Self {
            rows,
            base_rows: None,
            links,
            local_meta: view.map(|v| v.meta.clone()).unwrap_or_default(),
            reading,
            attached,
            previous,
            role_bridges: view.map_or(0, |v| v.bridges.len()),
            intersection: chunks::IntersectionStats::default(),
        })
    }

    fn lower_rows(&self) -> &[Vec<Token>] {
        self.base_rows.as_deref().unwrap_or(&self.rows)
    }

    fn lower(&self, field: &Field) -> Vec<f64> {
        self.lower_rows().iter().map(|t| score(field, t)).collect()
    }

    fn apply_abstract(&mut self, bank: &chunks::AbstractRelationBank, book: Option<&blocks::Book>) {
        if bank.words.is_empty() {
            return;
        }
        if self.base_rows.is_none() {
            self.base_rows = Some(self.rows.clone());
        }
        let local_meta = &self.local_meta;
        for row in &mut self.rows {
            bank.apply(row, |id| {
                local_meta.get(&id).or_else(|| book.and_then(|b| b.meta.get(&id)))
            });
        }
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
                    frame: link.frame,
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

    fn scores(&self, low: &Field, middle: Option<&Field>, upper: &Field) -> Vec<f64> {
        let raw = self.lower(low);
        (0..raw.len())
            .map(|i| score(upper, &self.enrich(&self.incoming(&raw, middle, i), i)))
            .collect()
    }

    fn demand(&self, upper: &Field, i: usize) -> Demand<'_> {
        let t = &self.rows[i];
        let links = &self.links[i];
        let mut terms = Vec::new();
        for link in links {
            let response = independent::reading_response(upper, t, link.at, link.frame);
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

/// Preserved checkpoint returned when directed exploration pauses at `TerminationReason::BudgetReached`
/// (B41 / R6). Passed back to `Loop::resume_answer` to continue directly from the saved
/// `ExplorationState` without reopening the passage or restarting from initial atoms.
pub(super) struct PausedAnswer {
    text: Vec<String>,
    question: String,
    opening: Option<blocks::Opening>,
    graph: Graph,
    base_scores: Vec<f64>,
    q_vec: independent::ActiveDVec,
    s_vecs: Vec<independent::ActiveDVec>,
    y2: Vec<f64>,
    atoms: Vec<inference::Atom>,
    disputed: Vec<bool>,
    state: Box<inference::explore::ExplorationState>,
}

impl PausedAnswer {
    #[cfg(test)]
    fn state(&self) -> &inference::explore::ExplorationState {
        &self.state
    }
}

/// Explicit outcome of `Loop::answer_resumable` / `Loop::resume_answer` distinguishing natural
/// completion from a compute-budget pause (`BudgetReached`).
pub(super) enum AnswerOutcome {
    Completed(String),
    Paused {
        partial: String,
        checkpoint: Box<PausedAnswer>,
    },
}

#[derive(Default)]
pub(super) struct Cost {
    pub(super) route: Option<assembly::Trace>,
    /// Populated when compatibility `Loop::answer` pauses at `BudgetReached` so the caller never
    /// silently loses the resumable checkpoint (cleared at the start of every call).
    pub(super) paused: Option<Box<PausedAnswer>>,
    dual_rows: [usize; 3],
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
    recall_asked: usize,
    recall_eligible: usize,
    recall_predicted: usize,
    cross_changed: usize,
    fold: independent::FoldStats,
    role_bridges: usize,
    intersection: chunks::IntersectionStats,
}
/// B69: When `assembly` closes on a structural branch (`asm_bits`), narrow it to the reader's
/// intent-supervised `chosen` subset only when `chosen` is a non-empty subset strictly inside
/// `asm_bits` AND agrees with `base_chosen` (trained `Field` readout). Keeps full `asm_bits`
/// on unseen multi-hop swaps (`base_chosen == []`), single-hop `M1`-only lifts (B36 Case C),
/// and whenever `chosen` spills onto a rival branch.
fn narrow_closed_assembly(
    asm_bits: Vec<bool>,
    chosen: &[bool],
    base_chosen: &[bool],
    covers_roots: bool,
) -> Vec<bool> {
    if covers_roots
        && chosen.len() == asm_bits.len()
        && base_chosen == chosen
        && chosen.iter().any(|&c| c)
        && chosen.iter().zip(&asm_bits).all(|(&c, &a)| !c || a)
    {
        chosen.to_vec()
    } else {
        asm_bits
    }
}

impl Cost {
    fn route_answer(
        &mut self,
        trace: assembly::Trace,
        text: &[String],
        q: &str,
        verbose: bool,
        narrow: Option<(&[bool], &[bool])>,
    ) -> Result<Option<String>> {
        if verbose && (trace.accepted() || trace.inference.is_none()) {
            println!("关系装配轨迹 {q} {}", serde_json::to_string(&trace)?);
        }
        let answer = trace.bits(text.len()).map(|asm| match narrow {
            Some((chosen, base_chosen)) => {
                let covers = trace.covers_all_roots(chosen);
                narrow_closed_assembly(asm, chosen, base_chosen, covers)
            }
            None => asm,
        });
        self.route = Some(trace);
        let Some(bits) = answer else { return Ok(None) };
        if self.capture {
            self.draft = Some((bits.clone(), bits.clone()));
        }
        self.control = None;
        Ok(Some(
            text.iter()
                .zip(bits)
                .filter_map(|(s, yes)| yes.then_some(s.as_str()))
                .collect(),
        ))
    }

    pub(super) fn report(&self) {
        if self.dual_rows[0] > 0 {
            println!(
                "双层输入另算 底层 {} 中层 {} 上层 {}",
                self.dual_rows[0], self.dual_rows[1], self.dual_rows[2]
            );
        }
        self.close.report();
        if self.fold.rows > 0 {
            let rate = if self.fold.pairs_total > 0 {
                100.0
                    * (self.fold.pairs_total - self.fold.pairs_evaluated) as f64
                    / self.fold.pairs_total as f64
            } else {
                0.0
            };
            println!(
                "同房折叠 句次 {} 房总/命中/排除 {}/{}/{} 跨组总/展开/剪枝 {}/{}/{} 3D对 {}/{} 剪枝率 {:.1}% 分层早停 T0/T1/T2 {}/{}/{} 升级T2 {}(对{}) 同权重遮跨关系改选 {}",
                self.fold.rows,
                self.fold.same_room_total,
                self.fold.same_room_hits,
                self.fold.same_room_eliminated,
                self.fold.cross_groups_total,
                self.fold.cross_groups_unfolded,
                self.fold.cross_groups_pruned,
                self.fold.pairs_evaluated,
                self.fold.pairs_total,
                rate,
                self.fold.t0_stops,
                self.fold.t1_stops,
                self.fold.t2_stops,
                self.fold.t2_escalations,
                self.fold.t2_pairs_evaluated,
                self.cross_changed
            );
        }
        if self.intersection.checked > 0 || self.role_bridges > 0 {
            println!(
                "高阶关系闭环 SO(3)角色桥 {} 交点反推 检验 {} 闭环 {} 补全底层 {} 冲突拦截 {}",
                self.role_bridges,
                self.intersection.checked,
                self.intersection.closed,
                self.intersection.recovered,
                self.intersection.vetoed
            );
        }
        if self.visited > 0 {
            println!(
                "召回漏斗 派发 {} 准入 {} 预测 {} 挂接 {}",
                self.recall_asked, self.recall_eligible, self.recall_predicted, self.attached
            );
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
                for (t, weight) in lesson.graph.lower_rows().iter().zip(down) {
                    if weight == 0. {
                        continue;
                    }
                    let (_, g) = independent::all_rows_gradient(trial, t, None).unwrap();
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
                        independent::all_rows_gradient(mid, &g.enrich(&masked, j), None).unwrap();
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
    let total_params = low.blocks.len() * low.blocks.first().map_or(0, Vec::len) * 9;
    if total_params == 0 {
        return;
    }
    for round in 1..=6 {
        let mut dx = vec![0.; total_params];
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
            independent::adjust_all_rows(&mut trial, &dx, rate);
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
        if step == 0. || (before.loss - loss) < 1e-5 {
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

type TrainingPassage = (
    Vec<f64>,
    Vec<f64>,
    independent::ActiveDVec,
    Vec<independent::ActiveDVec>,
    Vec<bool>,
);
type MainRead = (
    Vec<f64>,
    independent::ActiveDVec,
    Vec<independent::ActiveDVec>,
);

pub(super) struct Loop {
    guards: Vec<Lesson>,
    feedback: bool,
    detail: Option<reread::Detail>,
    pub(super) abstract_bank: chunks::AbstractRelationBank,
    pub(super) dual: Option<independent::DualDynamicAttn>,
    upper: Field,
    middle: Option<Field>,
    before: Option<Field>,
}

/// Verified-route exclusion + contrastive component stripping:
/// On every positive training row already solved by `switch`, mask out settled global
/// `D#` rooms ("已被验证过的正确关系不参加计算"). If an alternative route STILL solves it
/// ("殊途同归"), ablate each surviving role class one by one ("找不同去成分") to extract
/// the minimal necessary core, then abstract cross-passage invariants into `A#k (3x6·抽)`.
fn discover_abstract_bank(
    switch: &Field,
    lessons: &[Lesson],
    book: Option<&blocks::Book>,
    train: &[[String; 3]],
    seed: u64,
) -> chunks::AbstractRelationBank {
    let mut witnesses: Vec<(String, Vec<chunks::RoleClass>, usize)> = Vec::new();
    for (lesson, [title, _, _]) in lessons.iter().zip(train) {
        let local_meta = &lesson.graph.local_meta;
        let room_info = |id: usize| {
            local_meta
                .get(&id)
                .or_else(|| book.and_then(|b| b.meta.get(&id)))
        };
        for (i, row) in lesson.graph.lower_rows().iter().enumerate() {
            if !lesson.truth[i] {
                continue;
            }
            // 1. Primary route already verified correct.
            if score(switch, row) <= 0.5 {
                continue;
            }
            // 2. Exclude settled memorized rooms (D#) and verify convergence ("殊途同归").
            let Some(alt_score) = independent::score_without_settled_ground(switch, row) else {
                continue;
            };
            if alt_score <= 0.5 {
                continue;
            }
            let settled_dropped: usize = row
                .iter()
                .flat_map(|t| t.grounded.iter())
                .filter(|&&(slot, _)| slot < blocks::FRONTIER_GROUND_BASE)
                .count();
            // 3. Collect surviving transferable role classes on the alternative route.
            let mut present_roles = BTreeSet::new();
            for t in row {
                for &(slot, _) in &t.grounded {
                    if slot < blocks::FRONTIER_GROUND_BASE {
                        continue;
                    }
                    if let Some(info) = room_info(slot) {
                        if let Some(rc) = chunks::RoleClass::classify_room(info) {
                            present_roles.insert(rc);
                        }
                    }
                }
            }
            // 4. Component stripping ("找不同去成分"): ablate each role class one by one
            //    with settled D# still masked; keep only role classes whose removal actually
            //    reduces the alternative score.
            let mut core = Vec::new();
            let mut dispensable = 0usize;
            for &rc in &present_roles {
                let mut ablated = row.clone();
                for t in &mut ablated {
                    t.grounded.retain(|&(slot, _)| {
                        if slot < blocks::FRONTIER_GROUND_BASE {
                            return true;
                        }
                        !room_info(slot)
                            .and_then(chunks::RoleClass::classify_room)
                            .is_some_and(|c| c == rc)
                    });
                }
                let without_rc = independent::score_without_settled_ground(switch, &ablated)
                    .unwrap_or(alt_score);
                if alt_score - without_rc > 1e-4 || without_rc <= 0.5 {
                    core.push(rc);
                } else {
                    dispensable += 1;
                }
            }
            if !core.is_empty() {
                witnesses.push((title.clone(), core, settled_dropped + dispensable));
            }
        }
    }
    chunks::AbstractRelationBank::discover(&witnesses, seed, 4)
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

fn sparse_read(
    reader: &Reader,
    graph: &Graph,
    middle: Option<&Field>,
    demands: &[Demand<'_>],
    cost: &mut Cost,
) -> (Vec<bool>, Vec<Option<f64>>) {
    let mut cache = vec![None; graph.rows.len()];
    let mut reached = vec![false; graph.rows.len()];
    for links in &graph.links {
        for link in links {
            for &s in &link.sources {
                reached[s] = true;
            }
        }
    }
    cost.linked += if middle.is_some() {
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
    cost.rows += graph.rows.len();
    let mut mids = BTreeMap::new();
    let mut bottom = vec![None; graph.rows.len()];
    let mut chosen = vec![];
    for (i, d) in demands.iter().enumerate() {
        // Middle predictions depend on the excluded destination. The
        // lower scores and the middle blocks themselves do not.
        if middle.is_some() {
            cache.fill(None);
        }
        let low = |s: usize| score(&reader.switch, &graph.lower_rows()[s]);
        chosen.push(d.resolve(
            &mut cache,
            |j| {
                let Some(mid) = middle else {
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
    cost.bottom += (if middle.is_some() { &bottom } else { &cache })
        .iter()
        .flatten()
        .count();
    (chosen, bottom)
}

fn disputed_rows(
    reader: &Reader,
    graph: &Graph,
    chosen: &[bool],
    demands: &[Demand<'_>],
    bottom: &[Option<f64>],
    cost: &mut Cost,
) -> Vec<bool> {
    let empty = !chosen.iter().any(|&b| b);
    chosen
        .iter()
        .zip(demands)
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
                        score(&reader.switch, &graph.lower_rows()[i]) <= 0.5
                    },
                    |g| (g > 0.25) != yes,
                )
        })
        .collect()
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
        let abstract_bank = if reader.cross {
            let bank = discover_abstract_bank(
                &reader.switch,
                &lessons,
                reader.encoder.book.as_deref(),
                train,
                reader.encoder.seed,
            );
            println!(
                "殊途同归抽象 收敛证 {} 去成分 {} 抽象新层 {} 个{}",
                bank.convergent_rows,
                bank.stripped_components,
                bank.words.len(),
                if bank.words.is_empty() {
                    String::new()
                } else {
                    format!(": {}", bank.summary())
                }
            );
            for l in &mut lessons {
                l.graph
                    .apply_abstract(&bank, reader.encoder.book.as_deref());
            }
            bank
        } else {
            chunks::AbstractRelationBank::default()
        };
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
            let upper = independent::continue_switch_layered(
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
                reader.cross,
                true,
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
                let mut detail = if reader.reread {
                    reread::Detail::fit(reader, read, train, &lessons, rounds)?
                } else {
                    None
                };
                // Fit Dynamic D×D Zero-Padded Residual-Free Dual-Layer Cross-Relation Attn (M1 + M2):
                // - Inherit from primer so multi-hop relation skills carry into grade1.
                // - Train on BOTH masked-shortcut base (hiding D# and private wb!) and full base
                //   so M1 & M2 learn true transferable 1-hop + 2-hop cross-relation geometry!
                let dual = if reader.cross {
                    let mut model = reader
                        .primer
                        .as_ref()
                        .and_then(|p| p.cycle.as_ref())
                        .and_then(|c| c.dual.clone())
                        .unwrap_or_else(independent::DualDynamicAttn::new);
                    let book_meta = reader.encoder.book.as_deref().map(|b| &b.meta);
                    let chunk_meta = reader.encoder.book.as_deref().map(|b| &b.chunks.meta);
                    let mut packed = Vec::with_capacity(lessons.len());
                    for l in &lessons {
                        let base_full = l.graph.scores(&reader.switch, middle.as_ref(), &upper);
                        let raw = l.graph.lower(&reader.switch);
                        let enriched: Vec<Vec<Token>> = (0..raw.len())
                            .map(|i| {
                                l.graph
                                    .enrich(&l.graph.incoming(&raw, middle.as_ref(), i), i)
                            })
                            .collect();
                        let base_masked: Vec<f64> = enriched
                            .iter()
                            .enumerate()
                            .map(|(i, row)| {
                                independent::score_without_settled_ground(&upper, row)
                                    .unwrap_or(base_full[i])
                            })
                            .collect();
                        let local_meta = &l.graph.local_meta;
                        let room_info = |id: usize| {
                            abstract_bank
                                .room_meta
                                .get(&id)
                                .or_else(|| local_meta.get(&id))
                                .or_else(|| chunk_meta.and_then(|m| m.get(&id)))
                                .or_else(|| book_meta.and_then(|m| m.get(&id)))
                        };
                        let (q_vec, s_vecs, max_ch) =
                            independent::pack_active_passage(&enriched, room_info);
                        model.channels = model.channels.max(max_ch);
                        #[cfg(test)]
                        direction::early::alternative(&upper, &enriched);
                        packed.push((base_full, base_masked, q_vec, s_vecs, l.truth.clone()));
                    }
                    let eval_suite = |m: &independent::DualDynamicAttn| -> (usize, f64) {
                        let mut exact = 0usize;
                        let mut masked_loss = 0.0;
                        for (bf, bm, qv, svs, tr) in &packed {
                            let (_, _, _, y_full) = m.forward_passage(bf, qv, svs);
                            if y_full.iter().zip(tr).all(|(&y, &t)| (y > 0.5) == t) {
                                exact += 1;
                            }
                            let (_, _, _, y_mask) = m.forward_passage(bm, qv, svs);
                            for (&y, &t) in y_mask.iter().zip(tr) {
                                let tgt = if t { 1.0 } else { 0.0 };
                                masked_loss += 0.5 * (y - tgt).powi(2);
                            }
                        }
                        (exact, masked_loss)
                    };
                    let (before_exact, before_loss) = eval_suite(&model);
                    let mut best = model.clone();
                    let mut best_score = (before_exact, -before_loss);
                    for _ in 0..8 {
                        for (_i, (bf, bm, qv, svs, tr)) in packed.iter().enumerate() {
                            #[cfg(test)]
                            direction::early::observe(&model, _i, &packed[_i], true);
                            model.step_passage(bm, qv, svs, tr, 0.005, 2e-2);
                            #[cfg(test)]
                            direction::early::observe(&model, _i, &packed[_i], false);
                            model.step_passage(bf, qv, svs, tr, 0.008, 2e-2);
                        }
                        let (ex, ml) = eval_suite(&model);
                        if ex >= best_score.0 && (ex > best_score.0 || -ml > best_score.1) {
                            best = model.clone();
                            best_score = (ex, -ml);
                        }
                    }
                    let (after_exact, after_loss) = eval_suite(&best);
                    println!(
                        "双层动态D×D 活跃维 {}×{} M1块 {} M2块 {} 遮捷径误差 {:.4} -> {:.4} 训练整题 {}/{} -> {}/{}",
                        best.active_dim(),
                        best.active_dim(),
                        best.m1.len(),
                        best.m2.len(),
                        before_loss,
                        after_loss,
                        before_exact,
                        packed.len(),
                        after_exact,
                        packed.len(),
                    );
                    if let Some(detail) = &mut detail {
                        detail.fit_relations(
                            reader,
                            read,
                            train,
                            &lessons,
                            &abstract_bank,
                            &upper,
                            middle.as_ref(),
                            &best,
                            &packed,
                        )?;
                    }
                    Some(best)
                } else {
                    None
                };
                return Ok(Self {
                    guards: lessons,
                    feedback,
                    detail,
                    abstract_bank,
                    dual,
                    upper,
                    before,
                    middle,
                });
            }
            middle = Some(upper);
        }
        unreachable!("at least one hop")
    }

    pub(super) fn apply_lexicon_feedback(&self, memory: &mut SlimHippocampus) -> usize {
        let Some(detail) = &self.detail else {
            return 0;
        };
        let mut applied = 0usize;
        for (parent, parts) in &detail.verified_splits {
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            if memory.feedback_split_word(parent, &refs) {
                applied += 1;
            }
        }
        applied
    }

    fn pack(
        &self,
        reader: &Reader,
        graph: &Graph,
        enriched: &[Vec<Token>],
    ) -> (independent::ActiveDVec, Vec<independent::ActiveDVec>) {
        self.pack_with_origins(reader, graph, enriched, |_, _, _, _, _| {})
    }

    fn pack_with_origins(
        &self,
        reader: &Reader,
        graph: &Graph,
        enriched: &[Vec<Token>],
        observe: impl FnMut(Option<usize>, usize, usize, usize, Vector),
    ) -> (independent::ActiveDVec, Vec<independent::ActiveDVec>) {
        let book_meta = reader.encoder.book.as_deref().map(|b| &b.meta);
        let chunk_meta = reader.encoder.book.as_deref().map(|b| &b.chunks.meta);
        let local_meta = &graph.local_meta;
        let room_info = |id: usize| {
            self.abstract_bank
                .room_meta
                .get(&id)
                .or_else(|| local_meta.get(&id))
                .or_else(|| chunk_meta.and_then(|m| m.get(&id)))
                .or_else(|| book_meta.and_then(|m| m.get(&id)))
        };
        let (q_vec, s_vecs, _) = independent::pack_with_origins(enriched, room_info, observe);
        (q_vec, s_vecs)
    }

    fn reconsider(
        &self,
        main: &MainRead,
        initial: &[bool],
        evidence: &reread::Evidence,
        audit: bool,
    ) -> Result<(Vec<bool>, Vec<bool>)> {
        self.reconsider_with_inference(main, initial, evidence, audit, None)
    }

    fn reconsider_with_inference(
        &self,
        main: &MainRead,
        initial: &[bool],
        evidence: &reread::Evidence,
        audit: bool,
        inferred: Option<(&independent::DualDynamicAttn, &mut inference::Report)>,
    ) -> Result<(Vec<bool>, Vec<bool>)> {
        let unchanged = || (initial.to_vec(), initial.to_vec());
        let Some(model) = self.detail.as_ref().and_then(|d| d.relations.as_ref()) else {
            return Ok(unchanged());
        };
        if evidence.is_empty() && model.mistakes.is_empty() {
            return Ok(unchanged());
        }
        let (base, query, sentences) = main;
        let (mut q, mut ss) = evidence.extend(query, sentences);
        let model = if let Some((joint, report)) = inferred.filter(|(_, r)| r.count() > 0) {
            inference::bind_review(&mut q, &mut ss, report);
            joint
        } else {
            model
        };
        // Only relation operands change. The caller's original base, lexical
        // order and unmodified question-intent gate remain in force.
        let scores = model.forward_passage(base, &q, &ss).3;
        if !scores.iter().all(|s| s.is_finite()) {
            return Ok(unchanged());
        }
        let bits: Vec<_> = scores.iter().map(|&s| s > 0.5).collect();
        if audit && model.predict_passage_folded(base, &q, &ss) != bits {
            return Err("relation feedback folded/dense disagreement".into());
        }
        let accepted = if bits.contains(&true) {
            bits.clone()
        } else {
            initial.to_vec()
        };
        Ok((bits, accepted))
    }

    /// Compatibility wrapper delegating to `answer_resumable` with `DEFAULT_MAX_EXPLORE_ROUNDS`.
    /// When directed exploration pauses at `BudgetReached`, saves the resumable `PausedAnswer`
    /// into `cost.paused` (rather than discarding it) and returns the non-final partial snapshot.
    pub(super) fn answer(
        &self,
        reader: &Reader,
        text: &[String],
        q: &str,
        cost: &mut Cost,
    ) -> Result<String> {
        match self.answer_resumable(reader, text, q, None, cost)? {
            AnswerOutcome::Completed(answer) => Ok(answer),
            AnswerOutcome::Paused {
                partial,
                checkpoint,
            } => {
                cost.paused = Some(checkpoint);
                Ok(partial)
            }
        }
    }

    /// Resume a paused directed-exploration answer directly from its saved `PausedAnswer`
    /// checkpoint for up to `extra_rounds` additional rounds without re-opening or restarting.
    pub(super) fn resume_answer(
        &self,
        reader: &Reader,
        mut checkpoint: PausedAnswer,
        extra_rounds: usize,
        cost: &mut Cost,
    ) -> Result<AnswerOutcome> {
        cost.paused = None;
        cost.draft = None;
        cost.control = None;
        let model = reader
            .inference
            .as_ref()
            .ok_or("need inference model to resume paused answer")?;
        inference::explore::resume_exploration(
            &mut checkpoint.state,
            self,
            reader,
            &checkpoint.text,
            &checkpoint.question,
            &checkpoint.graph,
            checkpoint.opening.as_ref(),
            &checkpoint.base_scores,
            extra_rounds,
            &mut cost.close,
        )?;
        let (accepted_bits, exp_report, v_report) = inference::explore::finalize_exploration(
            &checkpoint.state,
            self,
            reader,
            &checkpoint.text,
            &checkpoint.question,
            &checkpoint.graph,
            &checkpoint.base_scores,
            &checkpoint.q_vec,
            &checkpoint.s_vecs,
            &checkpoint.y2,
            &checkpoint.atoms,
            &checkpoint.disputed,
            model,
            self.before.is_some(),
            &mut cost.close,
        )?;
        let is_paused =
            exp_report.termination == inference::explore::TerminationReason::BudgetReached;
        let mut trace = assembly::resolve_with_inference(
            &checkpoint.graph,
            checkpoint.opening.as_ref(),
            Some(v_report),
        );
        trace.exploration = Some(exp_report);
        let render = |bits: &[bool]| -> String {
            checkpoint
                .text
                .iter()
                .zip(bits)
                .filter_map(|(s, &yes)| yes.then_some(s.as_str()))
                .collect()
        };
        let base_bits: Vec<bool> = checkpoint.base_scores.iter().map(|&v| v > 0.5).collect();
        let first_bits: Vec<bool> = checkpoint.y2.iter().map(|&v| v > 0.5).collect();
        let directed_revised = accepted_bits != first_bits;
        if is_paused {
            // B59: Release an already-closed structural `assembly` answer when directed exploration
            // pauses at `BudgetReached` with zero revision and zero authoritative conflict on the
            // assembled rows (preserving `trace.exploration.termination == BudgetReached` honestly,
            // plus B36 revision precedence and B41/B46 non-closed pause isolation).
            let assembly_clean = trace.accepted()
                && !directed_revised
                && trace
                    .bits(checkpoint.text.len())
                    .is_some_and(|b| !checkpoint.state.has_authoritative_conflict_on_bits(&b));
            if assembly_clean {
                if let Some(answer) = cost.route_answer(
                    trace,
                    &checkpoint.text,
                    &checkpoint.question,
                    reader.verbose,
                    Some((&accepted_bits, &base_bits)),
                )? {
                    return Ok(AnswerOutcome::Completed(answer));
                }
                unreachable!("accepted assembly trace must produce bits");
            }
            let partial = render(&accepted_bits);
            if reader.verbose {
                println!(
                    "关系装配轨迹(暂停) {} {}",
                    checkpoint.question,
                    serde_json::to_string(&trace)?
                );
            }
            cost.route = Some(trace);
            return Ok(AnswerOutcome::Paused {
                partial,
                checkpoint: Box::new(checkpoint),
            });
        }
        cost.close.changed += usize::from(directed_revised);
        if directed_revised {
            cost.route = Some(trace);
        } else if let Some(answer) = cost.route_answer(
            trace,
            &checkpoint.text,
            &checkpoint.question,
            reader.verbose,
            Some((&accepted_bits, &base_bits)),
        )? {
            return Ok(AnswerOutcome::Completed(answer));
        }
        let final_text = render(&accepted_bits);
        if self.before.is_some() {
            cost.control = Some((final_text.clone(), final_text.clone()));
            if reader.cross {
                if let Some(dual) = &self.dual {
                    let dual_folded = dual.predict_passage_folded(
                        &checkpoint.base_scores,
                        &checkpoint.q_vec,
                        &checkpoint.s_vecs,
                    );
                    if dual_folded != first_bits {
                        return Err(format!(
                            "dual folded/dense disagreement on {}",
                            checkpoint.question
                        )
                        .into());
                    }
                }
            }
        }
        if reader.verbose {
            if let Some(trace) = &cost.route {
                println!(
                    "关系装配轨迹 {} {}",
                    checkpoint.question,
                    serde_json::to_string(trace)?
                );
            }
        }
        if cost.capture {
            cost.draft = Some((accepted_bits.clone(), accepted_bits));
        }
        Ok(AnswerOutcome::Completed(final_text))
    }

    pub(super) fn answer_resumable(
        &self,
        reader: &Reader,
        text: &[String],
        q: &str,
        max_rounds: Option<usize>,
        cost: &mut Cost,
    ) -> Result<AnswerOutcome> {
        cost.paused = None;
        cost.draft = None;
        cost.control = None;
        let opening = reader.open(text);
        let mut graph = Graph::with_view(reader, text, q, opening.as_ref())?;
        graph.apply_abstract(&self.abstract_bank, reader.encoder.book.as_deref());
        cost.previous += graph.previous;
        cost.role_bridges += graph.role_bridges;
        cost.intersection.add(graph.intersection);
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
            cost.recall_asked += r.recall_asked;
            cost.recall_eligible += r.recall_eligible;
            cost.recall_predicted += r.recall_predicted;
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
        if reader.assemble && reader.inference.is_none() {
            let trace = assembly::resolve(&graph, opening.as_ref());
            if let Some(answer) = cost.route_answer(trace, text, q, reader.verbose, None)? {
                return Ok(AnswerOutcome::Completed(answer));
            }
        }
        let demands = graph.compile(&self.upper);
        let (mut chosen, bottom) =
            sparse_read(reader, &graph, self.middle.as_ref(), &demands, cost);
        let base_chosen = chosen.clone();
        let mut inferred = None;
        let mut explored = None;
        let mut first_bits = None;
        let mut dual_eval_cache: Option<MainRead> = None;
        let mut paused_directed: Option<(
            Vec<f64>,
            independent::ActiveDVec,
            Vec<independent::ActiveDVec>,
            Vec<f64>,
            Vec<inference::Atom>,
            Vec<bool>,
            Box<inference::explore::ExplorationState>,
        )> = None;
        if let Some(dual) = &self.dual {
            let raw = graph.lower(&reader.switch);
            cost.dual_rows[0] += raw.len();
            if self.middle.is_some() {
                cost.dual_rows[1] += raw.len() * raw.len().saturating_sub(1);
            }
            cost.dual_rows[2] += raw.len();
            let enriched: Vec<Vec<Token>> = (0..raw.len())
                .map(|i| graph.enrich(&graph.incoming(&raw, self.middle.as_ref(), i), i))
                .collect();
            let base_scores: Vec<_> = enriched.iter().map(|row| score(&self.upper, row)).collect();
            if reader.directed_reread && reader.inference.is_some() {
                let (q_vec, s_vecs, atoms) = self.pack_atoms(reader, &graph, &enriched);
                let (_, _, _, y2) = dual.forward_passage(&base_scores, &q_vec, &s_vecs);
                let initial_bits: Vec<bool> = y2.iter().map(|&v| v > 0.5).collect();
                let disputed = disputed_rows(reader, &graph, &initial_bits, &demands, &bottom, cost);
                first_bits = Some(initial_bits);
                let model = reader.inference.as_ref().unwrap();
                let budget = max_rounds.unwrap_or(inference::explore::DEFAULT_MAX_EXPLORE_ROUNDS);
                let outcome = inference::explore::run_exploration_outcome_with_policy(
                    self,
                    reader,
                    text,
                    q,
                    &graph,
                    opening.as_ref(),
                    &base_scores,
                    &q_vec,
                    &s_vecs,
                    &y2,
                    &atoms,
                    &disputed,
                    model,
                    &model.consolidated,
                    budget,
                    inference::explore::ExplorationPolicy::answer(),
                    self.before.is_some(),
                    &mut cost.close,
                )?;
                match outcome {
                    inference::explore::ExplorationOutcome::Completed {
                        accepted_bits,
                        report: exp_report,
                        verified_report: v_report,
                    } => {
                        cost.close.changed +=
                            usize::from(accepted_bits != *first_bits.as_ref().unwrap());
                        inferred = Some(v_report);
                        explored = Some(exp_report);
                        chosen = accepted_bits;
                        dual_eval_cache = Some((base_scores, q_vec, s_vecs));
                    }
                    inference::explore::ExplorationOutcome::Paused {
                        partial_bits,
                        report: exp_report,
                        verified_report: v_report,
                        state,
                    } => {
                        inferred = Some(v_report);
                        explored = Some(exp_report);
                        chosen = partial_bits;
                        paused_directed = Some((
                            base_scores,
                            q_vec,
                            s_vecs,
                            y2,
                            atoms,
                            disputed,
                            state,
                        ));
                    }
                }
            } else {
                let (q_vec, s_vecs) = if reader.inference.is_some() {
                    let (query, rows, report) = self.pack_inference(reader, &graph, &enriched);
                    inferred = Some(report);
                    (query, rows)
                } else {
                    self.pack(reader, &graph, &enriched)
                };
                let (_, _, _, y2) = dual.forward_passage(&base_scores, &q_vec, &s_vecs);
                chosen = y2.iter().map(|&v| v > 0.5).collect();
                if let (Some(model), Some(report)) = (&reader.inference, &mut inferred) {
                    first_bits = Some(chosen);
                    chosen = model.consume(
                        &base_scores,
                        &q_vec,
                        &s_vecs,
                        &y2,
                        report,
                        self.before.is_some(),
                    )?;
                }
                dual_eval_cache = Some((base_scores, q_vec, s_vecs));
            }
        }
        if reader.inference.is_some() {
            let mut trace = assembly::resolve_with_inference(&graph, opening.as_ref(), inferred);
            trace.exploration = explored;
            let directed_revised = reader.directed_reread
                && first_bits.as_ref().is_some_and(|fb| *fb != chosen);
            if let Some((base_scores, q_vec, s_vecs, y2, atoms, disputed, state)) = paused_directed
            {
                // B59: Release a cleanly closed `assembly` answer when directed exploration pauses
                // without revision or authoritative conflict on `assembly`'s rows (keeps `BudgetReached`
                // on `cost.route.exploration` for honest reporting and preserves B36/B41/B46).
                let assembly_clean = trace.accepted()
                    && !directed_revised
                    && trace
                        .bits(text.len())
                        .is_some_and(|b| !state.has_authoritative_conflict_on_bits(&b));
                if assembly_clean {
                    drop(demands);
                    if let Some(answer) = cost.route_answer(
                        trace,
                        text,
                        q,
                        reader.verbose,
                        Some((&chosen, &base_chosen)),
                    )? {
                        return Ok(AnswerOutcome::Completed(answer));
                    }
                    unreachable!("accepted assembly trace must produce bits");
                }
                if reader.verbose {
                    println!("关系装配轨迹(暂停) {q} {}", serde_json::to_string(&trace)?);
                }
                cost.route = Some(trace);
                drop(demands);
                let partial = text
                    .iter()
                    .zip(&chosen)
                    .filter_map(|(s, &yes)| yes.then_some(s.as_str()))
                    .collect();
                return Ok(AnswerOutcome::Paused {
                    partial,
                    checkpoint: Box::new(PausedAnswer {
                        text: text.to_vec(),
                        question: q.to_owned(),
                        opening,
                        graph,
                        base_scores,
                        q_vec,
                        s_vecs,
                        y2,
                        atoms,
                        disputed,
                        state,
                    }),
                });
            }
            if directed_revised {
                cost.route = Some(trace);
            } else if let Some(answer) = cost.route_answer(
                trace,
                text,
                q,
                reader.verbose,
                Some((&chosen, &base_chosen)),
            )? {
                return Ok(AnswerOutcome::Completed(answer));
            }
        }
        let mut final_bits = chosen.clone();
        let mut candidate = chosen.clone();
        if reader.reread && !reader.directed_reread {
            if let (Some(_), Some(main)) = (&self.detail, &dual_eval_cache) {
                let disputed = disputed_rows(reader, &graph, &chosen, &demands, &bottom, cost);
                if disputed.iter().any(|&b| b) {
                    let audit = self.before.is_some();
                    let evidence = reread::Detail::discover(
                        reader,
                        text,
                        q,
                        &graph,
                        &self.abstract_bank,
                        &disputed,
                        &mut cost.close,
                        None,
                    )?;
                    let joint = reader.inference.as_ref().and_then(|m| m.joint.as_ref())
                        .zip(cost.route.as_mut().and_then(|t| t.inference.as_mut()));
                    (candidate, final_bits) = self.reconsider_with_inference(
                        main, &chosen, &evidence, audit, joint,
                    )?;
                    cost.close.changed += usize::from(final_bits != chosen);
                    if reader.verbose && !evidence.is_empty() {
                        println!(
                            "反哺复算 {q} 初读 {chosen:?} 复算 {candidate:?} 提交 {final_bits:?}"
                        );
                    }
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
            cost.control = Some((render(&chosen), render(&candidate)));
            // Separate diagnostics only. Neither reference can change the
            // answer, its search budget, or the teacher's training batch.
            let dense = graph.dense(&reader.switch, self.middle.as_ref(), &self.upper);
            if dense != base_chosen {
                return Err(format!("sparse/dense disagreement on {q}").into());
            }
            if reader.cross {
                let raw = graph.lower(&reader.switch);
                for (i, &want) in base_chosen.iter().enumerate() {
                    let row = graph.enrich(&graph.incoming(&raw, self.middle.as_ref(), i), i);
                    let folded = independent::predict_folded(&self.upper, &row, None, &mut cost.fold)
                        .ok_or_else(|| format!("folded evaluation failed on {q}"))?;
                    if folded != want {
                        return Err(format!("folded/dense disagreement on {q} row {i}").into());
                    }
                    if let Some(no_cross) = independent::score_without_cross(&self.upper, &row) {
                        if (no_cross > 0.5) != want {
                            cost.cross_changed += 1;
                        }
                    }
                }
                if let (Some(dual), Some((base_scores, q_vec, s_vecs))) =
                    (&self.dual, &dual_eval_cache)
                {
                    let dual_folded = dual.predict_passage_folded(base_scores, q_vec, s_vecs);
                    if &dual_folded != first_bits.as_ref().unwrap_or(&chosen) {
                        return Err(format!("dual folded/dense disagreement on {q}").into());
                    }
                }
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
        if reader.verbose && reader.inference.is_some() {
            if let Some(trace) = &cost.route {
                println!("关系装配轨迹 {q} {}", serde_json::to_string(trace)?);
            }
        }
        if cost.capture {
            cost.draft = Some((final_bits.clone(), chosen));
        }
        Ok(AnswerOutcome::Completed(
            text.iter()
                .zip(final_bits)
                .filter_map(|(s, yes)| yes.then_some(s.as_str()))
                .collect(),
        ))
    }

    pub(super) fn trace_question(
        &self,
        reader: &Reader,
        split_name: &str,
        title: &str,
        text: &[String],
        q: &str,
        gold_answer: &str,
        pred_answer: &str,
    ) -> Result<independent::VizQuestion> {
        let opening = reader.open(text);
        let mut graph = Graph::with_view(reader, text, q, opening.as_ref())?;
        graph.apply_abstract(&self.abstract_bank, reader.encoder.book.as_deref());
        let raw = graph.lower(&reader.switch);
        let gold_bits = labels(text, gold_answer)?;
        let book_meta = reader.encoder.book.as_ref().map(|b| &b.meta);
        let open_meta = opening.as_ref().map(|o| &o.meta);
        let room_info = |id: usize| {
            self.abstract_bank
                .room_meta
                .get(&id)
                .or_else(|| open_meta.and_then(|m| m.get(&id)))
                .or_else(|| book_meta.and_then(|m| m.get(&id)))
        };
        let mut q_room_ids = BTreeSet::new();
        let mut s_room_ids = BTreeSet::new();
        let mut rows = Vec::with_capacity(text.len());
        for (i, sentence) in text.iter().enumerate() {
            let enriched = graph.enrich(&graph.incoming(&raw, self.middle.as_ref(), i), i);
            let row = independent::trace_folded(
                &self.upper,
                &enriched,
                i,
                sentence,
                gold_bits[i],
                room_info,
            )
            .ok_or_else(|| format!("trace failed on {q}"))?;
            for tok in &row.tokens {
                for atom in &tok.atoms {
                    if atom.kind == "Ground" {
                        if let Some(rid) = atom.room_id {
                            if tok.side == "Q" {
                                q_room_ids.insert(rid);
                            } else {
                                s_room_ids.insert(rid);
                            }
                        }
                    }
                }
            }
            rows.push(row);
        }
        if let Some(dual) = &self.dual {
            let enriched: Vec<Vec<Token>> = (0..raw.len())
                .map(|i| graph.enrich(&graph.incoming(&raw, self.middle.as_ref(), i), i))
                .collect();
            let base_scores: Vec<f64> = rows.iter().map(|r| r.final_score).collect();
            let (q_vec, s_vecs, _) = independent::pack_active_passage(&enriched, room_info);
            let (y1, _, z2, y2) = dual.forward_passage(&base_scores, &q_vec, &s_vecs);
            for (i, row) in rows.iter_mut().enumerate() {
                let m1_delta = y1[i] - base_scores[i];
                let m2_delta = z2[i];
                let ord = row.steps.len();
                row.steps.push(independent::VizStep {
                    order: ord,
                    kind: "dual_m1",
                    q_group: format!("D×D·M1({}维)", dual.active_dim()),
                    s_group: "前沿全维".into(),
                    q_tokens: vec![],
                    s_tokens: vec![],
                    pairs: dual.m1.len(),
                    lo: m1_delta,
                    hi: m1_delta,
                    status: "unfolded",
                    exact_delta: Some(m1_delta),
                    value_after: y1[i],
                    interval_lo: y1[i],
                    interval_hi: y1[i],
                });
                row.steps.push(independent::VizStep {
                    order: ord + 1,
                    kind: "dual_m2",
                    q_group: format!("D×D·M2({}维)", dual.active_dim()),
                    s_group: "无残差接力".into(),
                    q_tokens: vec![],
                    s_tokens: vec![],
                    pairs: dual.m2.len(),
                    lo: m2_delta,
                    hi: m2_delta,
                    status: "unfolded",
                    exact_delta: Some(m2_delta),
                    value_after: y2[i],
                    interval_lo: y2[i],
                    interval_hi: y2[i],
                });
                row.final_score = y2[i];
                row.predicted = y2[i] > 0.5;
            }
        }
        let all_ids: BTreeSet<_> = q_room_ids.union(&s_room_ids).copied().collect();
        let rooms = all_ids
            .into_iter()
            .filter_map(|id| {
                room_info(id).map(|info| independent::VizRoomSummary {
                    slot: info.slot,
                    label: info.label.clone(),
                    dim: info.dim.clone(),
                    members: info.members.clone(),
                    in_question: q_room_ids.contains(&id),
                    in_passage: s_room_ids.contains(&id),
                })
            })
            .collect();
        Ok(independent::VizQuestion {
            split_name: split_name.to_owned(),
            title: title.to_owned(),
            question: q.to_owned(),
            gold_answer: gold_answer.to_owned(),
            pred_answer: pred_answer.to_owned(),
            exact_match: pred_answer == gold_answer,
            rooms,
            rows,
        })
    }

    pub(super) fn explain_paths(
        &self,
        reader: &Reader,
        title: &str,
        text: &[String],
        q: &str,
        gold_answer: &str,
        pred_answer: &str,
    ) -> Result<Vec<String>> {
        let viz = self.trace_question(reader, "解释", title, text, q, gold_answer, pred_answer)?;
        let mut lines = Vec::new();
        let pv_rooms: Vec<String> = viz
            .rooms
            .iter()
            .filter(|r| {
                r.label.starts_with("A#")
                    || r.label.starts_with("P#")
                    || r.label.starts_with("PQ#")
                    || r.label.starts_with("PV#")
                    || r.label.starts_with("PS#")
                    || r.label.starts_with("K#")
            })
            .map(|r| format!("{}({})", r.label, r.dim))
            .collect();
        if !pv_rooms.is_empty() {
            lines.push(format!("  [关系房] {}", pv_rooms.join(", ")));
        }
        for row in &viz.rows {
            let mut paths = Vec::new();
            for st in &row.steps {
                if let Some(d) = st.exact_delta {
                    if st.status == "unfolded" || d.abs() >= 0.005 {
                        let tag = match st.kind {
                            "dual_m1" => format!("M1·D×D({:+.3})", d),
                            "dual_m2" => format!("M2·接力({:+.3})", d),
                            "same_room" if st.status == "unfolded" => {
                                format!("同房:{}({:+.3})", st.q_group, d)
                            }
                            "same_room" => format!("同房O(1):{}({:+.3})", st.q_group, d),
                            "abstract_old" => {
                                format!("高阶:{}×{}({:+.3})", st.q_group, st.s_group, d)
                            }
                            _ => format!("跨房:{}×{}({:+.3})", st.q_group, st.s_group, d),
                        };
                        paths.push(tag);
                    }
                }
            }
            if paths.is_empty() {
                paths.push("纯81×81多行直接早停".into());
            }
            let mark = if row.predicted { "选" } else { "弃" };
            let gold_mark = if row.gold { "标" } else { "非" };
            lines.push(format!(
                "  S{}[{mark}/{gold_mark}] 81×81={:+.3} -> 初读分={:+.3} | 路径: {} | {}",
                row.sentence_idx,
                row.row0_score,
                row.final_score,
                paths.into_iter().take(8).collect::<Vec<_>>().join(" -> "),
                row.sentence
            ));
        }
        Ok(lines)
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
            assert!(cost.paused.is_none(), "unexpected paused exploration on {q}");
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
