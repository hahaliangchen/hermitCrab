//! A local second reading. Only the teacher's original sentence selections
//! supervise the two workbenches. Neither the cuts nor the inference gate
//! receive a lesson id, a key, a semantic class or a preferred answer count.
use super::*;
use crate::domain_mining::lexicon::SelfMinedLexicon;

#[derive(Default)]
pub(super) struct Stats {
    requested: usize,
    opened: usize,
    passes: usize,
    splits: usize,
    changed: usize,
    full: usize,
    probes: usize,
    flips: usize,
}
impl Stats {
    pub(super) fn report(&self) {
        if self.requested > 0 {
            println!(
                "局部重读 请求 {} 展开题 {} 层次 {} 拆块 {} 改答 {} 超窗回退 {}",
                self.requested, self.opened, self.passes, self.splits, self.changed, self.full
            );
            if self.probes > 0 {
                println!("子词遮盖 {} 次 影响选句 {} 次", self.probes, self.flips);
            }
        }
    }
}

struct Layout {
    question: Vec<String>,
    sentences: Vec<Vec<String>>,
}
type Cuts = BTreeMap<String, Vec<String>>;
impl Layout {
    fn new(lex: &SelfMinedLexicon, text: &[String], q: &str) -> Self {
        Self {
            question: blocks::words(lex, q),
            sentences: text.iter().map(|s| blocks::words(lex, s)).collect(),
        }
    }

    // Compare unequal whole forms anchored to the same question. A nested
    // word may be visible on the other side or inside another block. At the
    // character level require an actual standalone occurrence on that side.
    fn differences(&self, lex: &SelfMinedLexicon, active: &[bool]) -> Cuts {
        let mut cuts = Cuts::new();
        let candidates = self
            .sentences
            .iter()
            .zip(active)
            .filter(|(_, yes)| **yes)
            .flat_map(|(s, _)| s)
            .collect::<BTreeSet<_>>();
        for q in &self.question {
            for s in &candidates {
                if q == *s {
                    continue;
                }
                for (parent, other) in [(q, *s), (*s, q)] {
                    if parent.chars().count() < 2 || cuts.contains_key(parent) {
                        continue;
                    }
                    let pieces = lex.children(parent);
                    if pieces.len() > 1
                        && pieces.concat() == *parent
                        && pieces
                            .iter()
                            .any(|p| *p == other || (p.chars().count() > 1 && other.contains(*p)))
                    {
                        cuts.insert(
                            parent.clone(),
                            pieces.into_iter().map(str::to_owned).collect(),
                        );
                    }
                }
            }
        }
        cuts
    }

    fn expand(&self, cuts: &Cuts) -> Option<Self> {
        let split = |words: &[String]| {
            words
                .iter()
                .flat_map(|w| cuts.get(w).map_or(std::slice::from_ref(w), Vec::as_slice))
                .cloned()
                .collect::<Vec<_>>()
        };
        let question = split(&self.question);
        let sentences: Vec<_> = self.sentences.iter().map(|s| split(s)).collect();
        if sentences
            .iter()
            .any(|s| s.len() + question.len() > MAX_SLOTS)
        {
            return None;
        }
        Some(Self {
            question,
            sentences,
        })
    }

    fn graph(
        &self,
        r: &Reader,
        text: &[String],
        q: &str,
        view: Option<&blocks::Opening>,
        class: Option<&known::Classroom>,
    ) -> Result<Graph> {
        let rows = self
            .sentences
            .iter()
            .map(|s| {
                let mut words = self.question.clone();
                words.extend_from_slice(s);
                encode_row(&r.encoder, &words, view)
            })
            .collect();
        Graph::assemble(r, text, q, view, &self.question, rows, class)
    }
}

pub(super) struct Detail {
    lower: Field,
    upper: Field,
    // Strongest incorrect agreement on teaching rows, by direction.
    veto: [f64; 2],
    // Training-verified split cuts ("这个词该这样分") for reverse feedback to Hippocampus.
    pub(super) verified_splits: Cuts,
}
impl Detail {
    pub(super) fn fit(
        reader: &Reader,
        read: &Lessons,
        train: &[[String; 3]],
        lessons: &[Lesson],
        rounds: usize,
    ) -> Result<Option<Self>> {
        let mut views = Vec::new();
        for ([title, q, _], lesson) in train.iter().zip(lessons) {
            let text = &read[title];
            let opening = reader.open(text);
            let view = opening.as_ref();
            let lex = view.map_or(&reader.memory.lexicon, |v| {
                v.lexicon(&reader.memory.lexicon)
            });
            let mut layout = Layout::new(lex, text, q);
            let all = vec![true; text.len()];
            loop {
                let cuts = layout.differences(lex, &all);
                if cuts.is_empty() {
                    break;
                }
                let Some(next) = layout.expand(&cuts) else {
                    break;
                };
                layout = next;
                views.push((layout.graph(reader, text, q, view, None)?, lesson, cuts));
            }
        }
        if views.is_empty() {
            return Ok(None);
        }
        let stub = Story {
            event: "",
            rest: vec![],
        };
        let practice = |lower: Option<&Field>| {
            let mut examples = Vec::new();
            let mut targets = Vec::new();
            for (g, l, _) in &views {
                let raw = lower.map(|f| g.lower(f));
                for &i in &l.order {
                    let t = match &raw {
                        Some(raw) => g.enrich(raw, i),
                        None => g.rows[i].clone(),
                    };
                    examples.push((t.clone(), t, &stub));
                    targets.push(l.truth[i]);
                }
            }
            independent::switch_for_epochs_layered(
                &examples,
                &reader.encoder,
                &targets,
                reader.encoder.seed,
                rounds,
                reader.cross,
                lower.is_some(),
            )
        };
        let lower = practice(None);
        let upper = practice(Some(&lower));
        let mut detail = Self {
            lower,
            upper,
            veto: [0.; 2],
            verified_splits: Cuts::new(),
        };
        // Replaying one source at many resolutions may veto a readout,
        // but never increases its support.
        let mut errored_cuts = BTreeSet::new();
        for (g, l, cuts) in &views {
            let raw = g.lower(&detail.lower);
            for (i, &label) in l.truth.iter().enumerate() {
                if let Some((b, gap)) = detail.agreement(g, &raw, i, None) {
                    if b != label {
                        detail.veto[b as usize] = detail.veto[b as usize].max(gap);
                        for k in cuts.keys() {
                            errored_cuts.insert(k.clone());
                        }
                    }
                }
            }
        }
        for (g, l, cuts) in &views {
            let base_raw = l.graph.lower(&reader.switch);
            let raw = g.lower(&detail.lower);
            let mut fixed_error = false;
            for (i, &label) in l.truth.iter().enumerate() {
                let base_pred = base_raw[i] > 0.5;
                if base_pred != label {
                    if let Some((b, gap)) = detail.agreement(g, &raw, i, None) {
                        if b == label && gap > detail.veto[b as usize] {
                            fixed_error = true;
                            break;
                        }
                    }
                }
            }
            if fixed_error {
                for (parent, parts) in cuts {
                    if !errored_cuts.contains(parent) {
                        detail
                            .verified_splits
                            .entry(parent.clone())
                            .or_insert_with(|| parts.clone());
                    }
                }
            }
        }
        println!(
            "局部重读 训练视图 {} 错误边界 {:?} 验证拆块反哺 {}",
            views.len(),
            detail.veto,
            detail.verified_splits.len()
        );
        Ok(Some(detail))
    }

    fn agreement(
        &self,
        g: &Graph,
        raw: &[f64],
        i: usize,
        hidden: Option<&BTreeSet<String>>,
    ) -> Option<(bool, f64)> {
        let low = raw[i] - 0.5;
        let high = self.upper.terms(&g.enrich(raw, i), hidden)?[0].0 - 0.5;
        if !low.is_finite() || !high.is_finite() || (low > 0.) != (high > 0.) {
            return None;
        }
        Some((low > 0., low.abs().min(high.abs())))
    }

    fn propose(
        &self,
        g: &Graph,
        pending: &[bool],
        hidden: Option<&BTreeSet<String>>,
    ) -> Vec<Option<bool>> {
        let raw: Vec<_> = g
            .rows
            .iter()
            .map(|row| self.lower.terms(row, hidden).expect("validated width")[0].0)
            .collect();
        pending
            .iter()
            .enumerate()
            .map(|(i, &ask)| {
                if !ask {
                    return None;
                }
                let (b, gap) = self.agreement(g, &raw, i, hidden)?;
                (gap > self.veto[b as usize]).then_some(b)
            })
            .collect()
    }

    pub(super) fn resolve(
        &self,
        r: &Reader,
        text: &[String],
        q: &str,
        disputed: &[bool],
        bits: &mut [bool],
        stats: &mut Stats,
        control: Option<&Graph>,
        class: Option<&known::Classroom>,
    ) -> Result<Vec<bool>> {
        stats.requested += 1;
        let opening = r.open(text);
        let view = opening.as_ref();
        let lex = view.map_or(&r.memory.lexicon, |v| v.lexicon(&r.memory.lexicon));
        let mut layout = Layout::new(lex, text, q);
        let initial = bits.to_vec();
        let mut intact = initial.clone();
        let mut pending = disputed.to_vec();
        let mut depth = 0;
        while pending.contains(&true) {
            let cuts = layout.differences(lex, &pending);
            if cuts.is_empty() {
                break;
            }
            let Some(next) = layout.expand(&cuts) else {
                stats.full += 1;
                break;
            };
            depth += 1;
            stats.opened += usize::from(depth == 1);
            stats.passes += 1;
            stats.splits += cuts.len();
            layout = next;
            let graph = layout.graph(r, text, q, view, class)?;
            let proposed = self.propose(&graph, &pending, None);
            if let Some(original) = control {
                // Matched negative control: same second workbenches, same
                // disputed rows, no change of word boundaries. Read only.
                if depth == 1 {
                    for (b, v) in intact
                        .iter_mut()
                        .zip(self.propose(original, disputed, None))
                    {
                        if let Some(value) = v {
                            *b = value;
                        }
                    }
                }
                // Hold addresses, raw 3D and graph links fixed. Only withhold
                // the learned lexeme weight, in both workbenches.
                for child in cuts.values().flatten().collect::<BTreeSet<_>>() {
                    let missing =
                        self.propose(&graph, &pending, Some(&BTreeSet::from([child.clone()])));
                    stats.probes += 1;
                    let changed: Vec<_> = proposed
                        .iter()
                        .zip(missing)
                        .enumerate()
                        .filter_map(|(i, (a, b))| {
                            (a.unwrap_or(bits[i]) != b.unwrap_or(bits[i])).then_some(i + 1)
                        })
                        .collect();
                    if !changed.is_empty() {
                        stats.flips += 1;
                        if r.verbose {
                            println!("遮盖轨迹 {q} 层 {depth} 词形 {child} 影响句 {changed:?}");
                        }
                    }
                }
            }
            for (i, p) in proposed.into_iter().enumerate() {
                if let Some(value) = p {
                    bits[i] = value;
                    pending[i] = false;
                }
            }
            if r.verbose {
                println!("重读轨迹 {q} 层 {depth} 拆分 {cuts:?} 原选 {initial:?} 待查 {disputed:?} 现选 {bits:?}");
            }
        }
        stats.changed += usize::from(initial != bits);
        Ok(intact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_of_an_intact_word_does_not_require_opening_it() {
        let mut lex = SelfMinedLexicon::default();
        for word in ["白纸", "盒子", "白纸盒子"] {
            lex.confirm_block(word);
        }
        let layout = Layout::new(&lex, &["白纸盒子。".to_string()], "白纸盒子？");
        assert!(layout.differences(&lex, &[true]).is_empty());
    }

    #[test]
    fn nested_contrast_preserves_every_occurrence_and_stops() {
        let mut lex = SelfMinedLexicon::default();
        for word in ["白纸", "盒子", "白纸盒子", "小白纸盒子"] {
            lex.confirm_block(word);
        }
        let text = ["白纸盒子，白纸。".to_string()];
        let layout = Layout::new(&lex, &text, "小白纸盒子小白纸盒子？");
        let cuts = layout.differences(&lex, &[true]);
        let first = layout.expand(&cuts).unwrap();
        assert_eq!(first.question, ["小", "白纸盒子", "小", "白纸盒子", "？"]);
        let second = first.expand(&first.differences(&lex, &[true])).unwrap();
        assert_eq!(
            second.question,
            ["小", "白纸", "盒子", "小", "白纸", "盒子", "？"]
        );
        assert_eq!(second.sentences[0].concat(), layout.sentences[0].concat());
        assert_eq!(second.question.concat(), layout.question.concat());
        assert!(second.differences(&lex, &[true]).is_empty());
    }

    #[test]
    fn overflow_abstains_instead_of_truncating() {
        let mut lex = SelfMinedLexicon::default();
        lex.confirm_block("纸盒");
        let layout = Layout {
            question: vec!["纸盒".into(); MAX_SLOTS - 1],
            sentences: vec![vec!["纸".into()]],
        };
        let cuts = layout.differences(&lex, &[true]);
        assert!(layout.expand(&cuts).is_none());
        assert_eq!(layout.question.len(), MAX_SLOTS - 1);
    }
}
