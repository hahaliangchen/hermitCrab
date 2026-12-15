//! A local second reading. Only the teacher's original sentence selections
//! supervise the two workbenches. Neither the cuts nor the inference gate
//! receive a lesson id, a key, a semantic class or a preferred answer count.
use super::*;
use crate::domain_mining::lexicon::SelfMinedLexicon;
#[cfg(test)]
mod trace;

#[derive(Default)]
pub(super) struct Stats {
    requested: usize,
    opened: usize,
    passes: usize,
    splits: usize,
    pub(super) changed: usize,
    full: usize,
    atoms: usize,
    pub(super) directed_requested: usize,
    pub(super) directed_visits: usize,
    pub(super) directed_splits: usize,
    pub(super) directed_atoms: usize,
}
impl Stats {
    #[cfg(test)]
    pub(super) fn audit_counts(&self) -> [usize; 5] {
        [self.opened, self.passes, self.splits, self.atoms, self.full]
    }

    pub(super) fn report(&self) {
        if self.requested > 0 {
            println!(
                "局部重读(旧拆词对照) 请求 {} 展开题 {} 层次 {} 拆块 {} 改答 {} 超窗回退 {}",
                self.requested, self.opened, self.passes, self.splits, self.changed, self.full
            );
            println!("反哺新增关系原子 {}", self.atoms);
        }
        if self.directed_requested > 0 {
            println!(
                "定向重读(矩阵驱动) 请求 {} 实访 {} 拆块 {} 新增原子 {}",
                self.directed_requested,
                self.directed_visits,
                self.directed_splits,
                self.directed_atoms
            );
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

    // Matrix-directed sub-word contrast: inspect ONLY the specific focus
    // words and nominated rows before falling back to broader comparisons.
    fn differences_targeted(
        &self,
        lex: &SelfMinedLexicon,
        rows: &[usize],
        focus_words: &[&str],
    ) -> Cuts {
        let mut cuts = Cuts::new();
        let mut row_words = BTreeSet::new();
        for &r in rows {
            if let Some(s) = self.sentences.get(r) {
                for w in s {
                    row_words.insert(w.as_str());
                }
            }
        }
        let mut try_split = |parent: &str, other: &str| {
            if parent == other || parent.chars().count() < 2 || cuts.contains_key(parent) {
                return;
            }
            let pieces = lex.children(parent);
            if pieces.len() > 1
                && pieces.concat() == parent
                && pieces
                    .iter()
                    .any(|p| *p == other || (p.chars().count() > 1 && other.contains(*p)))
            {
                cuts.insert(
                    parent.to_owned(),
                    pieces.into_iter().map(str::to_owned).collect(),
                );
            }
        };
        // 1. Direct contrasts among the matrix-nominated focus words themselves.
        for &a in focus_words {
            for &b in focus_words {
                try_split(a, b);
            }
        }
        // 2. Contrasts between focus words and words in the nominated via/target rows.
        for &f in focus_words {
            for &s in &row_words {
                try_split(f, s);
                try_split(s, f);
            }
        }
        // 3. Contrasts between question words and words in the nominated rows.
        for q in &self.question {
            for &s in &row_words {
                try_split(q, s);
                try_split(s, q);
            }
        }
        cuts
    }

    fn expand(&self, cuts: &Cuts) -> Option<Self> {
        let all: Vec<usize> = (0..self.sentences.len()).collect();
        self.expand_rows(cuts, &all, true)
    }

    /// Sentence-local expansion for matrix-driven directed reread:
    /// expands ONLY the nominated `allowed_rows` (and optionally the question),
    /// leaving every non-nominated sentence bit-for-bit untouched.
    fn expand_rows(
        &self,
        cuts: &Cuts,
        allowed_rows: &[usize],
        expand_question: bool,
    ) -> Option<Self> {
        let split = |words: &[String]| {
            words
                .iter()
                .flat_map(|w| cuts.get(w).map_or(std::slice::from_ref(w), Vec::as_slice))
                .cloned()
                .collect::<Vec<_>>()
        };
        let question = if expand_question {
            split(&self.question)
        } else {
            self.question.clone()
        };
        let sentences: Vec<_> = self
            .sentences
            .iter()
            .enumerate()
            .map(|(i, s)| {
                if allowed_rows.contains(&i) {
                    split(s)
                } else {
                    s.clone()
                }
            })
            .collect();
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
    pub(super) relations: Option<independent::DualDynamicAttn>,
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
            relations: None,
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

    #[cfg(test)]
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
}
mod relations;
pub(super) use relations::{
    verify_bound_edge_no_split, ConflictScope, DirectedCandidate, Evidence, EvidenceSource,
    SplitCache, Verdict, VerifiedSignature, VisitRecord,
};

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

    #[test]
    fn expand_rows_only_splits_nominated_sentences_leaving_others_intact() {
        let mut lex = SelfMinedLexicon::default();
        for word in ["白纸", "盒子", "白纸盒子"] {
            lex.confirm_block(word);
        }
        let text = ["白纸盒子。".to_string(), "白纸盒子。".to_string()];
        let layout = Layout::new(&lex, &text, "白纸？");
        let cuts = layout.differences_targeted(&lex, &[0], &["白纸", "白纸盒子"]);
        let next = layout.expand_rows(&cuts, &[0], false).unwrap();
        // `blocks::words` strips terminal periods, keeping words and question marks.
        assert_eq!(next.sentences[0], ["白纸", "盒子"]);
        // Sentence 1 was NOT nominated and must remain completely untouched.
        assert_eq!(next.sentences[1], ["白纸盒子"]);
    }
}
