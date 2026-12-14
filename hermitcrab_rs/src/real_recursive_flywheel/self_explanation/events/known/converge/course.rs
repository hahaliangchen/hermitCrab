//! Shared curriculum. The adapter supplies only observed inputs and continuations.
//! Pending detectors are retained for practice, never admitted to the frozen graph.
pub(in super::super::super) use super::agenda::Classroom;
use super::*;

pub(super) fn study<'a>(
    memory: &SlimHippocampus,
    brain: &Brain,
    seed: u64,
    raw: &[Story<'a>],
    index: Option<Arc<LocalIndex>>,
) -> Result<(Student, Vec<Example<'a>>, Lexicon), Box<dyn Error>> {
    let families = super::super::super::discover(raw);
    let mut student = Student::from_examples(memory, brain, seed, true, raw, families, index)?;
    let epochs = (9600 / raw.len().max(1)).max(3);
    for _ in 0..3 {
        student.advance_on(raw, 0..epochs, epochs);
    }
    let lower = Lower::frozen(&student);
    let rows = observe(&lower, raw);
    let lex = Lexicon::fit(&lower, &rows, seed);
    Ok((student, rows, lex))
}

pub(crate) struct Course {
    student: Student,
    lex: Lexicon,
    probes: agenda::Probes,
    tutor: agenda::Tutor,
    audit: bool,
    shortcuts: Arc<Shortcuts>,
}

#[derive(Default)]
pub(crate) struct Reading {
    pub(crate) branch_proposed: bool,
    pub(crate) branch_changed: bool,
    pub(crate) tags: Vec<(String, usize, Vector)>,
    pub(crate) visited: usize,
    pub(crate) dense: usize,
    pub(crate) alternatives: usize,
    pub(crate) confirmed: usize,
    pub(crate) reused: usize,
    pub(crate) reopened: usize,
    pub(crate) recall_asked: usize,
    pub(crate) recall_eligible: usize,
    pub(crate) recall_predicted: usize,
    pub(crate) positions: BTreeMap<usize, usize>,
    pub(crate) settled: BTreeSet<usize>,
    pub(crate) question: Option<String>,
}

impl Course {
    /// Replay the exact training prompts on the frozen lower level. Readout
    /// names are annotations only. Grouping sees indices and occurrences.
    #[cfg(test)]
    pub(crate) fn audit_convergence(&self, prompts: &[&str]) -> serde_json::Value {
        use serde_json::json;
        let lower = Lower::frozen(&self.student);
        let stories: Vec<_> = prompts.iter().map(|&event| Story { event, rest: vec![] }).collect();
        let rows = observe(&lower, &stories);
        let cut = rows.len() * 3 / 4;
        let n = lower.fields.len();
        let candidates = discover(&rows[..cut], n);
        let observed: Vec<_> = rows.iter().map(|r| json!([r.raw,r.anon,r.truth])).collect();
        let words = &self.lex.words;
        let external: Vec<Vec<_>> = words.iter().map(|w| {
            (0..n).filter(|d| !words.iter().any(|z| z.members.contains(d)))
                .filter(|&d| w.members.iter().all(|&b| guaranteed(&rows[..cut], b, d)))
                .collect()
        }).collect();
        json!({
            "names":(0..n).map(|d|lower.name(d)).collect::<Vec<_>>(),
            "cut":cut,"rows":observed,"candidates":candidates,
            "H":words.iter().map(|w| &w.members).collect::<Vec<_>>(),
            "outgoing":external,"G":self.lex.higher.verified()
        })
    }

    #[cfg(test)]
    pub(crate) fn inspect(&self) -> &Encoder {
        let lower = Lower::frozen(&self.student);
        self.tutor.inspect_conflicts(&lower);
        for (i, h) in self.lex.words.iter().enumerate() {
            println!(
                "H{i} {:?} 新增3D {}",
                h.members.iter().map(|&d| lower.name(d)).collect::<Vec<_>>(),
                h.atoms.extra.len()
            );
        }
        &self.student.encoder
    }

    pub(crate) fn fit(
        memory: &SlimHippocampus,
        raw: &[Story],
        seed: u64,
    ) -> Result<Self, Box<dyn Error>> {
        let mut seen = BTreeSet::new();
        if raw.is_empty()
            || raw
                .iter()
                .any(|s| s.event.is_empty() || !seen.insert(s.event))
        {
            return Err("expected distinct, nonempty training prompts".into());
        }
        let brain = build(memory, seed, false)?;
        println!(
            "seed {seed} 句房 {} 关系房 {} 跨房路径 {} 变化块 {}",
            memory.rooms.len(),
            brain.rooms.len(),
            brain.paths.len(),
            brain.changes.len()
        );
        for room in &brain.rooms {
            println!("  关系房 {} {}", room.name, room.members.join(" / "));
        }
        let index = Arc::new(LocalIndex::build(memory));
        let (student, rows, mut lex) = study(memory, &brain, seed, raw, Some(index))?;
        let lower = Lower::frozen(&student);
        let probes = agenda::develop(&lower, &mut lex, &rows, seed);
        for (i, h) in lex.words.iter().enumerate() {
            println!(
                "  关系词 H{i} {:?}",
                h.members.iter().map(|&d| lower.name(d)).collect::<Vec<_>>()
            );
        }
        let tutor = agenda::Tutor::fit(&lower, &lex, &probes, &rows, raw, seed);
        println!(
            "seed {seed} 冻结 {} 待学 {} 指针 {} H {} G {} H新增3D {}",
            lower.fields.len(),
            student.pending.len(),
            lower
                .fields
                .iter()
                .filter(|f| matches!(f.kind, Continuation::Span(..)))
                .count(),
            lex.words.len(),
            lex.higher.stats().0,
            lex.words.iter().map(|w| w.atoms.extra.len()).sum::<usize>()
        );
        Ok(Self {
            student,
            lex,
            probes,
            tutor,
            audit: false,
            shortcuts: Default::default(),
        })
    }

    pub(crate) fn audited(mut self, audit: bool) -> Self {
        self.audit = audit;
        self
    }
    pub(crate) fn index(&self) -> Option<Arc<LocalIndex>> {
        self.student.encoder.memory.clone()
    }
    pub(crate) fn frame_count(&self) -> usize {
        self.lex.decoder.axes.len() * 2
    }
    pub(crate) fn consolidate(
        &mut self,
        memory: &mut SlimHippocampus,
        credits: Option<&BTreeMap<(String, usize), String>>,
    ) {
        let lower = Lower::frozen(&self.student);
        // Routes are scoped to the frozen decoder. Replaying a lesson with
        // the same decoder may add witnesses or veto a route, never erase it.
        let routes = Arc::make_mut(&mut self.shortcuts);
        self.tutor.descend(&lower, &self.lex, credits, routes);
        if self.audit {
            routes.audit(|d| lower.name(d));
        }
        memory.shortcuts = self.shortcuts.clone();
    }
    pub(in super::super::super) fn book(&self) -> Option<Arc<blocks::Book>> {
        self.student.encoder.book.clone()
    }

    pub(crate) fn read(&self, prompt: &str) -> Result<Reading, Box<dyn Error>> {
        self.read_in(prompt, None)
    }
    pub(crate) fn classroom(&self) -> Classroom {
        self.tutor.classroom(self.shortcuts.clone())
    }
    pub(crate) fn relay(
        &self,
        state: &mut Classroom,
        story: &Story,
        claims: Vec<(usize, usize, String)>,
        check: bool,
    ) {
        let lower = Lower::frozen(&self.student);
        self.tutor
            .relay(&lower, &self.lex, state, story, claims, check);
    }
    pub(crate) fn finish_class(&self, state: &mut Classroom) {
        self.tutor
            .finish_class(&Lower::frozen(&self.student), &self.lex, state);
    }

    pub(in super::super::super) fn read_in(
        &self,
        prompt: &str,
        input: Option<(&[String], Option<&blocks::Opening>)>,
    ) -> Result<Reading, Box<dyn Error>> {
        self.read_class(prompt, input, None)
    }
    pub(in super::super::super) fn read_class(
        &self,
        prompt: &str,
        input: Option<(&[String], Option<&blocks::Opening>)>,
        state: Option<&Classroom>,
    ) -> Result<Reading, Box<dyn Error>> {
        let mut lower = Lower::frozen(&self.student);
        lower.input = input;
        let len = input.map_or_else(
            || lower.encoder.surface(prompt, false).len(),
            |(words, _)| words.len(),
        );
        if len == 0 || len > MAX_SLOTS {
            return Err(format!("invalid prompt width {len}").into());
        }
        let answer = self.tutor.read(
            &lower,
            &self.lex,
            &self.probes,
            prompt,
            self.audit,
            Some(state.map_or(&self.shortcuts, |c| &c.shortcuts)),
            state,
        );
        if self.audit && answer.reused > 0 {
            let full = self
                .tutor
                .read(&lower, &self.lex, &self.probes, prompt, false, None, state);
            if full.tags != answer.tags || full.question != answer.question {
                return Err(format!("shortcut changed the result for {prompt}").into());
            }
        }
        Ok(answer)
    }
}
