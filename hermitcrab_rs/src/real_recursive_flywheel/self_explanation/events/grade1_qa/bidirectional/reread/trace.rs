//! Replay a disputed set for diagnosis only. The uncut control uses the same
//! Detail weights, original segmentation and no additional A# attachments.
use super::*;
use serde_json::{json, Value};

impl Detail {
    // Frozen reference for the historical M1 ablations only.
    pub(in super::super) fn legacy_resolve(
        &self,
        r: &Reader,
        text: &[String],
        q: &str,
        disputed: &[bool],
        bits: &mut [bool],
    ) -> Result<()> {
        let opening = r.open(text);
        let view = opening.as_ref();
        let lex = view.map_or(&r.memory.lexicon, |v| v.lexicon(&r.memory.lexicon));
        let mut layout = Layout::new(lex, text, q);
        let mut pending = disputed.to_vec();
        while pending.contains(&true) {
            let cuts = layout.differences(lex, &pending);
            if cuts.is_empty() {
                break;
            }
            let Some(next) = layout.expand(&cuts) else {
                break;
            };
            layout = next;
            let graph = layout.graph(r, text, q, view, None)?;
            for (i, p) in self.propose(&graph, &pending, None).into_iter().enumerate() {
                if let Some(value) = p {
                    bits[i] = value;
                    pending[i] = false;
                }
            }
        }
        Ok(())
    }

    pub(in super::super) fn trace_disputes(
        &self,
        reader: &Reader,
        text: &[String],
        q: &str,
        scores: &[f64],
        disputed: &[bool],
        expected: &str,
    ) -> Result<Value> {
        let mut bits: Vec<_> = scores.iter().map(|&s| s > 0.5).collect();
        let mut intact = bits.clone();
        let mut pending = disputed.to_vec();
        let mut history = Vec::new();
        let render = |x: &[bool]| {
            x.iter()
                .zip(text)
                .filter_map(|(b, t)| b.then_some(t.as_str()))
                .collect::<String>()
        };
        if pending.contains(&true) {
            let opening = reader.open(text);
            let view = opening.as_ref();
            let lex = view.map_or(&reader.memory.lexicon, |v| {
                v.lexicon(&reader.memory.lexicon)
            });
            let mut layout = Layout::new(lex, text, q);
            while pending.contains(&true) {
                let cuts = layout.differences(lex, &pending);
                if cuts.is_empty() {
                    break;
                }
                let Some(next) = layout.expand(&cuts) else {
                    break;
                };
                if history.is_empty() {
                    let original = layout.graph(reader, text, q, view, None)?;
                    for (b, p) in intact
                        .iter_mut()
                        .zip(self.propose(&original, disputed, None))
                    {
                        if let Some(v) = p {
                            *b = v;
                        }
                    }
                }
                layout = next;
                let graph = layout.graph(reader, text, q, view, None)?;
                let raw = graph.lower(&self.lower);
                let high: Vec<_> = (0..text.len())
                    .map(|i| score(&self.upper, &graph.enrich(&raw, i)))
                    .collect();
                let proposals = self.propose(&graph, &pending, None);
                history.push(json!({"cuts":cuts,"lower":raw,"upper":high,"proposals":proposals}));
                for (i, p) in proposals.iter().enumerate() {
                    if let Some(v) = p {
                        bits[i] = *v;
                        pending[i] = false;
                    }
                }
            }
        }
        assert_eq!(render(&bits), expected);
        Ok(json!({"history":history,"veto":self.veto,"uncut":render(&intact),"disputed":disputed}))
    }
}
