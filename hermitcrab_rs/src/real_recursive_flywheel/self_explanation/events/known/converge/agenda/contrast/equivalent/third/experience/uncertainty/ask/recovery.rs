//! Diagnostic only. Reuse the existing 3D decoder and its loss, with a
//! fresh local workbench per case. No answer key crosses into propose().
use super::*;

use super::conflict::{infeasibility_margin, pattern, Local, Pattern};

// Re-run the earlier two questions. Do not select failures by target
// accuracy: only the teacher's two bits on a different event may trigger.
fn rejected(
    lower: &Lower,
    all: &Corpus,
    visible: &Corpus,
    word: &str,
    words: &[String],
) -> Option<(Question, [(Probe, bool); 2], usize)> {
    let mut q = visible
        .gaps(words)
        .iter()
        .filter(|g| words[g.slot] == word)
        .filter_map(|g| from_gap(visible, lower, g))
        .max_by_key(Question::separation)?;
    broaden(&mut q, visible, words);
    let read = visible.events.iter().map(|o| o.line).collect();
    let (line, bit) = answer(&q, words, &read, all)?;
    let left: Vec<_> = q
        .profiles
        .keys()
        .filter(|p| holds(p, q.probe) == bit)
        .collect();
    let mut next = q.clone();
    next.probe = q.follow_up(lower, &left)?;
    let (other, second) = answer(&next, words, &read, all)?;
    assert_eq!(other, line);
    if second {
        return None;
    }
    let replies = [(q.probe, bit), (next.probe, second)];
    assert!(q
        .profiles
        .keys()
        .all(|p| replies.iter().any(|&(k, y)| holds(p, k) != y)));
    Some((q, replies, line))
}

#[derive(Default)]
struct Proposals {
    seen: BTreeSet<Pattern>,
    before: BTreeSet<Pattern>,
    after: BTreeSet<Pattern>,
    scan: BTreeSet<Pattern>,
    normals: BTreeMap<Probe, [f64; 3]>,
    bad_fit: usize,
    expressible: Pattern,
    surviving_seen: usize,
}

fn propose(
    lower: &Lower,
    visible: &Corpus,
    q: &Question,
    feedback: &[(Probe, bool)],
    seed: u64,
) -> Proposals {
    let mut rng = FastRng::new(seed);
    let mut model = Local::fit(lower, visible, q, &mut rng);
    let mut result = Proposals::default();
    result.seen = visible
        .events
        .iter()
        .map(|o| pattern(&o.bindings))
        .collect();
    result.expressible = model.keys.iter().copied().collect();
    let allowed = |p: &Pattern| feedback.iter().all(|(k, y)| p.contains(k) == *y);
    result.surviving_seen = model.examples.iter().filter(|p| allowed(p)).count();
    let mut starts = model.codes.clone();
    for (i, &v) in starts.iter().enumerate() {
        result.bad_fit += usize::from(model.decode(v) != model.examples[i]);
    }
    // Same starting points in both arms. All guesses are ephemeral.
    const RANDOM_STARTS: usize = 27;
    starts.extend((0..RANDOM_STARTS).map(|_| rand_unit3(&mut rng)));
    let frozen: Vec<_> = (0..model.keys.len())
        .map(|i| model.decoder.block(i))
        .collect();
    for v in starts {
        let x = model.decode(v);
        if !x.is_empty() && allowed(&x) {
            result.before.insert(x);
        }
        let w = model.revise(v, feedback);
        let y = model.decode(w);
        if !y.is_empty() && allowed(&y) {
            result.after.insert(y);
        }
    }
    for (i, m) in frozen.iter().enumerate() {
        assert_eq!(*m, model.decoder.block(i));
    }
    result.normals = model.normals();
    // A separate, target-independent coverage check, not a prediction.
    for v in Local::directions() {
        let p = model.decode(v);
        if !p.is_empty() && allowed(&p) {
            result.scan.insert(p);
        }
    }
    result
}

#[test]
fn conflict_growth_requires_rejection_and_preserves_the_old_readout() {
    let seed = 31;
    let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
    let brain = build(&memory, seed, false).unwrap();
    let mut student = Student::new(&memory, &brain, seed, true).unwrap();
    let epochs = 9600 / stories(STORIES).len();
    for _ in 0..3 {
        student.advance(0..epochs, epochs);
    }
    let lower = Lower::new(&student).unwrap();
    let rows = observations(&lower);
    let all = Corpus::read(&lower, &rows, rows.len() * 3 / 4);
    // Select a regression fixture by line only here in the test.
    let target = all.events.iter().find(|o| o.line == 36).unwrap();
    let mut found = false;
    for word in &target.words {
        let visible = Corpus::index(
            all.events
                .iter()
                .filter(|o| !o.words.contains(word))
                .cloned()
                .collect(),
        );
        let Some((q, bits, line)) = rejected(&lower, &all, &visible, word, &target.words) else {
            continue;
        };
        let teacher = all.events.iter().find(|o| o.line == line).unwrap();
        let sub = |feedback: &[(Probe, bool)], accept: bool| {
            conflict::reopen(
                &lower,
                &visible,
                &target.words,
                &q,
                feedback,
                seed,
                |check| holds(&teacher.bindings, check.probe),
                |out| accept && mark(&lower, &teacher.words, out, &teacher.consequences).whole,
            )
        };
        let incomplete = sub(&bits[..1], true);
        let denied = sub(&bits, false);
        let run = sub(&bits, true);
        conflict::check_trial(incomplete, denied, run, &target.bindings);
        assert!(visible
            .events
            .iter()
            .all(|o| o.line != target.line && o.line != line));
        found = true;
    }
    assert!(found);
}

#[test]
#[ignore = "five-seed diagnostic; run explicitly with --ignored --nocapture"]
fn recovery_after_rejection() {
    for seed in [31, 57, 101, 2048, 20261213] {
        let memory = SlimHippocampus::from_corpus(LESSONS.lines(), seed);
        let brain = build(&memory, seed, false).unwrap();
        let mut student = Student::new(&memory, &brain, seed, true).unwrap();
        let epochs = 9600 / stories(STORIES).len();
        for _ in 0..3 {
            student.advance(0..epochs, epochs);
        }
        let lower = Lower::new(&student).unwrap();
        let rows = observations(&lower);
        let all = Corpus::read(&lower, &rows, rows.len() * 3 / 4);
        let mut tally = [0usize; 12];
        for (word, ids) in &all.postings {
            if all.copied_vocab.contains(word) {
                continue;
            }
            let visible = Corpus::index(
                all.events
                    .iter()
                    .filter(|o| !o.words.contains(word))
                    .cloned()
                    .collect(),
            );
            for &id in ids {
                let target = &all.events[id];
                let Some((q, feedback, line)) =
                    rejected(&lower, &all, &visible, word, &target.words)
                else {
                    continue;
                };
                assert_ne!(line, target.line);
                let r = propose(&lower, &visible, &q, &feedback, seed);
                // Read the target continuation only in this scoring block.
                let gold = pattern(&target.bindings);
                assert!(!q.profiles.contains_key(&target.bindings));
                let old = r.seen.contains(&gold);
                let possible = gold.is_subset(&r.expressible);
                let before = r.before.contains(&gold);
                let after = r.after.contains(&gold);
                if possible {
                    let bound = infeasibility_margin(&r.normals, &gold);
                    let found = r.scan.contains(&gold);
                    assert!(!(found || before || after) || bound < 1e-5);
                    println!("geometry seed={seed} line={} scan={found} patterns={} obstruction={bound:.7}",target.line,r.scan.len());
                }
                let novel = r
                    .after
                    .iter()
                    .filter(|p| !r.seen.contains(*p) && !r.before.contains(*p))
                    .count();
                let no_field = gold
                    .iter()
                    .any(|(d, _)| visible.events.iter().all(|o| !o.bindings.contains_key(d)));
                let row = [
                    1,
                    usize::from(old),
                    usize::from(no_field),
                    usize::from(possible),
                    usize::from(before),
                    usize::from(after),
                    usize::from(after && !before && !old),
                    usize::from(r.bad_fit != 0),
                    usize::from(novel > 0),
                    r.before.len(),
                    r.after.len(),
                    novel,
                ];
                for (sum, v) in tally.iter_mut().zip(row) {
                    *sum += v;
                }
                println!("recovery seed={seed} line={} teacher={line} mask={word} seen={old} absent={no_field} possible={possible} fit_errors={} survivors={} pool={}/{} novel={} hit={before}/{after}",target.line,r.bad_fit,r.surviving_seen,r.before.len(),r.after.len(),novel);
            }
        }
        println!("recovery seed={seed} total={tally:?}");
        assert!(tally[0] > 0);
    }
}
