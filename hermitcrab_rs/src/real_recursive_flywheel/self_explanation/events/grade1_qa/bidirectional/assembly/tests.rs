use super::*;
use serde_json::json;

fn fixture(text: &[&str], q: &str) -> (Graph, blocks::Opening) {
    let memory = SlimHippocampus::from_corpus(["山很高。", "河很长。"], 31);
    let brain = Brain {
        context: crate::real_recursive_flywheel::self_explanation::ContextIndex::from_memory(
            &memory,
        ),
        rooms: vec![],
        links: vec![],
        paths: BTreeMap::new(),
        biases: vec![],
        changes: vec![],
    };
    let book = blocks::Book::new(&memory, &brain, 31);
    let text = text.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let view = book.open(&memory, &text, 31).unwrap();
    let encoder = Encoder {
        book: None,
        memory: None,
        vocab: Default::default(),
        contexts: Default::default(),
        referents: Default::default(),
        singletons: Default::default(),
        prior: Default::default(),
        inferred: Default::default(),
        seed: 31,
        frozen: vec![],
        relay: false,
    };
    let mut graph = Graph::default();
    for s in &text {
        let (row, _) = pair_in_stats(&memory, &encoder, q, s, Some(&view)).unwrap();
        graph.rows.push(row);
    }
    (graph, view)
}

const PAIRS: [&str; 5] = [
    "甲在红台前。",
    "乙在蓝台前。",
    "蓝台上的钟响了。",
    "红台上的灯亮了。",
    "山很高。",
];

#[test]
fn opposite_roots_reverse_visits_and_keep_the_unrelated_positions() {
    for (q, rows) in [("甲如何？", [0, 3]), ("乙如何？", [1, 2])] {
        let (g, v) = fixture(&PAIRS, q);
        let t = resolve(&g, Some(&v));
        assert!(t.accepted(), "{}", serde_json::to_string(&t).unwrap());
        assert_eq!(
            t.visits.iter().map(|x| x.row).collect::<BTreeSet<_>>(),
            BTreeSet::from(rows)
        );
        assert_eq!(
            t.positions.len(),
            g.rows.iter().map(|r| r.len()).sum::<usize>()
                - 5
                - 4 * g.rows[0].iter().position(|t| t.text == "？").unwrap()
        );
        assert!(t
            .positions
            .iter()
            .any(|p| p.row == Some(4) && p.roles.is_empty()));
        assert_eq!(t.positions.iter().filter(|p| p.text == "红").count(), 2);
    }
}

#[test]
fn opposite_queries_and_missing_contrast_do_not_guess() {
    let (g, v) = fixture(&PAIRS, "甲和乙如何？");
    assert_eq!(resolve(&g, Some(&v)).stage, "competing_query");
    let (g, v) = fixture(&PAIRS[..2], "甲如何？");
    assert_eq!(resolve(&g, Some(&v)).stage, "no_relation_bridge");
}

#[test]
fn wrong_top_direction_breaks_root_binding() {
    let (g, v) = fixture(&PAIRS, "甲如何？");
    let mut t = resolve(&g, Some(&v));
    let space = t.space.unwrap();
    t.positions.clear();
    t.visits.clear();
    let input = Input::collect(&g, &v, &mut t).unwrap();
    let mut plan = input.lift(space, &input.links()).unwrap().unwrap();
    plan.direction = scale3(plan.direction, -1.);
    t.stage = input.descend(plan, &v, &mut t);
    assert!(!t.accepted());
    assert!(t.visits.iter().all(|x| x.row == 1));
    assert!(t.bits(PAIRS.len()).is_none());
}

#[test]
#[ignore = "compare both answer paths before loading teacher keys"]
fn frozen_assembly_audit() -> Result<()> {
    let seed: u64 = std::env::var("HC_SEED")
        .unwrap_or_else(|_| "31".into())
        .parse()?;
    let (mut r, read, train, _) = bridge_probe::trained_reader(seed)?;
    let before = HippocampusPrefix::capture(&r.memory);
    let new_read = lessons("new_read")?;
    let life = lessons("life/check_read")?;
    let mut out = vec![];
    for (set, texts, qs) in [
        (
            "train",
            &read,
            train
                .iter()
                .map(|row| [row[0].clone(), row[1].clone()])
                .collect::<Table<2>>(),
        ),
        ("review", &read, load("review")?),
        ("transfer", &new_read, load("transfer")?),
        ("swap", &life, load("life/check")?),
    ] {
        r.assemble = false;
        let baseline = answer_all(&r, texts, &qs)?;
        r.assemble = true;
        let trial = answer_all(&r, texts, &qs)?;
        for (([title, q], old), new) in qs.iter().zip(baseline).zip(trial) {
            let tr = new.route.unwrap();
            if !tr.accepted() {
                assert_eq!(old.answer, new.answer);
                assert_eq!(old.control, new.control);
            }
            out.push(json!({"set":set,"title":title,"q":q,"sentences":texts[title],"old":old.answer,"answer":new.answer,"trace":tr}));
        }
    }
    before.verify(&r.memory)?;
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../outputs/assembly_audit");
    std::fs::create_dir_all(&folder)?;
    std::fs::write(
        folder.join(format!("{seed}.json")),
        serde_json::to_vec(&out)?,
    )?;
    Ok(())
}

#[test]
fn opposite_endpoint_is_checked_not_just_the_fit_anchor() {
    let (mut g, v) = fixture(&PAIRS, "甲如何？");
    let t = resolve(&g, Some(&v));
    let b = &t.bridges[0];
    let p = &t.positions[b.paired[1][1]];
    let row = &mut g.rows[p.row.unwrap()];
    let start = row.iter().position(|t| t.text == "？").unwrap() + 1;
    let (_, vec) = row[start + p.at]
        .grounded
        .iter_mut()
        .find(|(slot, _)| *slot == b.rooms[1])
        .unwrap();
    *vec = scale3(*vec, -1.);
    assert_eq!(resolve(&g, Some(&v)).stage, "anchor_conflict");
}

#[test]
fn repeated_words_after_a_clause_have_their_own_offsets() {
    let (g, v) = fixture(&["红，甲在红台前。", "蓝，乙在蓝台前。"], "甲如何？");
    assert!(v
        .contrasts
        .iter()
        .flat_map(|(_, slots)| slots)
        .any(|s| s.left_span == ["红"] && s.starts == [3, 3]));
    assert_ne!(resolve(&g, Some(&v)).stage, "invalid_positions");
}
