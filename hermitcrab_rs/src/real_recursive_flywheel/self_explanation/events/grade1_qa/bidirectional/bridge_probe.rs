//! Observe passage-local slots, frozen roles and higher relations separately.
//! No teacher key is read for the held-out questions. No admission or writeback.
use super::*;
use serde_json::{json, Value};

pub(super) fn trained_reader(seed: u64) -> Result<(Reader, Lessons, Table<3>, usize)> {
    let primer = lessons("primer/read")?;
    let mut first = Reader::learn_with_cross(
        &primer,
        &load("primer/train")?,
        seed,
        false,
        None,
        2,
        true,
        true,
        true,
        true,
        None,
    )?;
    let applied = first
        .cycle
        .as_ref()
        .unwrap()
        .apply_lexicon_feedback(&mut first.memory);
    let read = lessons("read")?;
    let train = load::<3>("train")?;
    let r = Reader::learn_with_cross(
        &read,
        &train,
        seed,
        false,
        None,
        2,
        true,
        true,
        true,
        true,
        Some(Box::new(first)),
    )?;
    Ok((r, read, train, applied))
}

fn trace_groups(o: &blocks::Opening, book: &blocks::Book) -> Vec<Value> {
    let lex = o.lexicon(&book.lex);
    let mut transfers = 0;
    let mut out = vec![];
    for (i, group) in o.slot_groups.iter().enumerate() {
        let label = format!("PS#{i}");
        let room = o.meta.values().find(|m| m.label == label);
        let mut eligible = BTreeSet::new();
        let mut parts = vec![];
        for member in &group.members {
            let tokens = blocks::words(lex, member);
            if tokens.len() == 1 {
                eligible.insert(tokens[0].clone());
            }
            parts.push(json!([member, tokens]));
        }
        assert_eq!(eligible.len() >= 2, room.is_some());
        if let Some(m) = room {
            assert_eq!(m.members.iter().cloned().collect::<BTreeSet<_>>(), eligible);
        }
        // Inspect the rejected groups too. A pair based on unsegmented text
        // is only a feasibility check. It does not create a phrase or a bridge.
        let pairs: Vec<_> = book
            .slot_rooms
            .iter()
            .map(|g| {
                let side = blocks::Opening::anchor_evidence(g, group);
                let shared = g.members.intersection(&eligible).count();
                let raw_shared = g.members.intersection(&group.members).count();
                let extra = g.vectors.keys().filter(|k| !eligible.contains(*k)).count();
                if room.is_some() && (shared > 0 || side[2]) && extra > 0 {
                    transfers += 1;
                }
                json!([g.slot, side, shared, raw_shared, extra])
            })
            .collect();
        out.push(
            json!({"key":group.skeleton_key,"frame":group.anchor_frame,"parts":parts,
          "eligible":eligible,"room":room.map(|m| m.slot),"pairs":pairs}),
        );
    }
    assert_eq!(transfers, o.bridges.len());
    out
}

#[test]
fn isolated_role_evidence() {
    use crate::hippocampus::SlotGroup;
    let mut src = blocks::SlotRoomMeta {
        slot: 0,
        label: String::new(),
        skeleton_key: String::new(),
        anchor_frame: (None, Some("甲乙".into())),
        members: BTreeSet::new(),
        vectors: BTreeMap::new(),
    };
    let mut dst = SlotGroup {
        skeleton_key: String::new(),
        members: BTreeSet::new(),
        anchor_frame: (None, Some("甲丙".into())),
    };
    assert_eq!(
        blocks::Opening::anchor_evidence(&src, &dst),
        [true, true, true]
    );
    dst.anchor_frame.1 = Some("丙甲".into());
    assert_eq!(
        blocks::Opening::anchor_evidence(&src, &dst),
        [true, false, false]
    );
    src.anchor_frame.1 = None;
    dst.anchor_frame.1 = None;
    assert_eq!(
        blocks::Opening::anchor_evidence(&src, &dst),
        [true, true, false]
    );
}

#[test]
#[ignore = "trace slots and relation abstractions after the two learning stages"]
fn frozen_bridge_probe() -> Result<()> {
    let seed: u64 = std::env::var("HC_SEED")
        .unwrap_or_else(|_| "31".into())
        .parse()?;
    let (r, read, train, applied) = trained_reader(seed)?;
    let before = HippocampusPrefix::capture(&r.memory);
    let hierarchy = |reader: &Reader, rows: &[[String; 3]]| {
        let prompts = rows.iter().map(|row| row[1].as_str()).collect::<Vec<_>>();
        reader.course.as_ref().unwrap().audit_convergence(&prompts)
    };
    let primer = hierarchy(r.primer.as_deref().unwrap(), &load("primer/train")?);
    let grade = hierarchy(&r, &train);
    let book = r.encoder.book.as_deref().unwrap();
    let bank = &r.cycle.as_ref().unwrap().abstract_bank;
    let global: Vec<_> = book
        .slot_rooms
        .iter()
        .map(|g| {
            json!({"slot":g.slot,
        "label":g.label,"key":g.skeleton_key,"frame":g.anchor_frame,"members":g.members})
        })
        .collect();
    let abstracted: Vec<_> = bank
        .words
        .iter()
        .map(|w| {
            json!({"label":w.label,
        "roles":w.core_roles.iter().map(|r|r.tag()).collect::<Vec<_>>(),
        "support":w.passage_support,"witnesses":w.convergent_witnesses})
        })
        .collect();
    let chunks: Vec<_> = book
        .chunks
        .words
        .iter()
        .map(|w| {
            json!({"label":w.label,
        "inputs":w.constituent_labels,"checked":w.check_verified})
        })
        .collect();
    let mut passages = vec![];
    let mut records = vec![];
    let mut seen = BTreeSet::new();
    let new_read = lessons("new_read")?;
    let life = lessons("life/check_read")?;
    for (set, lessons, qs) in [
        (
            "train",
            &read,
            train
                .iter()
                .map(|[t, q, _]| [t.clone(), q.clone()])
                .collect::<Table<2>>(),
        ),
        ("review", &read, load("review")?),
        ("transfer", &new_read, load("transfer")?),
        ("swap", &life, load("life/check")?),
    ] {
        for [title, q] in qs {
            let text = &lessons[&title];
            let o = r.open(text).unwrap();
            if seen.insert(title.clone()) {
                let lex = o.lexicon(&book.lex);
                let tokens: Vec<_> = text.iter().map(|s| blocks::words(lex, s)).collect();
                let cmp = SlimHippocampus::compare_passage_with_lexicon(lex, text);
                assert_eq!(o.slot_groups.len(), cmp.slot_groups.len());
                let groups = trace_groups(&o, book);
                passages.push(json!({"title":title,"text":text,"tokens":tokens,
                    "groups":groups,"counts":o.bridge_audit(book),"conflicts":cmp.conflicts}));
            }
            let mut graph = Graph::with_view(&r, text, &q, Some(&o))?;
            graph.apply_abstract(bank, Some(book));
            let rows: Vec<_> = graph
                .rows
                .iter()
                .map(|row| {
                    let mut facts = Vec::new();
                    for (j, t) in row.iter().enumerate() {
                        for &(slot, vec) in &t.grounded {
                            if let Some(m) = bank
                                .room_meta
                                .get(&slot)
                                .or_else(|| graph.local_meta.get(&slot))
                                .or_else(|| book.meta.get(&slot))
                            {
                                if bank.room_meta.contains_key(&slot)
                                    || chunks::RoleClass::classify_room(m).is_some()
                                {
                                    facts.push(json!([j, t.text, m.label, vec]));
                                }
                            }
                        }
                    }
                    json!({"split":row.iter().position(|t|t.text=="？").unwrap(),"facts":facts})
                })
                .collect();
            records.push(json!({"set":set,"title":title,"q":q,"rows":rows}));
        }
    }
    before.verify(&r.memory)?;
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../outputs/bridge_probe");
    std::fs::create_dir_all(&folder)?;
    let data = json!({"seed":seed,"splits":applied,"global":global,"abstract":abstracted,
        "chunks":chunks,"passages":passages,"questions":records,"primer":primer,"grade":grade});
    std::fs::write(
        folder.join(format!("{seed}.json")),
        serde_json::to_vec(&data)?,
    )?;
    Ok(())
}
