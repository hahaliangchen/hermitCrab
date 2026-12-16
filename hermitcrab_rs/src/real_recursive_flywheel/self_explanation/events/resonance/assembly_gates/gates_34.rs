//! Ideal-condition feasibility gates (Gates 3 & 4):
//! - Gate 3A: `L4` zero-literal rewrite (`冷↔哆嗦`, `热↔冒汗`, `累↔疲倦`, `饿↔饥饿`), zero synonym table,
//!   including same-room (`skip_true_neg` A/B) and cross-room assembled mapping under secret `SO(3)`.
//! - Gate 3B: `L4` pronoun binding (`他/她/它`), zero gender/animacy table, via learned `Resonance3D`
//!   directed compatibility + relative-position equation `Phi_pron` (including unseen zero-cooccurrence entities).
//! - Gate 3C: `两个水池` (`data/grade1_qa/life/check_read.tsv`) entity-swap 2-hop binding (preserving premise)
//!   + learned relative-distance equation `Phi_close` (testing relative subtraction & common-mode invariance).
//! - Gate 4A: `DynamicResonanceBank` auto-growth with full-interface `B_i` pinning (`pin_interface` A/B).
//! - Gate 4B: Incremental 3-stage open-vocab assembly audit (0-bit forgetting, retention, graph `(V,E,C,beta)`,
//!   polysemy `Point` safety, equivalence-class non-duplication, cross-stage transfer, local revocation).
//!
//! Strictly `#[cfg(test)]`; zero production code changes, zero hardcoded maps, zero averaging, zero Softmax.

use super::*;

fn train_room_opt(
    vocab_len: usize,
    sents: &[Vec<usize>],
    seed: u64,
    epochs: usize,
    skip_true_neg: bool,
    init_anchors: &BTreeMap<usize, (Vector, Vector)>,
    pin_anchors: bool,
) -> DynamicResonanceBank {
    let cfg = ResonanceConfig {
        use_swap_neg: true,
        use_r0_sponge: false,
        skip_true_neg,
        max_rooms: 1,
        settle_epochs: epochs,
        steps_per_sent: 0,
        z_anti: 0.15,
        l1: 0.008,
        ..Default::default()
    };
    let mut bank = DynamicResonanceBank::new(vocab_len, seed, cfg);
    bank.fit_wave1_familiarity(sents);
    bank.rooms.push(ResonanceRoom3D::new(vocab_len));
    for (&w, &(qv, kv)) in init_anchors {
        bank.rooms[0].q[w] = qv;
        bank.rooms[0].k[w] = kv;
    }
    let sent_set: BTreeSet<Vec<usize>> = sents.iter().cloned().collect();
    let sent_sets: Vec<BTreeSet<usize>> = sents.iter().map(|s| s.iter().copied().collect()).collect();
    for (si, ids) in sents.iter().enumerate() {
        bank.admit_room(0, ids);
        bank.rooms[0].sents.push(si);
        bank.rooms[0].content_vocab.extend(ids.iter().copied());
    }
    let mut order: Vec<usize> = (0..sents.len()).collect();
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = (bank.rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        for &si in &order {
            bank.step_room_on_sentence(0, &sents[si], &sent_sets[si], &sent_set, cfg.lr * 0.7);
            if pin_anchors {
                for (&w, &(qv, kv)) in init_anchors {
                    bank.rooms[0].q[w] = qv;
                    bank.rooms[0].k[w] = kv;
                }
            }
        }
        bank.shrink_room(0, cfg.lr * 0.7, cfg.l1);
        if pin_anchors {
            for (&w, &(qv, kv)) in init_anchors {
                bank.rooms[0].q[w] = qv;
                bank.rooms[0].k[w] = kv;
            }
        }
    }
    bank
}

fn prefix_bits(room: &ResonanceRoom3D, v_len: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(v_len * 6);
    for w in 0..v_len {
        let q = room.qv(w);
        let k = room.kv(w, false);
        out.extend([
            q[0].to_bits(), q[1].to_bits(), q[2].to_bits(),
            k[0].to_bits(), k[1].to_bits(), k[2].to_bits(),
        ]);
    }
    out
}

fn suffix_is_exact_zero(room: &ResonanceRoom3D, from: usize, to: usize) -> bool {
    let z = 0.0_f64.to_bits();
    for w in from..to {
        let q = room.qv(w);
        let k = room.kv(w, false);
        if q[0].to_bits() != z || q[1].to_bits() != z || q[2].to_bits() != z
            || k[0].to_bits() != z || k[1].to_bits() != z || k[2].to_bits() != z
        {
            return false;
        }
    }
    true
}

struct GraphAudit {
    v: usize,
    rank3: usize,
    ov_pairs: usize,
    fc: usize,
    ed: usize,
    pt_noncol_drift: usize,
    pt_single: usize,
    components: usize,
    beta: usize,
    rms_edge_max: f64,
    rms_all_max: f64,
    loop_err_max: f64,
    /// Undirected verified (`Edge`/`Face`) edges: `(a, b, r_a_to_b, rms)`.
    edges: Vec<(usize, usize, Mat3, f64)>,
}

fn audit_bank_graph(bank: &DynamicResonanceBank, rms_tol: f64) -> GraphAudit {
    let v = bank.rooms.len();
    let mut rank3 = 0;
    let mut ov_pairs = 0;
    let mut fc = 0;
    let mut ed = 0;
    let mut pt_noncol_drift = 0;
    let mut pt_single = 0;
    let mut rms_edge_max = 0.0_f64;
    let mut rms_all_max = 0.0_f64;
    let mut edges = Vec::new();
    let mut adj: Vec<Vec<(usize, Mat3)>> = vec![Vec::new(); v];
    for i in 0..v {
        if singular_values_3d(&bank.rooms[i].q).0 == 3 {
            rank3 += 1;
        }
        for j in (i + 1)..v {
            let (sh, qi, qj, _, _) = shared_anchor_vecs(&bank.rooms[i], &bank.rooms[j], bank.vocab_len);
            if sh.is_empty() {
                continue;
            }
            ov_pairs += 1;
            let (grade, nc, so3) = classify_join(&qi, &qj, rms_tol);
            if let Some((r_ij, rms)) = so3 {
                rms_all_max = rms_all_max.max(rms);
                match grade {
                    JoinGrade::Face => {
                        fc += 1;
                        rms_edge_max = rms_edge_max.max(rms);
                        edges.push((i, j, r_ij, rms));
                        adj[i].push((j, r_ij));
                        adj[j].push((i, mat3x3_transpose(&r_ij)));
                    }
                    JoinGrade::Edge => {
                        ed += 1;
                        rms_edge_max = rms_edge_max.max(rms);
                        edges.push((i, j, r_ij, rms));
                        adj[i].push((j, r_ij));
                        adj[j].push((i, mat3x3_transpose(&r_ij)));
                    }
                    JoinGrade::Point if nc > 0 => pt_noncol_drift += 1,
                    _ => pt_single += 1,
                }
            } else {
                pt_single += 1;
            }
        }
    }
    // BFS spanning forest for connected components & cycle closure error
    let mut comp_rot: Vec<Option<Mat3>> = vec![None; v];
    let mut components = 0;
    let mut loop_err_max = 0.0_f64;
    for s in 0..v {
        if comp_rot[s].is_some() {
            continue;
        }
        components += 1;
        comp_rot[s] = Some(EYE3);
        let mut stack = vec![s];
        while let Some(u) = stack.pop() {
            let ru = comp_rot[u].unwrap();
            for &(w, r_uw) in &adj[u] {
                let pred = mat3x3_mul_mat3x3(&r_uw, &ru);
                if let Some(rw) = comp_rot[w] {
                    loop_err_max = loop_err_max.max(mat_frob(&mat_sub(&pred, &rw)));
                } else {
                    comp_rot[w] = Some(pred);
                    stack.push(w);
                }
            }
        }
    }
    let e = edges.len();
    let beta = (e + components).saturating_sub(v);
    GraphAudit { v, rank3, ov_pairs, fc, ed, pt_noncol_drift, pt_single, components, beta, rms_edge_max, rms_all_max, loop_err_max, edges }
}

/// Compose relative rotation `src -> dst` across the verified `Edge`/`Face` assembly graph via BFS.
fn path_rot(v: usize, edges: &[(usize, usize, Mat3, f64)], src: usize, dst: usize) -> Option<Mat3> {
    if src == dst {
        return Some(EYE3);
    }
    let mut adj: Vec<Vec<(usize, Mat3)>> = vec![Vec::new(); v];
    for &(a, b, rab, _) in edges {
        adj[a].push((b, rab));
        adj[b].push((a, mat3x3_transpose(&rab)));
    }
    let mut seen: Vec<Option<Mat3>> = vec![None; v];
    seen[src] = Some(EYE3);
    let mut q = std::collections::VecDeque::from([src]);
    while let Some(u) = q.pop_front() {
        let ru = seen[u].unwrap();
        for &(w, ruw) in &adj[u] {
            if seen[w].is_some() {
                continue;
            }
            let rw = mat3x3_mul_mat3x3(&ruw, &ru);
            if w == dst {
                return Some(rw);
            }
            seen[w] = Some(rw);
            q.push_back(w);
        }
    }
    None
}

// ============================================================================
// Gate 3: L4 Zero-Literal Rewrite + Pronoun Binding + `两个水池` Relative Equation
// ============================================================================

#[test]
fn gate3_l4_rewrite_pronoun_and_two_pools_relative_equation() {
    let seeds = [31u64, 57, 101];

    // --- 3A. L4 zero-literal rewrite (NO hardcoded synonym table!) ---
    let pairs = [
        ("冷", "哆嗦", [("穿", "外套"), ("喝", "热水"), ("关", "窗户")]),
        ("热", "冒汗", [("开", "风扇"), ("喝", "冰水"), ("摇", "扇子")]),
        ("累", "疲倦", [("躺", "床上"), ("闭", "眼睛"), ("歇", "一会")]),
        ("饿", "饥饿", [("吃", "米饭"), ("吃", "面条"), ("喝", "热汤")]),
    ];
    let people = ["阿明", "阿红"];
    println!("=== Gate3A-i: L4 zero-literal rewrite (same room, skip_true_neg A/B, 3 seeds) ===");
    for skip_neg in [false, true] {
        let (mut aq_ok, mut ak_ok, mut qa_cos_ok, mut qa_act_ok, mut tot_dir, mut tot_qa) = (0, 0, 0, 0, 0, 0);
        for &seed in &seeds {
            let mut vb = OpenVocab::default();
            let mut lines = Vec::new();
            for p in people {
                for &(sa, sb, acts) in &pairs {
                    for &(v, o) in &acts {
                        lines.push(format!("{p} 觉得 {sa} {v} {o}"));
                        lines.push(format!("{p} 觉得 {sb} {v} {o}"));
                    }
                }
            }
            let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
            let enc = encode_lines(&mut vb, &refs);
            let bank = train_room_opt(vb.len(), &enc, seed, 240, skip_neg, &BTreeMap::new(), false);
            let rm = &bank.rooms[0];
            let all_states: Vec<usize> = pairs
                .iter()
                .flat_map(|&(a, b, _)| [vb.get(a).unwrap(), vb.get(b).unwrap()])
                .collect();
            // 1) Nearest neighbor among the other 7 state tokens (pure cos3, zero lookup table)
            for &(sa, sb, _) in &pairs {
                let (ia, ib) = (vb.get(sa).unwrap(), vb.get(sb).unwrap());
                for (src, tgt) in [(ia, ib), (ib, ia)] {
                    let best_q = all_states.iter().copied().filter(|&x| x != src)
                        .max_by(|&x, &y| cos3(rm.qv(src), rm.qv(x)).total_cmp(&cos3(rm.qv(src), rm.qv(y)))).unwrap();
                    let best_k = all_states.iter().copied().filter(|&x| x != src)
                        .max_by(|&x, &y| cos3(rm.kv(src, false), rm.kv(x, false)).total_cmp(&cos3(rm.kv(src, false), rm.kv(y, false)))).unwrap();
                    if best_q == tgt { aq_ok += 1; }
                    if best_k == tgt { ak_ok += 1; }
                    tot_dir += 1;
                }
            }
            // 2) Zero-literal 4-way QA rewrite: passage has `{哆嗦,冒汗,疲倦,饥饿}`, query asks `{冷/热/累/饿}` + action
            //    (literal overlap between passage state and query state is strictly 0!)
            for (idx, &(sa, _, acts)) in pairs.iter().enumerate() {
                let ia = vb.get(sa).unwrap();
                let (iv, io) = (vb.get(acts[0].0).unwrap(), vb.get(acts[0].1).unwrap());
                let kv_ko = add3(rm.kv(iv, false), rm.kv(io, false));
                let pick_cos = (0..4).max_by(|&x, &y| {
                    let bx = vb.get(pairs[x].1).unwrap();
                    let by = vb.get(pairs[y].1).unwrap();
                    cos3(rm.qv(bx), rm.qv(ia)).total_cmp(&cos3(rm.qv(by), rm.qv(ia)))
                }).unwrap();
                let pick_act = (0..4).max_by(|&x, &y| {
                    let bx = vb.get(pairs[x].1).unwrap();
                    let by = vb.get(pairs[y].1).unwrap();
                    dot3(rm.qv(bx), kv_ko).total_cmp(&dot3(rm.qv(by), kv_ko))
                }).unwrap();
                if pick_cos == idx { qa_cos_ok += 1; }
                if pick_act == idx { qa_act_ok += 1; }
                tot_qa += 1;
            }
        }
        println!(
            "  skip_true_neg={skip_neg:<5} | alias_q={aq_ok}/{tot_dir} alias_k={ak_ok}/{tot_dir} | \
             zero_lit_4way(cos={qa_cos_ok}/{tot_qa}, act_dot={qa_act_ok}/{tot_qa}, literal=0/{tot_qa})"
        );
    }

    // 3A-ii: Cross-room zero-literal rewrite — `冷/热/累/饿` ONLY in Room A (`觉得`),
    //        `哆嗦/冒汗/疲倦/饥饿` ONLY in Room B (`浑身`), secret random `SO(3)` rotation on Room B!
    println!("=== Gate3A-ii: L4 cross-room rewrite (NEVER same room, secret SO(3), 3 seeds) ===");
    for mode in ["unanchored", "pin_all"] {
        let (mut m_so3, mut m_id, mut m_rand, mut qa_so3, mut tot) = (0, 0, 0, 0, 0);
        for &seed in &seeds {
            let mut vb = OpenVocab::default();
            let (mut la, mut lb) = (Vec::new(), Vec::new());
            let mut iface_set = BTreeSet::new();
            for p in people {
                iface_set.insert(p);
                for &(sa, sb, acts) in &pairs {
                    for &(v, o) in &acts {
                        iface_set.insert(v);
                        iface_set.insert(o);
                        la.push(format!("{p} 觉得 {sa} {v} {o}"));
                        lb.push(format!("{p} 浑身 {sb} {v} {o}"));
                    }
                }
            }
            let ra_refs: Vec<&str> = la.iter().map(String::as_str).collect();
            let rb_refs: Vec<&str> = lb.iter().map(String::as_str).collect();
            let ea = encode_lines(&mut vb, &ra_refs);
            let eb = encode_lines(&mut vb, &rb_refs);
            let ba = train_room_opt(vb.len(), &ea, seed, 240, true, &BTreeMap::new(), false);
            let sh_ids: Vec<usize> = iface_set.iter().filter_map(|w| vb.get(w)).collect();
            let mut rng = FastRng::new(seed * 409 + 19);
            let rot_ab = rand_so3(&mut rng);
            let (init_b, pin) = if mode == "pin_all" {
                (rotate_anchors(&ba.rooms[0], &sh_ids, &rot_ab), true)
            } else {
                (BTreeMap::new(), false)
            };
            let bb = train_room_opt(vb.len(), &eb, seed + 500, 240, true, &init_b, pin);
            let (qa_sh, qb_sh) = anchor_vecs_for(&ba.rooms[0], &bb.rooms[0], &sh_ids);
            let (r_ba, _, _) = kabsch(&qb_sh, &qa_sh, true).unwrap();
            if mode == "pin_all" {
                assert!(mat_frob(&mat_sub(&r_ba, &mat3x3_transpose(&rot_ab))) < 1e-10);
            }
            let r_rand = rand_so3(&mut rng);
            for (idx, &(sa, _, acts)) in pairs.iter().enumerate() {
                let ia = vb.get(sa).unwrap();
                let (iv, io) = (vb.get(acts[0].0).unwrap(), vb.get(acts[0].1).unwrap());
                let kv_ko = add3(ba.rooms[0].kv(iv, false), ba.rooms[0].kv(io, false));
                let pick = |rot: &Mat3, use_act: bool| -> usize {
                    (0..4).max_by(|&x, &y| {
                        let qx = mat3x3_mul_vec3(rot, bb.rooms[0].qv(vb.get(pairs[x].1).unwrap()));
                        let qy = mat3x3_mul_vec3(rot, bb.rooms[0].qv(vb.get(pairs[y].1).unwrap()));
                        if use_act {
                            dot3(qx, kv_ko).total_cmp(&dot3(qy, kv_ko))
                        } else {
                            cos3(qx, ba.rooms[0].qv(ia)).total_cmp(&cos3(qy, ba.rooms[0].qv(ia)))
                        }
                    }).unwrap()
                };
                if pick(&r_ba, false) == idx { m_so3 += 1; }
                if pick(&EYE3, false) == idx { m_id += 1; }
                if pick(&r_rand, false) == idx { m_rand += 1; }
                if pick(&r_ba, true) == idx { qa_so3 += 1; }
                tot += 1;
            }
        }
        println!("  {mode:<11} | cross_map_cos(so3={m_so3}, id={m_id}, rand={m_rand})/{tot} | cross_qa_act={qa_so3}/{tot} (literal=0/{tot})");
    }

    // --- 3B. L4 pronoun binding (`他/她/它`, ZERO hardcoded gender/animacy table!) ---
    println!("=== Gate3B: L4 pronoun binding (Phi_pron, 3 seeds) ===");
    let males = ["阿明", "阿强", "阿东"];
    let females = ["阿红", "阿兰", "阿芳"];
    let objs = ["杯子", "碗碟", "花瓶"];
    let prons = ["他", "她", "它"];
    for (tag, skip_neg, use_cos) in [
        ("1room_dot_noskip", false, false),
        ("1room_dot_skip", true, false),
        ("1room_cos_skip", true, true),
    ] {
        let (mut skip_ok, mut skip_tot, mut it_ok, mut it_tot, mut rec_ok, mut rec_tot, mut un_ok, mut un_tot) =
            (0, 0, 0, 0, 0, 0, 0, 0);
        let (mut cls_m, mut cls_f, mut cls_o) = (0, 0, 0);
        let mut s31_diag = String::new();
        for &seed in &seeds {
            let mut vb = OpenVocab::default();
            let mut lines = Vec::new();
            // Shared human actions so `他` vs `她` cannot cheat by second-clause verb alone.
            for f in ["进 教室", "去 操场", "到 书房", "进 花园"] {
                for &m in &males { lines.push(format!("{m} {f} 他 记 住")); }
                for &fe in &females { lines.push(format!("{fe} {f} 她 记 住")); }
            }
            for f in ["放 桌上", "摆 架上", "搁 窗边", "留 柜里"] {
                for &o in &objs { lines.push(format!("{o} {f} 它 记 住")); }
            }
            // Shared class-context cues WITHOUT pronouns so unseen `阿杰/阿梅/茶壶` never co-occur with `他/她/它`!
            for &m in males.iter().chain(&["阿杰"]) {
                lines.push(format!("{m} 进 男队 踢 足球"));
                lines.push(format!("{m} 拿 书包 穿 球衣"));
            }
            for &fe in females.iter().chain(&["阿梅"]) {
                lines.push(format!("{fe} 进 女队 跳 彩带"));
                lines.push(format!("{fe} 戴 发卡 穿 舞裙"));
            }
            for &o in objs.iter().chain(&["茶壶"]) {
                lines.push(format!("{o} 装 清水 映 灯光"));
                lines.push(format!("{o} 落 灰尘 放 桌上"));
            }
            let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
            let enc = encode_lines(&mut vb, &refs);
            let bank = train_room_opt(vb.len(), &enc, seed, 260, skip_neg, &BTreeMap::new(), false);
            let rm = &bank.rooms[0];
            let p_ids: [usize; 3] = [vb.get("他").unwrap(), vb.get("她").unwrap(), vb.get("它").unwrap()];
            if seed == 31 && tag == "1room_cos_skip" {
                let (k0, k1, k2) = (rm.kv(p_ids[0], false), rm.kv(p_ids[1], false), rm.kv(p_ids[2], false));
                s31_diag = format!(
                    " | s31 ||k||=({:.2},{:.2},{:.2}) cos(他,她)={:+.2} cos(他,它)={:+.2}",
                    norm3(k0), norm3(k1), norm3(k2), cos3(k0, k1), cos3(k0, k2)
                );
            }
            let compat = |eid: usize, pi: usize| -> f64 {
                if use_cos { cos3(rm.qv(eid), rm.kv(p_ids[pi], false)) }
                else { dot3(rm.qv(eid), rm.kv(p_ids[pi], false)) }
            };
            // Relative constraint equation `Phi_pron`:
            //   g1: pos(pron) - pos(e) - 1 >= 0 (must precede pronoun)
            //   g2: learned exclusivity `compat(e, pron) > max_{p' != pron} compat(e, p')`
            //   tie-break among survivors: minimal positive relative distance `pos(pron) - pos(e)`.
            let resolve = |cands: &[(usize, &'static str)], pron_pos: usize, pron: &str| -> Option<&'static str> {
                let target_pi = prons.iter().position(|&p| p == pron).unwrap();
                let mut best: Option<(usize, f64, &'static str)> = None;
                for &(epos, ew) in cands {
                    if pron_pos <= epos { continue; } // g1 failed
                    let eid = vb.get(ew).unwrap();
                    let my = compat(eid, target_pi);
                    let rival = (0..3).filter(|&k| k != target_pi).map(|k| compat(eid, k)).fold(f64::NEG_INFINITY, f64::max);
                    if my <= rival { continue; } // g2 (PV# exclusivity) failed
                    let dist = pron_pos - epos;
                    if best.map_or(true, |(bd, _, _)| dist < bd) {
                        best = Some((dist, my - rival, ew));
                    }
                }
                best.map(|(_, _, w)| w)
            };
            // Forward-distractor g1 guard check: entity AFTER pronoun must NEVER win!
            assert_ne!(resolve(&[(0, "阿红"), (5, "阿芳")], 2, "她"), Some("阿芳"));
            assert_eq!(resolve(&[(5, "阿芳")], 2, "她"), None);
            for &m in &males {
                let id = vb.get(m).unwrap();
                if compat(id, 0) > compat(id, 1) && compat(id, 0) > compat(id, 2) { cls_m += 1; }
            }
            for &fe in &females {
                let id = vb.get(fe).unwrap();
                if compat(id, 1) > compat(id, 0) && compat(id, 1) > compat(id, 2) { cls_f += 1; }
            }
            for &o in &objs {
                let id = vb.get(o).unwrap();
                if compat(id, 2) > compat(id, 0) && compat(id, 2) > compat(id, 1) { cls_o += 1; }
            }

            // 1) Known entities, farther entity is correct, closer entity is wrong-class (recency baseline = 0!)
            for (far, near, pron) in [
                ("阿明", "阿红", "他"), ("阿红", "阿明", "她"), ("阿强", "杯子", "他"),
                ("杯子", "阿强", "它"), ("阿兰", "花瓶", "她"), ("花瓶", "阿兰", "它"),
            ] {
                skip_tot += 1;
                if resolve(&[(0, far), (3, near)], 6, pron) == Some(far) { skip_ok += 1; }
            }
            // 2) `它` focused (both orders, vs `他` and `她`)
            for (c0, c1, want) in [
                ("杯子", "阿东", "杯子"), ("阿东", "杯子", "杯子"),
                ("碗碟", "阿芳", "碗碟"), ("阿芳", "碗碟", "碗碟"),
            ] {
                it_tot += 1;
                if resolve(&[(0, c0), (2, c1)], 5, "它") == Some(want) { it_ok += 1; }
            }
            // 3) Same-class recency disambiguation (relative distance `pos(pron) - pos(e)`)
            for (c0, c1, pron) in [("阿明", "阿强", "他"), ("阿红", "阿兰", "她"), ("杯子", "碗碟", "它")] {
                rec_tot += 1;
                if resolve(&[(0, c0), (3, c1)], 6, pron) == Some(c1) { rec_ok += 1; }
            }
            // 4) UNSEEN entities (`阿杰/阿梅/茶壶`, ZERO direct co-occurrence with `他/她/它`!)
            for (far, near, pron) in [
                ("阿杰", "阿梅", "他"), ("阿梅", "阿杰", "她"), ("阿杰", "茶壶", "他"),
                ("茶壶", "阿杰", "它"), ("阿梅", "茶壶", "她"), ("茶壶", "阿梅", "它"),
            ] {
                un_tot += 1;
                if resolve(&[(0, far), (3, near)], 6, pron) == Some(far) { un_ok += 1; }
            }
        }
        println!(
            "  {tag:<17} | cls(m={cls_m}/9,f={cls_f}/9,o={cls_o}/9) \
             known_skip={skip_ok}/{skip_tot} (recency=0/{skip_tot}) \
             it={it_ok}/{it_tot} same_cls={rec_ok}/{rec_tot} | unseen_no_coocc={un_ok}/{un_tot}{s31_diag}"
        );
    }

    // 3B-ii: Assembled 2-room pronoun binding (dedicated agreement room + context room pinned under secret SO(3)):
    //   unseen `阿杰/阿梅/茶壶` live ONLY in Room B and NEVER co-occur with `他/她/它`!
    {
        let (mut cls_m, mut cls_f, mut cls_o, mut skip_ok, mut it_ok, mut rec_ok, mut un_so3, mut un_rand) =
            (0, 0, 0, 0, 0, 0, 0, 0);
        for &seed in &seeds {
            let mut vb = OpenVocab::default();
            let mut la = Vec::new();
            for &m in &males { la.push(format!("{m} 他")); la.push(format!("{m} 说 他")); }
            for &fe in &females { la.push(format!("{fe} 她")); la.push(format!("{fe} 说 她")); }
            for &o in &objs { la.push(format!("{o} 它")); la.push(format!("{o} 放 它")); }
            let mut lb = Vec::new();
            for &m in males.iter().chain(&["阿杰"]) {
                lb.push(format!("{m} 进 男队 踢 足球"));
                lb.push(format!("{m} 拿 书包 穿 球衣"));
            }
            for &fe in females.iter().chain(&["阿梅"]) {
                lb.push(format!("{fe} 进 女队 跳 彩带"));
                lb.push(format!("{fe} 戴 发卡 穿 舞裙"));
            }
            for &o in objs.iter().chain(&["茶壶"]) {
                lb.push(format!("{o} 装 清水 映 灯光"));
                lb.push(format!("{o} 落 灰尘 放 桌上"));
            }
            let ea = encode_lines(&mut vb, &la.iter().map(String::as_str).collect::<Vec<_>>());
            let eb = encode_lines(&mut vb, &lb.iter().map(String::as_str).collect::<Vec<_>>());
            let ba = train_room_opt(vb.len(), &ea, seed, 240, true, &BTreeMap::new(), false);
            let iface: Vec<usize> = males.iter().chain(&females).chain(&objs).map(|w| vb.get(w).unwrap()).collect();
            let mut rng = FastRng::new(seed * 613 + 7);
            let rot_ab = rand_so3(&mut rng);
            let bb = train_room_opt(vb.len(), &eb, seed + 700, 240, true, &rotate_anchors(&ba.rooms[0], &iface, &rot_ab), true);
            let (qa_i, qb_i) = anchor_vecs_for(&ba.rooms[0], &bb.rooms[0], &iface);
            let (r_ba, _, _) = kabsch(&qb_i, &qa_i, true).unwrap();
            assert!(mat_frob(&mat_sub(&r_ba, &mat3x3_transpose(&rot_ab))) < 1e-10);
            let r_rand = rand_so3(&mut rng);
            let rma = &ba.rooms[0];
            let p_ids = [vb.get("他").unwrap(), vb.get("她").unwrap(), vb.get("它").unwrap()];
            let q_in_a = |w: &str, rot: &Mat3| -> Vector {
                let id = vb.get(w).unwrap();
                if norm3(rma.qv(id)) > 1e-3 { rma.qv(id) } else { mat3x3_mul_vec3(rot, bb.rooms[0].qv(id)) }
            };
            let resolve = |cands: &[(usize, &'static str)], pron_pos: usize, pron: &str, rot: &Mat3| -> Option<&'static str> {
                let tpi = prons.iter().position(|&p| p == pron).unwrap();
                let mut best: Option<(usize, &'static str)> = None;
                for &(epos, ew) in cands {
                    if pron_pos <= epos { continue; }
                    let qe = q_in_a(ew, rot);
                    let my = cos3(qe, rma.kv(p_ids[tpi], false));
                    let rival = (0..3).filter(|&k| k != tpi).map(|k| cos3(qe, rma.kv(p_ids[k], false))).fold(f64::NEG_INFINITY, f64::max);
                    if my <= rival { continue; }
                    let d = pron_pos - epos;
                    if best.map_or(true, |(bd, _)| d < bd) { best = Some((d, ew)); }
                }
                best.map(|(_, w)| w)
            };
            for &m in &males {
                let q = q_in_a(m, &r_ba);
                if cos3(q, rma.kv(p_ids[0], false)) > cos3(q, rma.kv(p_ids[1], false)).max(cos3(q, rma.kv(p_ids[2], false))) { cls_m += 1; }
            }
            for &fe in &females {
                let q = q_in_a(fe, &r_ba);
                if cos3(q, rma.kv(p_ids[1], false)) > cos3(q, rma.kv(p_ids[0], false)).max(cos3(q, rma.kv(p_ids[2], false))) { cls_f += 1; }
            }
            for &o in &objs {
                let q = q_in_a(o, &r_ba);
                if cos3(q, rma.kv(p_ids[2], false)) > cos3(q, rma.kv(p_ids[0], false)).max(cos3(q, rma.kv(p_ids[1], false))) { cls_o += 1; }
            }
            for (far, near, pron) in [
                ("阿明", "阿红", "他"), ("阿红", "阿明", "她"), ("阿强", "杯子", "他"),
                ("杯子", "阿强", "它"), ("阿兰", "花瓶", "她"), ("花瓶", "阿兰", "它"),
            ] { if resolve(&[(0, far), (3, near)], 6, pron, &r_ba) == Some(far) { skip_ok += 1; } }
            for (c0, c1, want) in [
                ("杯子", "阿东", "杯子"), ("阿东", "杯子", "杯子"),
                ("碗碟", "阿芳", "碗碟"), ("阿芳", "碗碟", "碗碟"),
            ] { if resolve(&[(0, c0), (2, c1)], 5, "它", &r_ba) == Some(want) { it_ok += 1; } }
            for (c0, c1, pron) in [("阿明", "阿强", "他"), ("阿红", "阿兰", "她"), ("杯子", "碗碟", "它")] {
                if resolve(&[(0, c0), (3, c1)], 6, pron, &r_ba) == Some(c1) { rec_ok += 1; }
            }
            for (far, near, pron) in [
                ("阿杰", "阿梅", "他"), ("阿梅", "阿杰", "她"), ("阿杰", "茶壶", "他"),
                ("茶壶", "阿杰", "它"), ("阿梅", "茶壶", "她"), ("茶壶", "阿梅", "它"),
            ] {
                if resolve(&[(0, far), (3, near)], 6, pron, &r_ba) == Some(far) { un_so3 += 1; }
                if resolve(&[(0, far), (3, near)], 6, pron, &r_rand) == Some(far) { un_rand += 1; }
            }
        }
        println!(
            "  2room_assembled   | cls(m={cls_m}/9,f={cls_f}/9,o={cls_o}/9) \
             known_skip={skip_ok}/18 it={it_ok}/12 same_cls={rec_ok}/9 | unseen_no_coocc(so3={un_so3},rand={un_rand})/18"
        );
    }

    // --- 3C. `两个水池` (exact `life/check_read.tsv` swap + learned relative-distance equation `Phi_close`) ---
    println!("=== Gate3C: `两个水池` swap binding & learned relative-distance equation (3 seeds) ===");
    // 3C-i: 2-hop entity-swap binding keeping premise (B69 `covers_all_roots`), zero hardcoded stopwords
    let mut vbw = OpenVocab::default();
    let bind_corpus = encode_lines(&mut vbw, &[
        "小雀 在 圆池 边", "小燕 在 方池 边", "小燕 在 圆池 边", "小雀 在 方池 边",
        "小鸥 在 长池 边", "小鸽 在 扁池 边", "小鸽 在 长池 边", "小鸥 在 扁池 边",
        "圆池 踏板 降 了", "方池 水面 升 了", "长池 踏板 降 了", "扁池 水面 升 了",
    ]);
    let bb_pool = train_room_opt(vbw.len(), &bind_corpus, 31, 220, true, &BTreeMap::new(), false);
    let bind_two_hop = |passage: &[&str], root: &str| -> BTreeSet<usize> {
        let root_id = vbw.get(root).unwrap();
        let toks: Vec<Vec<usize>> = passage.iter().map(|s| vbw.encode_existing(&s.split_whitespace().collect::<Vec<_>>())).collect();
        let mut out = BTreeSet::new();
        for (si, ids) in toks.iter().enumerate() {
            if !ids.contains(&root_id) { continue; }
            // Premise sentence `si` covers root; find its LOO-decisive non-root tokens
            let (_, delta) = bb_pool.leave_one_out(ids, false, false);
            let imp: Vec<f64> = (0..ids.len()).map(|i| delta[i].iter().sum::<f64>()).collect();
            let mx = imp.iter().copied().fold(0.0_f64, f64::max).max(1e-9);
            // Bridges are LOO-active, corpus-specific non-root tokens (`base_b[w] == 0.0`, i.e., `df <= mean_df`,
            // the parameter-free Wave-1 boundary — excludes ubiquitous `在/边/了` without any stopword list!).
            let bridges: BTreeSet<usize> = ids.iter().enumerate()
                .filter(|&(i, &w)| w != root_id && bb_pool.base_b[w] == 0.0 && imp[i] >= 0.05 * mx)
                .map(|(_, &w)| w)
                .collect();
            // Join the unique effect sentence with maximum bridge overlap (strictly excludes rival branch)
            let mut best_e: Option<(usize, usize)> = None;
            for (ej, eids) in toks.iter().enumerate() {
                if ej == si { continue; }
                let ov = eids.iter().filter(|w| bridges.contains(w)).count();
                if ov > 0 && best_e.map_or(true, |(bov, _)| ov > bov) {
                    best_e = Some((ov, ej));
                }
            }
            if let Some((_, ej)) = best_e {
                out.insert(si);
                out.insert(ej);
            }
        }
        out
    };
    let pool_a = ["小雀 在 圆池 边", "小燕 在 方池 边", "圆池 踏板 降 了", "方池 水面 升 了"];
    let pool_b = ["小燕 在 圆池 边", "小雀 在 方池 边", "圆池 踏板 降 了", "方池 水面 升 了"];
    let pool_u = ["小鸥 在 长池 边", "小鸽 在 扁池 边", "长池 踏板 降 了", "扁池 水面 升 了"];
    let pool_shuf = ["方池 水面 升 了", "小燕 在 方池 边", "圆池 踏板 降 了", "小雀 在 圆池 边"];
    let (mut bind_ok, mut bind_tot) = (0, 0);
    for (p, r, want) in [
        (&pool_a[..], "小雀", [0usize, 2]),
        (&pool_a[..], "小燕", [1, 3]),
        (&pool_b[..], "小雀", [1, 3]),
        (&pool_b[..], "小燕", [0, 2]),
        (&pool_u[..], "小鸥", [0, 2]),
        (&pool_u[..], "小鸽", [1, 3]),
        (&pool_shuf[..], "小雀", [2, 3]),
        (&pool_shuf[..], "小燕", [0, 1]),
    ] {
        bind_tot += 1;
        let got = bind_two_hop(p, r);
        let exp: BTreeSet<usize> = want.into_iter().collect();
        if got == exp { bind_ok += 1; }
    }
    assert_eq!(bind_ok, bind_tot, "two-pools 2-hop swap binding must match all {bind_tot}");

    // 3C-ii: Learned relative-distance equation `Phi_close` (NO hardcoded `降=-1, 升=+1` or subtraction sign!)
    let (mut ho_e_ok, mut ho_e_tot, mut dbl_ok, mut dbl_tot) = (0, 0, 0, 0);
    let (mut q_sub_ok, mut q_eq_ok, mut q_eq_ov, mut q_eq_tot) = (0, 0, 0, 0);
    let (mut e_sub_ok, mut e_eq_ok, mut e_eq_ov, mut e_eq_tot) = (0, 0, 0, 0);
    let mut steady_abs_max = 0.0_f64;
    let (mut q_cm_max, mut e_cm_max) = (0.0_f64, 0.0_f64);
    let (mut q_r_min, mut q_r_max, mut e_r_min, mut e_r_max) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    let mut ho_misses_s31 = Vec::new();
    let mut a_st_list = Vec::new();
    for &seed in &seeds {
        let mut vbp = OpenVocab::default();
        let mut lines = Vec::new();
        for c in ["踏板", "树枝", "石阶"] {
            lines.push(format!("{c} 降 水面 稳 距离 近 碰 水"));
            lines.push(format!("{c} 稳 水面 升 距离 近 碰 水"));
            lines.push(format!("{c} 升 水面 稳 距离 远 离 水"));
            lines.push(format!("{c} 稳 水面 降 距离 远 离 水"));
            lines.push(format!("{c} 降 水面 降 距离 稳 离 水"));
            lines.push(format!("{c} 升 水面 升 距离 稳 离 水"));
        }
        // Admit held-out carrier `木桥` ONLY via shared neutral carrier sentences (never labeled `碰/离`!)
        lines.push("木桥 在 河边 很 结实".to_owned());
        lines.push("踏板 在 河边 很 结实".to_owned());
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let enc = encode_lines(&mut vbp, &refs);
        let bp = train_room_opt(vbp.len(), &enc, seed, 260, true, &BTreeMap::new(), false);
        let rm = &bp.rooms[0];

        // 1) Direct held-out `Resonance3D` energy check on `木桥` (6 regimes) + unseen `降升`/`升降`
        for (mb, mw, dist_w, touch_w, bad_d, bad_t) in [
            ("降", "稳", "近", "碰", "远", "离"),
            ("稳", "升", "近", "碰", "远", "离"),
            ("升", "稳", "远", "离", "近", "碰"),
            ("稳", "降", "远", "离", "近", "碰"),
            ("降", "降", "稳", "离", "近", "碰"),
            ("升", "升", "稳", "离", "近", "碰"),
        ] {
            let eg = bp.energy(&vbp.encode_existing(&["木桥", mb, "水面", mw, "距离", dist_w, touch_w, "水"]), false, false).0;
            let eb = bp.energy(&vbp.encode_existing(&["木桥", mb, "水面", mw, "距离", bad_d, bad_t, "水"]), false, false).0;
            ho_e_tot += 1;
            if eg > eb + 1e-4 { ho_e_ok += 1; } else if seed == 31 { ho_misses_s31.push(format!("{mb}{mw}")); }
        }
        for (mb, mw, want_close) in [("降", "升", true), ("升", "降", false)] {
            let ec = bp.energy(&vbp.encode_existing(&["踏板", mb, "水面", mw, "距离", "近", "碰", "水"]), false, false).0;
            let ef = bp.energy(&vbp.encode_existing(&["踏板", mb, "水面", mw, "距离", "远", "离", "水"]), false, false).0;
            dbl_tot += 1;
            if (want_close && ec > ef + 1e-4) || (!want_close && ef > ec + 1e-4) { dbl_ok += 1; }
        }

        // Helper: fit `y_hat = c_b * xb(mb) + c_w * xw(mw)` on the 6 seen regimes via 2x2 normal eqs,
        // then test `Phi_close` (`g_close = -y_hat - 0.5 >= 0`) across all 8 regimes (incl. unseen `降升`/`升降`).
        let obs = [
            ("降", "稳", -1.0_f64), ("稳", "升", -1.0), ("升", "稳", 1.0),
            ("稳", "降", 1.0), ("降", "降", 0.0), ("升", "升", 0.0),
        ];
        let all8 = [
            ("降", "稳", true), ("稳", "升", true), ("降", "升", true),
            ("升", "稳", false), ("稳", "降", false), ("降", "降", false), ("升", "升", false), ("升", "降", false),
        ];
        let fit_and_eval = |xb_fn: &dyn Fn(&str) -> f64, xw_fn: &dyn Fn(&str) -> f64| -> (bool, f64, f64, usize, usize) {
            let (mut s00, mut s01, mut s11, mut t0, mut t1) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &(mb, mw, y) in &obs {
                let (xb, xw) = (xb_fn(mb), xw_fn(mw));
                s00 += xb * xb; s01 += xb * xw; s11 += xw * xw;
                t0 += xb * y; t1 += xw * y;
            }
            let det = s00 * s11 - s01 * s01;
            if det.abs() < 1e-12 {
                return (false, 0.0, 9.9, 0, 1);
            }
            let cb = (s11 * t0 - s01 * t1) / det;
            let cw = (-s01 * t0 + s00 * t1) / det;
            let f = |mb: &str, mw: &str| cb * xb_fn(mb) + cw * xw_fn(mw);
            let cm = f("降", "降").abs().max(f("升", "升").abs());
            let (mut ok, mut cls_c, mut cls_n) = (0, BTreeSet::new(), BTreeSet::new());
            for &(mb, mw, want) in &all8 {
                let is_c = relu2(-(-f(mb, mw) - 0.5)) == 0.0;
                if is_c == want { ok += 1; }
                let tag = if is_c { 1i8 } else if f(mb, mw) > 0.5 { -1 } else { 0 };
                if want { cls_c.insert(tag); } else { cls_n.insert(tag); }
            }
            (cb * cw < 0.0, cw / cb, cm, ok, cls_c.intersection(&cls_n).count())
        };

        // 2a) Raw Euclidean projection onto `u_axis = unit3(q_升 - q_降)` (assumes `q_稳` sits between `降` and `升`)
        let q_up = rm.qv(vbp.get("升").unwrap());
        let q_dn = rm.qv(vbp.get("降").unwrap());
        let u_axis = unit3(sub3(q_up, q_dn));
        let mid = 0.5 * (dot3(q_up, u_axis) + dot3(q_dn, u_axis));
        let half = (0.5 * (dot3(q_up, u_axis) - dot3(q_dn, u_axis))).max(1e-9);
        let q_coord = |w: &str| (dot3(rm.qv(vbp.get(w).unwrap()), u_axis) - mid) / half;
        let a_st = q_coord("稳");
        steady_abs_max = steady_abs_max.max(a_st.abs());
        a_st_list.push(format!("{a_st:+.2}"));
        let q_rel = |w: &str| q_coord(w) - a_st;
        let (sub_q, rat_q, cm_q, ok_q, ov_q) = fit_and_eval(&q_rel, &q_rel);
        if sub_q { q_sub_ok += 1; }
        q_r_min = q_r_min.min(rat_q); q_r_max = q_r_max.max(rat_q);
        q_cm_max = q_cm_max.max(cm_q);
        q_eq_ok += ok_q; q_eq_ov += ov_q; q_eq_tot += 8;

        // 2b) Functional energy-margin coordinate (measured directly from the room's own 1-slot intervention!)
        let margin = |mb: &str, mw: &str| -> f64 {
            let ef = bp.energy(&vbp.encode_existing(&["踏板", mb, "水面", mw, "距离", "远", "离", "水"]), false, false).0;
            let ec = bp.energy(&vbp.encode_existing(&["踏板", mb, "水面", mw, "距离", "近", "碰", "水"]), false, false).0;
            ef - ec
        };
        let m0 = margin("稳", "稳");
        let eb_fn = |w: &str| margin(w, "稳") - m0;
        let (sub_e, rat_e, cm_e, ok_e, ov_e) = fit_and_eval(&eb_fn, &eb_fn);
        if sub_e { e_sub_ok += 1; }
        e_r_min = e_r_min.min(rat_e); e_r_max = e_r_max.max(rat_e);
        e_cm_max = e_cm_max.max(cm_e);
        e_eq_ok += ok_e; e_eq_ov += ov_e; e_eq_tot += 8;
    }
    println!(
        "  swap_bind={bind_ok}/{bind_tot} | flat_1room: heldout_energy={ho_e_ok}/{ho_e_tot} (s31_miss={ho_misses_s31:?}) \
         unseen_dbl={dbl_ok}/{dbl_tot}"
    );
    println!(
        "  flat_1room Phi_close (q_proj)   : cw/cb=[{q_r_min:+.3},{q_r_max:+.3}] \
         a_steady={a_st_list:?}(|max|={steady_abs_max:.2}) cm_max={q_cm_max:.1e} eq_ok={q_eq_ok}/{q_eq_tot} ov={q_eq_ov}"
    );
    println!(
        "  flat_1room Phi_close (e_margin) : cw/cb=[{e_r_min:+.3},{e_r_max:+.3}] \
         cm_max={e_cm_max:.1e} eq_ok={e_eq_ok}/{e_eq_tot} ov={e_eq_ov}"
    );
    let _ = (q_sub_ok, e_sub_ok);

    // 3C-iii: 2-room relative-frame assembly (Room B = bird/platform frame, Room W = water-surface frame,
    //         sharing ONLY the outcome interface `{距离, 近, 远, 稳态, 碰, 离, 水}` under secret random SO(3)).
    //         NO regression forces `-1`: we directly measure `cos(q_B(升)-q_B(降), R_wb*(q_W(升)-q_W(降)))`!
    {
        let (mut inv_min, mut inv_max, mut sep_min) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
        let (mut ho_ok, mut ho_tot, mut eq_ok, mut eq_tot, mut eq_ov) = (0, 0, 0, 0, 0);
        let mut st_abs_max = 0.0_f64;
        for &seed in &seeds {
            let mut vbr = OpenVocab::default();
            let (mut lb, mut lw) = (Vec::new(), Vec::new());
            for c in ["踏板", "树枝", "石阶"] {
                lb.push(format!("{c} 降 距离 近 碰 水"));
                lb.push(format!("{c} 稳 距离 持平 离 水"));
                lb.push(format!("{c} 升 距离 远 离 水"));
            }
            lb.push("木桥 在 河边 结实".to_owned());
            lb.push("踏板 在 河边 结实".to_owned());
            for w in ["水面", "水位", "液面"] {
                lw.push(format!("{w} 升 距离 近 碰 水"));
                lw.push(format!("{w} 稳 距离 持平 离 水"));
                lw.push(format!("{w} 降 距离 远 离 水"));
            }
            let eb = encode_lines(&mut vbr, &lb.iter().map(String::as_str).collect::<Vec<_>>());
            let ew = encode_lines(&mut vbr, &lw.iter().map(String::as_str).collect::<Vec<_>>());
            let bb = train_room_opt(vbr.len(), &eb, seed, 240, true, &BTreeMap::new(), false);
            let iface: Vec<usize> = ["距离", "近", "远", "持平", "碰", "离", "水"]
                .iter().map(|w| vbr.get(w).unwrap()).collect();
            let mut rng = FastRng::new(seed * 823 + 11);
            let rot_bw = rand_so3(&mut rng);
            let bw = train_room_opt(vbr.len(), &ew, seed + 900, 240, true, &rotate_anchors(&bb.rooms[0], &iface, &rot_bw), true);
            let (qb_i, qw_i) = anchor_vecs_for(&bb.rooms[0], &bw.rooms[0], &iface);
            let (r_wb, _, _) = kabsch(&qw_i, &qb_i, true).unwrap();
            assert!(mat_frob(&mat_sub(&r_wb, &mat3x3_transpose(&rot_bw))) < 1e-10);

            let (id_up, id_st, id_dn) = (vbr.get("升").unwrap(), vbr.get("稳").unwrap(), vbr.get("降").unwrap());
            let db = sub3(bb.rooms[0].qv(id_up), bb.rooms[0].qv(id_dn));
            let dw_in_b = mat3x3_mul_vec3(&r_wb, sub3(bw.rooms[0].qv(id_up), bw.rooms[0].qv(id_dn)));
            sep_min = sep_min.min(norm3(db)).min(norm3(dw_in_b));
            let inv_cos = cos3(db, dw_in_b);
            inv_min = inv_min.min(inv_cos);
            inv_max = inv_max.max(inv_cos);

            // Held-out single-frame energy check on unseen carrier `木桥` (3 regimes)
            for (m, gd, gt, bd, bt) in [
                ("降", "近", "碰", "远", "离"),
                ("稳", "持平", "离", "近", "碰"),
                ("升", "远", "离", "近", "碰"),
            ] {
                let eg = bb.energy(&vbr.encode_existing(&["木桥", m, "距离", gd, gt, "水"]), false, false).0;
                let ebv = bb.energy(&vbr.encode_existing(&["木桥", m, "距离", bd, bt, "水"]), false, false).0;
                ho_tot += 1;
                if eg > ebv + 1e-4 { ho_ok += 1; }
            }
            // Project BOTH frames' motion vectors directly onto Room B's own `u_gap = unit3(db)` (NO fitted `c_b, c_w`!):
            //   `d_gap = s_B(mb) + s_W(mw)` in the shared gap coordinate (`< 0` = closer, `0` = steady, `> 0` = farther).
            let u_gap = unit3(db);
            let half_b = (0.5 * dot3(db, u_gap)).max(1e-9);
            let qb_st = dot3(bb.rooms[0].qv(id_st), u_gap);
            let qw_st = dot3(mat3x3_mul_vec3(&r_wb, bw.rooms[0].qv(id_st)), u_gap);
            let mid_b = 0.5 * (dot3(bb.rooms[0].qv(id_up), u_gap) + dot3(bb.rooms[0].qv(id_dn), u_gap));
            st_abs_max = st_abs_max.max(((qb_st - mid_b) / half_b).abs());
            let sb = |w: usize| (dot3(bb.rooms[0].qv(w), u_gap) - qb_st) / half_b;
            let sw = |w: usize| (dot3(mat3x3_mul_vec3(&r_wb, bw.rooms[0].qv(w)), u_gap) - qw_st) / half_b;
            let mut cls_c = BTreeSet::new();
            let mut cls_n = BTreeSet::new();
            for (mb, mw, want) in [
                (id_dn, id_st, true), (id_st, id_up, true), (id_dn, id_up, true),
                (id_up, id_st, false), (id_st, id_dn, false), (id_dn, id_dn, false), (id_up, id_up, false), (id_up, id_dn, false),
            ] {
                let dg = sb(mb) + sw(mw);
                let is_c = relu2(-(-dg - 0.5)) == 0.0;
                eq_tot += 1;
                if is_c == want { eq_ok += 1; }
                let tag = if is_c { 1i8 } else if dg > 0.5 { -1 } else { 0 };
                if want { cls_c.insert(tag); } else { cls_n.insert(tag); }
            }
            eq_ov += cls_c.intersection(&cls_n).count();
        }
        println!(
            "  2room_rel_frames     : cos(dB, R*dW)=[{inv_min:+.3},{inv_max:+.3}] sep_min={sep_min:.2} \
             |a_steady|_max={st_abs_max:.2} | heldout_wood={ho_ok}/{ho_tot} | Phi_close(0-fit)={eq_ok}/{eq_tot} ov={eq_ov}"
        );
    }
}

// ============================================================================
// Gate 4: Auto-growth `pin_interface` A/B + Incremental 3-Stage Assembly Audit
// ============================================================================

#[test]
fn gate4_auto_pin_interface_and_incremental_3stage_audit() {
    let seeds = [31u64, 57, 101];

    // --- 4A. Auto-growth `pin_interface` A/B on Gate 1A's 18-sentence multi-domain corpus ---
    let multi_lines = [
        "小雀 在 圆池 边", "圆池 踏板 降 了", "小雀 站 圆池 踏板",
        "小燕 在 方池 边", "方池 水面 升 了", "小燕 站 方池 水面",
        "铜钱 放 水盆 沉 了", "铁钉 放 水盆 沉 了", "树叶 放 水盆 浮 了", "泡沫 放 水盆 浮 了",
        "铜钱 放 水桶 沉 了", "树叶 放 水桶 浮 了",
        "小明 推 开关 红灯 亮 了", "小红 拉 开关 蓝灯 亮 了", "小明 关 开关 红灯 灭 了",
        "小明 推 开关 闹钟 响 了", "小红 拉 开关 风扇 转 了", "小明 关 开关 闹钟 停 了",
    ];
    println!("=== Gate4A: Auto-growth `pin_interface` A/B on 18-sent corpus (3 seeds) ===");
    for pin_if in [false, true] {
        let (mut k_sum, mut r3_sum, mut ov_sum, mut fc_sum, mut ed_sum, mut dr_sum, mut alive_sum) = (0, 0, 0, 0, 0, 0, 0);
        let (mut rms_e_mx, mut rms_a_mx) = (0.0_f64, 0.0_f64);
        for &seed in &seeds {
            let mut vb = OpenVocab::default();
            let sm = encode_lines(&mut vb, &multi_lines);
            let cfg = ResonanceConfig {
                use_swap_neg: true,
                pin_interface: pin_if,
                settle_epochs: 180,
                forget_tol: 0.25,
                ..Default::default()
            };
            let mut bank = DynamicResonanceBank::new(vb.len(), seed, cfg);
            bank.train(&sm, None);
            let ga = audit_bank_graph(&bank, 0.35);
            k_sum += ga.v;
            r3_sum += ga.rank3;
            ov_sum += ga.ov_pairs;
            fc_sum += ga.fc;
            ed_sum += ga.ed;
            dr_sum += ga.pt_noncol_drift;
            rms_e_mx = rms_e_mx.max(ga.rms_edge_max);
            rms_a_mx = rms_a_mx.max(ga.rms_all_max);
            alive_sum += sm.iter().filter(|s| bank.energy(s, false, false).0 > 0.0).count();
        }
        println!(
            "  pin_interface={pin_if:<5} | K={k_sum} rank3={r3_sum}/{k_sum} ov={ov_sum} \
             (fc={fc_sum}, ed={ed_sum}, drift_to_pt={dr_sum}) rms_edge_max={rms_e_mx:.4} rms_all_max={rms_a_mx:.4} alive={alive_sum}/54"
        );
    }

    // --- 4B. Incremental 3-stage open-vocab assembly audit (Stage 1 -> Stage 2 -> Stage 3) ---
    println!("=== Gate4B: Incremental 3-stage open-vocab assembly audit (pin_interface A/B, 3 seeds) ===");
    let s1_lines = [
        // Switch-lamp causal rules (3 people x 2 lamps, leaving `小兰/蓝灯` for Stage 2)
        "小明 按下 开关 红灯 亮", "小明 关掉 开关 红灯 灭",
        "小明 按下 开关 绿灯 亮", "小明 关掉 开关 绿灯 灭",
        "小芳 按下 开关 绿灯 亮", "小芳 关掉 开关 绿灯 灭",
        "小芳 按下 开关 黄灯 亮", "小芳 关掉 开关 黄灯 灭",
        // Sink/float physics (leaving `弹珠/木块/水桶` for Stage 2)
        "铜钱 放入 水盆 沉", "铁钉 放入 水盆 沉", "铜钱 放入 水碗 沉",
        "树叶 放入 水盆 浮", "泡沫 放入 水盆 浮", "树叶 放入 水碗 浮",
        // 1-anchor polysemy distractor (`苹果` only shared with Stage 3 tech!)
        "苹果 很 甜 的", "橘子 很 甜 的", "梨子 很 脆 的",
    ];
    let s2_lines = [
        // New entities inheriting Stage 1 predicates (`按下/关掉/开关/亮/灭`, `放入/沉/浮`)
        "小兰 按下 开关 蓝灯 亮", "小兰 关掉 开关 蓝灯 灭",
        "小兰 按下 开关 黄灯 亮", "小兰 关掉 开关 黄灯 灭",
        "弹珠 放入 水桶 沉", "弹珠 放入 水碗 沉",
        "木块 放入 水桶 浮", "木块 放入 水碗 浮",
        // L4 physical states (new topic in Stage 2)
        "阿明 觉得 冷 穿 外套", "阿红 觉得 冷 穿 外套",
        "阿明 觉得 热 开 风扇", "阿红 觉得 热 开 风扇",
    ];
    let s3_lines = [
        // Stage 3: `苹果` tech (Point-only overlap with Stage 1 fruit!) + `两个水池` + L4 rewrite
        "苹果 手机 贵 了", "华为 手机 贵 了", "小米 电脑 贵 了",
        "小雀 在 圆池 边", "圆池 踏板 降 了", "小燕 在 方池 边", "方池 水面 升 了",
        "阿明 浑身 哆嗦 穿 外套", "阿红 浑身 哆嗦 穿 外套",
        "阿明 浑身 冒汗 开 风扇", "阿红 浑身 冒汗 开 风扇",
    ];
    for pin_if in [false, true] {
        let (mut v_tot, mut r3_tot, mut e_tot, mut c_tot, mut fc_tot, mut ed_tot, mut dr_tot, mut pts_tot, mut beta_tot) = (0, 0, 0, 0, 0, 0, 0, 0, 0);
        let (mut ret1_before, mut ret1_all, mut ret_tot, mut poly_safe, mut xfer_conn, mut xfer_ok, mut xfer_tot) = (0, 0, 0, 0, 0, 0, 0);
        let (mut eq1_on, mut eq12_on, mut eq_ov_sum) = (0, 0, 0);
        let (mut rms_e_mx, mut rms_a_mx, mut loop_mx) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &seed in &seeds {
            let mut vb = OpenVocab::default();
            let cfg = ResonanceConfig {
                use_swap_neg: true,
                use_r0_sponge: true,
                pin_interface: pin_if,
                skip_true_neg: true,
                max_rooms: 32,
                settle_epochs: 180,
                forget_tol: 0.30,
                ..Default::default()
            };
            let mut bank = DynamicResonanceBank::new(0, seed, cfg);

            // --- Stage 1 ---
            let e1 = encode_lines(&mut vb, &s1_lines);
            let v1 = vb.len();
            bank.train_stage(&e1, v1, true);
            let k1 = bank.rooms.len();
            let snap1: Vec<Vec<u64>> = (0..k1).map(|r| prefix_bits(&bank.rooms[r], v1)).collect();
            let s1_checks = [
                (["小明", "按下", "开关", "红灯", "亮"], ["小明", "按下", "开关", "红灯", "灭"]),
                (["小芳", "关掉", "开关", "绿灯", "灭"], ["小芳", "关掉", "开关", "绿灯", "亮"]),
                (["铜钱", "放入", "水盆", "沉", ""], ["铜钱", "放入", "水盆", "浮", ""]),
                (["树叶", "放入", "水碗", "浮", ""], ["树叶", "放入", "水碗", "沉", ""]),
            ];
            let eval_s1_ret = |b: &DynamicResonanceBank, vb_cur: &OpenVocab, max_r: usize| -> usize {
                let mut ok = 0;
                for (g, bad) in &s1_checks {
                    let gi: Vec<usize> = g.iter().filter(|s| !s.is_empty()).map(|s| vb_cur.get(s).unwrap()).collect();
                    let bi: Vec<usize> = bad.iter().filter(|s| !s.is_empty()).map(|s| vb_cur.get(s).unwrap()).collect();
                    let sg: f64 = b.energy(&gi, false, false).1.iter().take(max_r).sum();
                    let sb: f64 = b.energy(&bi, false, false).1.iter().take(max_r).sum();
                    if sg > sb + 1e-4 { ok += 1; }
                }
                ok
            };
            let s1_ret_seed = eval_s1_ret(&bank, &vb, k1);
            ret1_before += s1_ret_seed;
            ret_tot += s1_checks.len();

            // Stage-1 equivalence classes on switch-lamp (`on` vs `off`)
            let id_on = vb.get("亮").unwrap();
            let id_off = vb.get("灭").unwrap();
            let mut cls_on = BTreeSet::new();
            let mut cls_off = BTreeSet::new();
            let add_cls = |b: &DynamicResonanceBank, ids: &[usize], is_on: bool, c_on: &mut BTreeSet<_>, c_off: &mut BTreeSet<_>| {
                let best_r = (0..b.rooms.len())
                    .max_by(|&a, &c| {
                        let ea: f64 = b.rooms[a].forward_two_round(ids, &vec![1.0; ids.len()], &b.cfg, false).h1.iter().sum();
                        let ec: f64 = b.rooms[c].forward_two_round(ids, &vec![1.0; ids.len()], &b.cfg, false).h1.iter().sum();
                        ea.total_cmp(&ec)
                    }).unwrap_or(0);
                let rm = &b.rooms[best_r];
                let pol = if dot3(rm.qv(ids[1]), rm.kv(id_on, false)) >= dot3(rm.qv(ids[1]), rm.kv(id_off, false)) { 1 } else { -1 };
                let sig = extract_branch_class(b, ids, pol, true);
                if is_on { c_on.insert(sig); } else { c_off.insert(sig); }
            };
            for si in 0..8 {
                add_cls(&bank, &e1[si], si % 2 == 0, &mut cls_on, &mut cls_off);
            }
            eq1_on += cls_on.len();

            // --- Stage 2 ---
            let e2 = encode_lines(&mut vb, &s2_lines);
            let v2 = vb.len();
            assert!(v2 > v1, "open vocab must grow in Stage 2");
            bank.train_stage(&e2, v2, true);
            let k2 = bank.rooms.len();
            // Strict 0-bit physical forgetting on ALL Stage-1 rooms!
            for r in 0..k1 {
                assert_eq!(prefix_bits(&bank.rooms[r], v1), snap1[r], "Stage-1 room {r} drifted after Stage 2!");
                assert!(suffix_is_exact_zero(&bank.rooms[r], v1, v2), "Stage-1 room {r} leaked into new vocab!");
            }
            let snap2: Vec<Vec<u64>> = (0..k2).map(|r| prefix_bits(&bank.rooms[r], v2)).collect();
            for si in 0..4 {
                add_cls(&bank, &e2[si], si % 2 == 0, &mut cls_on, &mut cls_off);
            }
            eq12_on += cls_on.len();
            eq_ov_sum += cls_on.intersection(&cls_off).count();

            // --- Stage 3 ---
            let e3 = encode_lines(&mut vb, &s3_lines);
            let v3 = vb.len();
            assert!(v3 > v2, "open vocab must grow in Stage 3");
            bank.train_stage(&e3, v3, true);
            for r in 0..k2 {
                assert_eq!(prefix_bits(&bank.rooms[r], v2), snap2[r], "Stage-1/2 room {r} drifted after Stage 3!");
                assert!(suffix_is_exact_zero(&bank.rooms[r], v2, v3), "Stage-1/2 room {r} leaked into Stage-3 vocab!");
            }
            assert_eq!(eval_s1_ret(&bank, &vb, k1), s1_ret_seed, "Stage-1 frozen retention must be invariant");
            ret1_all += eval_s1_ret(&bank, &vb, bank.rooms.len());

            let ga = audit_bank_graph(&bank, 0.35);
            v_tot += ga.v;
            r3_tot += ga.rank3;
            e_tot += ga.edges.len();
            c_tot += ga.components;
            fc_tot += ga.fc;
            ed_tot += ga.ed;
            dr_tot += ga.pt_noncol_drift;
            pts_tot += ga.pt_single;
            beta_tot += ga.beta;
            rms_e_mx = rms_e_mx.max(ga.rms_edge_max);
            rms_a_mx = rms_a_mx.max(ga.rms_all_max);
            loop_mx = loop_mx.max(ga.loop_err_max);

            // Polysemy safety: Stage-1 `fruit` room (`苹果`+`橘子`) and Stage-3 `tech` room (`苹果`+`手机`)
            // must NEVER have a verified `Edge`/`Face` join between them!
            let id_apple = vb.get("苹果").unwrap();
            let id_orange = vb.get("橘子").unwrap();
            let id_phone = vb.get("手机").unwrap();
            let fruit_r = (0..k1).find(|&r| norm3(bank.rooms[r].qv(id_apple)) > 1e-3 && norm3(bank.rooms[r].qv(id_orange)) > 1e-3);
            let tech_r = (k2..bank.rooms.len()).find(|&r| norm3(bank.rooms[r].qv(id_apple)) > 1e-3 && norm3(bank.rooms[r].qv(id_phone)) > 1e-3);
            if let (Some(fr), Some(tr)) = (fruit_r, tech_r) {
                let direct_fused = ga.edges.iter().any(|&(a, b, _, _)| (a == fr && b == tr) || (a == tr && b == fr));
                assert!(!direct_fused, "fruit and tech sharing only `苹果` must stay Point (never fused)!");
                poly_safe += 1;
            }

            // Cross-stage held-out transfer: map Stage-2 `小兰` into Stage-1 `红灯` room (and `弹珠` into `水盆` room)
            // ONLY if the verified `Edge`/`Face` assembly graph connects them!
            for (src_w, dst_w, good, bad) in [
                ("小兰", "红灯", &["小兰", "按下", "开关", "红灯", "亮"][..], &["小兰", "按下", "开关", "红灯", "灭"][..]),
                ("弹珠", "水盆", &["弹珠", "放入", "水盆", "沉"][..], &["弹珠", "放入", "水盆", "浮"][..]),
            ] {
                xfer_tot += 1;
                let sw = vb.get(src_w).unwrap();
                let dw = vb.get(dst_w).unwrap();
                let r_src = (k1..k2).find(|&r| norm3(bank.rooms[r].qv(sw)) > 1e-3);
                let r_dst = (0..k1).find(|&r| norm3(bank.rooms[r].qv(dw)) > 1e-3);
                if let (Some(rs), Some(rd)) = (r_src, r_dst) {
                    if let Some(rot) = path_rot(ga.v, &ga.edges, rs, rd) {
                        xfer_conn += 1;
                        let mut tmp = bank.rooms[rd].clone();
                        tmp.q[sw] = mat3x3_mul_vec3(&rot, bank.rooms[rs].qv(sw));
                        tmp.k[sw] = mat3x3_mul_vec3(&rot, bank.rooms[rs].kv(sw, false));
                        let gi = vb.encode_existing(good);
                        let bi = vb.encode_existing(bad);
                        let eg: f64 = tmp.forward_two_round(&gi, &vec![1.0; gi.len()], &bank.cfg, false).h1.iter().sum();
                        let eb: f64 = tmp.forward_two_round(&bi, &vec![1.0; bi.len()], &bank.cfg, false).h1.iter().sum();
                        if eg > eb + 1e-4 { xfer_ok += 1; }
                    }
                }
            }

            // Local revocation: drop all Stage-3 rooms -> Stage-1/2 bits & retention stay 100% identical!
            bank.rooms.truncate(k2);
            for r in 0..k2 {
                assert_eq!(prefix_bits(&bank.rooms[r], v2), snap2[r]);
            }
            assert_eq!(eval_s1_ret(&bank, &vb, k1), s1_ret_seed, "revoking Stage 3 must preserve Stage-1 retention");
        }
        println!(
            "  pin_interface={pin_if:<5} | V={v_tot} r3={r3_tot}/{v_tot} E={e_tot}(fc={fc_tot},ed={ed_tot}) \
             C={c_tot} pt_s={pts_tot} drift={dr_tot} beta={beta_tot} rms_edge_max={rms_e_mx:.1e} rms_all_max={rms_a_mx:.4} \
             loop_max={loop_mx:.1e} | 0bit=ok ret={ret1_before}/{ret_tot}(all_rooms={ret1_all}/{ret_tot}) \
             poly_safe={poly_safe}/3 eq_on={eq1_on}->{eq12_on}(ov={eq_ov_sum}) xstage(conn={xfer_conn},ok={xfer_ok})/{xfer_tot}"
        );
    }
}
