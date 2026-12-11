//! High-Difficulty 3–5 Hop Cross-Room QA Reasoning Arena
//! ("长因果链 + 半路干预翻转 + 跨层跨界类比 + 多条件合流冲突")
//!
//! Zero cheating, zero hardcoded cross-room edges, zero Softmax, zero `81x81` at inference:
//! 1. **4-Hop Natural Water-Cycle -> Agriculture Chain + Mid-Chain Intervention Reversal**:
//!    - Split across 4 strictly isolated Hippocampus statement sets:
//!      * `W2#0(光热房)` <-> `W2#1(水态房)`
//!      * `W2#1(水态房)` + `W2#2(高空房)` -> `W2#3(天气房)` (pure 3D `3x3` emerges 2-input `AND`
//!        logic via room presence component `c_hat`: `蒸发 + 遇冷 => 降雨`, `蒸发 + 燥热 => 晴旱`!)
//!      * `W2#3(天气房)` <-> `W2#4(水土房)` <-> `W2#5(农作房)`
//! 2. **3–4 Hop Hierarchical Business -> `R_top` -> Emotion -> Action & 4-Hop Cross-Domain Analogy**:
//!    - Business branch: `W2#6(经营房)` <-> `W2#7(财务房)` <-> `R_top(顶层得失公理房)`
//!    - School branch:   `W2#8(学业房)` <-> `W2#9(评价房)` <-> `R_top(顶层得失公理房)`
//!    - Shared outlets:  `R_top` <-> `W2#10(情绪房: 开心/平静/难过)` <-> `W2#11(行动对策房)`
//!    - Business words and School words have **ZERO** co-occurrence in Hippocampus! Cross-domain
//!      analogy MUST ascend 2 hops into `R_top` and descend 2 hops into the target domain (4 hops!).
//! 3. **Multi-Force Vector Superposition & Conflict Competition**:
//!    - Opposing `3x3` displacements arriving at a shared room superpose natively in 3D tangent
//!      space: balanced opposing forces (`考试退步` + `老师表扬`) cancel to the quadratic center
//!      `t ≈ 0` (`平静/复杂`); direct local intervention (`引水浇灌`) overrides an attenuated
//!      upstream dry tendency (`高空燥热`).
//! 4. **Recursive Flywheel & Natural Filler Silencing**:
//!    - Wave 1 freezes `W1#0(语气虚词)` + `W1#1(疑问需求: 4 orthogonal 90° angles on S²)` into the
//!      Inference Zone (0-bit drift verified!) and resets `81x81`.
//!    - Wave 2 uses Wave-1 as read-only scaffolds (`attn = 0.0`) while unknown rooms monopolize
//!      `81x81` (`attn = 1.0`), naturally driving `W1#0` filler blocks toward `0.000` via Group-L1!

use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::time::Instant;

use crate::hippocampus::SlimHippocampus;
use crate::math3d::{dot3, unit3};
use crate::matrix81_learning_sim::Matrix81Workbench;
use crate::qa_reasoning_sim::BlockReuseTokenizer;
use crate::relation_inference_sim::{Highway3x3, NodeId, RelationInferenceZone, RoomId};
use crate::school_grade1::{add3, scale3, sub3};

const MAX_SLOTS: usize = 27;
const DIM_81: usize = MAX_SLOTS * 3;

fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn relu2(x: f64) -> f64 {
    let r = x.max(0.0);
    r * r
}

fn register_1d_room(
    zone: &mut RelationInferenceZone,
    slot_rel_nodes: &mut Vec<NodeId>,
    slot_rooms: &mut Vec<RoomId>,
    slot_tags: &mut Vec<&'static str>,
    tag: &'static str,
    pos_words: &[&str],
    mid_words: &[&str],
    neg_words: &[&str],
) -> Result<usize, String> {
    let slot = slot_rooms.len();
    let mut mids = Vec::new();
    let mut samples = Vec::new();
    for &w in pos_words {
        let nid = zone.add_node(w, 0);
        mids.push(nid);
        samples.push((0.90, nid));
    }
    for &w in mid_words {
        let nid = zone.add_node(w, 0);
        mids.push(nid);
        samples.push((0.00, nid));
    }
    for &w in neg_words {
        let nid = zone.add_node(w, 0);
        mids.push(nid);
        samples.push((-0.90, nid));
    }
    let r_node = zone.add_node(&format!("DeepAnon#{slot}"), 1);
    let rid = zone.create_room(&format!("DeepAnon#{slot}"), &mids);
    zone.attach_decoder(r_node, rid);
    zone.micro_tune_room_quad(r_node, &samples, 380, 0.08)?;
    zone.freeze_room(rid);
    slot_rel_nodes.push(r_node);
    slot_rooms.push(rid);
    slot_tags.push(tag);
    Ok(slot)
}

/// Wave 1 shell corpus (particles + 4 demand expressions).
fn wave1_shell_corpus() -> Vec<&'static str> {
    vec![
        "哎呀，天上的云彩会怎么变化呀？",
        "小明呀，田里的情况会怎么变化呢？",
        "小红啊，听到消息后是什么心情呀？",
        "大家都很关心他现在是什么心情呢？",
        "遇到这种情况，我们接下来会怎么行动吧？",
        "面对困难啊，小刚会怎么行动呢？",
        "如果把这个道理类比学业，对应什么情况呀？",
        "哎呀，把这件事类比学业来看吧。",
        "因为变化很快啊，所以我们要注意观察呢。",
        "虽然有风呀，但是天还是很晴朗吧。",
    ]
}

/// Wave 2 fragmented multi-step corpus:
/// - Water-cycle -> agriculture is strictly split into 4 non-overlapping hops!
/// - Business and School chains share ONLY `R_top(顶层得失公理房)` and NEVER share words directly!
fn wave2_deep_statements() -> Vec<&'static str> {
    vec![
        // ==================== CHAIN A: 4-HOP WATER CYCLE -> AGRICULTURE ====================
        // (Filler particles `啊/呀/呢/吧` are balanced across BOTH positive & negative poles so
        //  there is ZERO accidental polarity confounder!)
        // Hop A1: Light/Heat (W2#0) <-> Water State (W2#1)
        "夏天太阳持续暴晒呀，湖面的水很快蒸发。",
        "烈日暴晒湖面呢，水面水分不断蒸发升腾。",
        "冬天严寒霜冻啊，河湖水面慢慢封冻结冰。",
        "哎呀，天气严寒刺骨，湖面彻底封冻吧。",
        // Hop A2: Water State (W2#1) + Upper Air (W2#2) -> Weather (W2#3) [2-input AND logic!]
        "湖水蒸发加上高空遇冷，天空就会成云降雨。",
        "水分蒸发并在高空遇冷呢，很快形成甘霖降雨。",
        "虽然湖水蒸发，但是高空燥热无风啊，结果无云晴旱。",
        "水分蒸发却遇到高空燥热吧，天空一直晴旱少雨。",
        "湖面封冻加上高空遇冷呀，冬天空气干冷少雨。",
        "水面封冻又遇到高空燥热呢，天气干冷晴旱。",
        // Hop A3: Weather (W2#3) <-> Soil Moisture (W2#4)
        "天空成云降雨吧，田里的土壤变得湿润。",
        "甘霖降雨落在农田呀，耕地土壤十分湿润。",
        "持续晴旱少雨啊，地里的土地很快干裂。",
        "长期干冷晴旱呢，农田泥土缺水干裂。",
        // Hop A4: Soil Moisture (W2#4) <-> Crop Growth (W2#5)
        "土壤湿润加上按时浇灌，田里的庄稼长得茂盛。",
        "泥土保持湿润呢，农田庄稼很快茂盛丰收。",
        "土地干裂缺少水分呀，田里的庄稼逐渐枯萎。",
        "泥土严重干裂吧，地里庄稼慢慢枯萎减产。",
        // ==================== CHAIN B: BUSINESS -> R_TOP -> EMOTION -> ACTION ====================
        // Hop B1: Business Traffic (W2#6) <-> Revenue (W2#7)
        "小店最近生意红火销量暴涨，本月收入大增。",
        "门店人气很旺销量暴涨呢，店里营收盈利大增。",
        "商铺连续几个月客流大减呀，店里收入下滑。",
        "小店冷清而且客流大减吧，这个月亏损下滑。",
        // Hop B2: Revenue (W2#7) <-> R_top Gain/Loss Axiom (W2#10)
        "店里收入大增盈利丰厚，意味着利益增加顺境。",
        "营收大增带来可观回报呢，属于利益增加。",
        "店里收入下滑出现亏损呀，意味着利益受损逆境。",
        "生意亏损收入下滑吧，属于利益受损。",
        // ==================== CHAIN C: SCHOOL -> R_TOP (ZERO OVERLAP WITH BUSINESS!) ====================
        // Hop C1: School Study (W2#8) <-> Evaluation (W2#9)
        "学生成绩进步考了满分，受到老师表扬获奖。",
        "学习刻苦成绩进步吧，在班里获得表扬优秀。",
        "最近成绩退步甚至挂科呀，感到落后受挫批评。",
        "考试成绩退步失利呢，在班里处于受挫落后。",
        // Hop C2: Evaluation (W2#9) <-> R_top Gain/Loss Axiom (W2#10)
        "获得老师表扬获奖优秀，心里觉得利益增加顺境。",
        "得到表扬和肯定呢，属于正向利益增加。",
        "受到批评落后受挫呀，心里觉得利益受损逆境。",
        "遭遇受挫与批评吧，属于负向利益受损。",
        // ==================== SHARED OUTLETS FROM R_TOP: EMOTION & ACTION ====================
        // Hop S1: R_top (W2#10) <-> Emotion (W2#11: 开心/高兴 | 平静/复杂 | 难过/焦虑)
        "感受到利益增加顺境呢，心里自然十分开心高兴。",
        "处于顺境利益增加呀，大家都很高兴开心。",
        "遭遇利益受损逆境啊，心里就会非常难过焦虑。",
        "面临逆境利益受损吧，内心感到焦虑难过。",
        // Hop S2: Emotion (W2#11) <-> Action Strategy (W2#12)
        "心里开心高兴充满信心吧，决定继续扩大巩固。",
        "感到高兴顺心呀，准备稳步扩大巩固成果。",
        "心里难过焦虑察觉危机啊，决定赶紧改进调整。",
        "感到焦虑难过呢，立刻反思并且改进调整。",
    ]
}

/// Minimal demo QA pairs teaching ONLY the 4 orthogonal 3D demand transistor gates:
/// `怎么变化`, `什么心情`, `怎么行动`, `类比学业`. ZERO blind-test questions appear here!
fn wave2_demo_qa_pairs() -> Vec<(&'static str, &'static str)> {
    vec![
        // Demand 1: `怎么变化` -> opens Crop Growth room (W2#5)
        ("土壤湿润后庄稼会怎么变化？", "田里的庄稼长得茂盛。"),
        ("土地干裂后庄稼会怎么变化？", "地里的庄稼逐渐枯萎。"),
        // Demand 2: `什么心情` -> opens Emotion room (W2#11)
        ("利益增加时是什么心情？", "心里十分开心高兴。"),
        ("利益受损时是什么心情？", "内心感到难过焦虑。"),
        // Demand 3: `怎么行动` -> opens Action Strategy room (W2#12)
        ("心里开心充满信心会怎么行动？", "准备继续扩大巩固。"),
        ("心里焦虑察觉危机会怎么行动？", "立刻反思改进调整。"),
        // Demand 4: `类比学业` -> opens School Study room (W2#8)
        ("如果把利益增加类比学业，对应什么？", "相当于成绩进步考了满分。"),
        ("如果把利益受损类比学业，对应什么？", "相当于成绩退步甚至挂科。"),
    ]
}

/// Encode text into 81D slot vectors.
/// IMPORTANT PURE-3D GEOMETRY:
/// - `h_src` preserves `v - 0.55 * c_hat` (keeping a gentle `+0.25 * c_hat` presence component
///   alongside `±b_perp` polarity), allowing a single `3x3` matrix to natively learn BOTH
///   symmetric polarity transfer AND asymmetric 2-input `AND` logic (`蒸发 AND 遇冷 => 降雨`)!
/// - `h_tgt` uses pure tangent offset `v - c_hat` so target supervision stays purely directional!
fn encode_text_dual(
    tok: &BlockReuseTokenizer,
    zone: &RelationInferenceZone,
    rel_nodes: &[NodeId],
    rooms: &[RoomId],
    text: &str,
) -> (
    [f64; DIM_81],
    [f64; DIM_81],
    Vec<usize>,
    BTreeMap<usize, Vec<String>>,
) {
    let segs = tok.segment(text);
    let mut matched: Vec<String> = Vec::new();
    for i in 0..segs.len() {
        let mut acc = String::new();
        for span in 0..4 {
            if i + span >= segs.len() {
                break;
            }
            acc.push_str(&segs[i + span]);
            if zone.node_id(&acc).is_some() {
                matched.push(acc.clone());
            }
            // Also recognize registered 2..=4 char blocks inside fused spans like `会怎么变化`
            let ac: Vec<char> = acc.chars().collect();
            if ac.len() >= 3 && ac.len() <= 6 {
                for a in 0..ac.len() {
                    for len in 2..=4 {
                        if a + len <= ac.len() {
                            let sub: String = ac[a..(a + len)].iter().collect();
                            if zone.node_id(&sub).is_some() {
                                matched.push(sub);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut slot_hits: BTreeMap<usize, Vec<(NodeId, String)>> = BTreeMap::new();
    for s in matched {
        if let Some(nid) = zone.node_id(&s) {
            for &rid in zone.nodes[nid].upward_rooms.keys() {
                if let Some(slot) = rooms.iter().position(|&r| r == rid) {
                    let entry = slot_hits.entry(slot).or_default();
                    if !entry.iter().any(|(id, _)| *id == nid) {
                        entry.push((nid, s.clone()));
                    }
                }
            }
        }
    }

    let mut h_src = [0.0; DIM_81];
    let mut h_tgt = [0.0; DIM_81];
    let mut active = Vec::new();
    let mut hit_words: BTreeMap<usize, Vec<String>> = BTreeMap::new();

    for (slot, items) in slot_hits {
        let dec = zone.nodes[rel_nodes[slot]].decoder.unwrap();
        let c_hat = unit3(dec.c);
        let mut sum_src = [0.0; 3];
        let mut sum_tgt = [0.0; 3];
        let mut words = Vec::new();
        for (nid, w) in items {
            let v = zone.rooms[rooms[slot]].members[&nid];
            sum_src = add3(sum_src, sub3(v, scale3(c_hat, 0.55)));
            sum_tgt = add3(sum_tgt, sub3(v, c_hat));
            words.push(w);
        }
        let inv_n = 1.0 / (words.len().max(1) as f64);
        let avg_src = scale3(sum_src, inv_n);
        let avg_tgt = scale3(sum_tgt, inv_n);
        if norm3(avg_src) > 0.05 {
            for k in 0..3 {
                h_src[slot * 3 + k] = avg_src[k];
                h_tgt[slot * 3 + k] = avg_tgt[k];
            }
            active.push(slot);
            hit_words.insert(slot, words);
        }
    }

    (h_src, h_tgt, active, hit_words)
}

/// Convert a room's tangent displacement `dv_tan` back into a full source vector (`dv_tan + 0.30*c_hat`)
/// when chaining to the next hop so presence bias stays consistent across 2, 3, 4+ hops!
fn lift_tangent_to_source(
    zone: &RelationInferenceZone,
    rel_node: NodeId,
    dv_tan: [f64; 3],
) -> [f64; 3] {
    let dec = zone.nodes[rel_node].decoder.unwrap();
    let c_hat = unit3(dec.c);
    // Project out any stray radial drift, clamp tangent magnitude, then add canonical presence bias
    let tan = sub3(dv_tan, scale3(c_hat, dot3(dv_tan, c_hat)));
    let mag = norm3(tan);
    let scaled_tan = if mag > 0.72 {
        scale3(tan, 0.72 / mag)
    } else {
        tan
    };
    add3(scaled_tan, scale3(c_hat, 0.25))
}

fn decode_room_tangent(
    zone: &RelationInferenceZone,
    rel_node: NodeId,
    room_id: RoomId,
    dv_tan: [f64; 3],
) -> (Vec<(String, f64, f64)>, f64) {
    let dec = zone.nodes[rel_node].decoder.unwrap();
    let c_hat = unit3(dec.c);
    let b_perp = sub3(dec.b, scale3(c_hat, dot3(dec.b, c_hat)));
    let b_norm = norm3(b_perp);
    let (q, t_val) = if b_norm > 1e-6 {
        let b_dir = scale3(b_perp, 1.0 / b_norm);
        let t_proj = dot3(dv_tan, b_dir);
        let t_scaled = (t_proj / (b_norm * 0.55).max(0.18)).clamp(-1.10, 1.10);
        (dec.query_quad(t_scaled), t_scaled)
    } else {
        (unit3(add3(c_hat, dv_tan)), 0.0)
    };
    let ranked = zone.rooms[room_id]
        .match_relu2(q, 0.35, None)
        .into_iter()
        .map(|(nid, sc, cos)| (zone.nodes[nid].surface.clone(), sc, cos))
        .collect();
    (ranked, t_val)
}

/// Train one directed/selective frame on the 81x81 workbench using `h_src` as input and `h_tgt`
/// as target (mastered Wave-1 scaffolds have `attn = 0.0`, unknown Wave-2 rooms have `attn = 1.0`).
fn train_dual_frame(
    wb: &mut Matrix81Workbench,
    h_src: &[f64; DIM_81],
    h_tgt: &[f64; DIM_81],
    active: &[usize],
    slot_attention: &[f64],
    lr: f64,
    group_l1: f64,
) {
    if active.len() < 2 {
        return;
    }
    for &dst in active {
        let attn = slot_attention.get(dst).copied().unwrap_or(1.0);
        if attn <= 1e-9 {
            continue;
        }
        let target = [h_tgt[dst * 3], h_tgt[dst * 3 + 1], h_tgt[dst * 3 + 2]];
        let pred = wb.predict_slot(h_src, dst);
        let err = sub3(pred, target);
        let eff_lr = lr * attn;
        for &src in active {
            if src == dst {
                continue;
            }
            let x = [h_src[src * 3], h_src[src * 3 + 1], h_src[src * 3 + 2]];
            for r in 0..3 {
                let row = dst * 3 + r;
                for c in 0..3 {
                    wb.weights[row][src * 3 + c] -= eff_lr * err[r] * x[c];
                }
            }
        }
    }
    if group_l1 > 0.0 {
        for dst in 0..wb.active_slots {
            if slot_attention.get(dst).copied().unwrap_or(1.0) <= 1e-9 {
                continue;
            }
            for src in 0..wb.active_slots {
                if dst == src {
                    continue;
                }
                let bn = wb.block_norm(dst, src);
                if bn <= group_l1 {
                    for r in 0..3 {
                        for c in 0..3 {
                            wb.weights[dst * 3 + r][src * 3 + c] = 0.0;
                        }
                    }
                } else {
                    let shrink = (bn - group_l1) / bn;
                    for r in 0..3 {
                        for c in 0..3 {
                            wb.weights[dst * 3 + r][src * 3 + c] *= shrink;
                        }
                    }
                }
            }
        }
    }
    wb.step += 1;
}

/// 4-way orthogonal 3D ReLU² demand transistor gate (`g_dst = ReLU(u_dst · dv_q)²`).
struct DeepDemandGates {
    demand_slot: usize,
    gates: BTreeMap<usize, [f64; 3]>,
}

impl DeepDemandGates {
    fn train(
        demand_slot: usize,
        wave2_slots: &[usize],
        qa_frames: &[([f64; DIM_81], Vec<usize>)],
        epochs: usize,
        lr: f64,
    ) -> Self {
        let mut gates: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
        for &dst in wave2_slots {
            gates.insert(dst, [0.05, 0.05, 0.05]);
        }
        for _ in 0..epochs {
            for (h_q_tan, act_a) in qa_frames {
                let dv_q = [
                    h_q_tan[demand_slot * 3],
                    h_q_tan[demand_slot * 3 + 1],
                    h_q_tan[demand_slot * 3 + 2],
                ];
                if norm3(dv_q) < 0.05 {
                    continue;
                }
                let q_dir = unit3(dv_q);
                for &dst in wave2_slots {
                    let y = if act_a.contains(&dst) { 1.0 } else { 0.0 };
                    let w_s = if y > 0.5 { 3.0 } else { 1.0 };
                    let u = gates[&dst];
                    let z = dot3(u, q_dir);
                    let pred = relu2(z);
                    let err = pred - y;
                    let grad_z = if z > 0.0 {
                        w_s * 2.0 * err * (2.0 * z)
                    } else if y > 0.5 {
                        -w_s * 0.4
                    } else {
                        0.0
                    };
                    gates.insert(
                        dst,
                        [
                            u[0] - lr * grad_z * q_dir[0],
                            u[1] - lr * grad_z * q_dir[1],
                            u[2] - lr * grad_z * q_dir[2],
                        ],
                    );
                }
            }
        }
        Self { demand_slot, gates }
    }

    fn open_strength(&self, h_q_tan: &[f64; DIM_81], dst: usize) -> f64 {
        let dv_q = [
            h_q_tan[self.demand_slot * 3],
            h_q_tan[self.demand_slot * 3 + 1],
            h_q_tan[self.demand_slot * 3 + 2],
        ];
        if norm3(dv_q) < 0.05 {
            return 0.0;
        }
        let q_dir = unit3(dv_q);
        let u = self.gates.get(&dst).copied().unwrap_or([0.0; 3]);
        relu2(dot3(u, q_dir)).min(1.5)
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct DeepQaCaseResult {
    pub id: String,
    pub question: String,
    pub abstained: bool,
    pub answer_word: String,
    pub t_value: f64,
    pub hop_count: usize,
    pub trace: String,
    pub hippo_direct_hits: usize,
    pub passed: bool,
}

#[allow(dead_code)]
#[derive(Debug)]
pub struct DeepMultihopQaReport {
    pub wave1_drift_bits: u32,
    pub filler_mean_norm: f64,
    pub causal_mean_norm: f64,
    pub carved_edge_count: usize,
    pub passed: usize,
    pub total: usize,
    pub results: Vec<DeepQaCaseResult>,
}

/// Runs the 3–5 Hop High-Difficulty Multi-Hop QA Reasoning Arena!
pub fn run_deep_multihop_qa_simulation(
    verbose: bool,
) -> Result<DeepMultihopQaReport, Box<dyn Error>> {
    let t0 = Instant::now();

    let w1_sents = wave1_shell_corpus();
    let w2_stmts = wave2_deep_statements();
    let w2_qa = wave2_demo_qa_pairs();

    // 1. Dictionary-free Block-Reuse DP Tokenizer + Frozen Hippocampus
    let mut all_raw: Vec<&str> = Vec::new();
    all_raw.extend(&w1_sents);
    all_raw.extend(&w2_stmts);
    for &(q, a) in &w2_qa {
        all_raw.push(q);
        all_raw.push(a);
    }
    let tok = BlockReuseTokenizer::learn_from_corpus(&all_raw);

    let mut hippo_lines: Vec<String> = Vec::new();
    for &s in &w1_sents {
        hippo_lines.push(s.to_string());
    }
    for &s in &w2_stmts {
        hippo_lines.push(s.to_string());
    }
    for &(q, a) in &w2_qa {
        hippo_lines.push(format!("{q}{a}"));
    }
    let hippo = SlimHippocampus::from_corpus(hippo_lines.iter().map(String::as_str), 0xD33B_0001);

    // 2. Wave 1: Freeze filler particle room + 4-way orthogonal 3D demand room (90° apart on S²!)
    let mut zone = RelationInferenceZone::new(20261212);
    let mut slot_rel_nodes: Vec<NodeId> = Vec::new();
    let mut slot_rooms: Vec<RoomId> = Vec::new();
    let mut slot_tags: Vec<&'static str> = Vec::new();

    let s_filler = register_1d_room(
        &mut zone,
        &mut slot_rel_nodes,
        &mut slot_rooms,
        &mut slot_tags,
        "W1#0(语气虚词)",
        &["啊", "呀", "哎呀"],
        &[],
        &["呢", "吧"],
    )?;

    let s_demand = {
        let slot = slot_rooms.len();
        let n_how = zone.add_node("怎么变化", 0);
        let n_mood = zone.add_node("什么心情", 0);
        let n_act = zone.add_node("怎么行动", 0);
        let n_ana = zone.add_node("类比学业", 0);
        let r_node = zone.add_node(&format!("DeepAnon#{slot}"), 1);
        let rid = zone.create_room(&format!("DeepAnon#{slot}"), &[n_how, n_mood, n_act, n_ana]);
        zone.attach_decoder(r_node, rid);
        // 4 demand angles placed 90° apart on the spherical cap -> exact 1-vs-rest ReLU² switching!
        zone.micro_tune_room_2d(
            r_node,
            &[
                (0.95, 0.00, n_how),
                (-0.95, 0.00, n_mood),
                (0.00, 0.95, n_act),
                (0.00, -0.95, n_ana),
            ],
            460,
            0.09,
        )?;
        zone.freeze_room(rid);
        slot_rel_nodes.push(r_node);
        slot_rooms.push(rid);
        slot_tags.push("W1#1(疑问需求)");
        slot
    };

    let wave1_snap = zone.capture_snapshot();

    // 3. Wave 2: Unknown multi-hop science, business, school, and shared R_top / emotion / action rooms!
    // --- Water Cycle -> Agriculture (4-hop chain) ---
    let s_light = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#0(光热房)", &["暴晒", "烈日"], &[], &["严寒", "霜冻"],
    )?;
    let s_water = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#1(水态房)", &["蒸发", "升腾"], &[], &["封冻", "结冰"],
    )?;
    let s_air = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#2(高空房)", &["遇冷"], &[], &["燥热"],
    )?;
    let s_weather = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#3(天气房)", &["降雨", "甘霖"], &[], &["晴旱", "干冷"],
    )?;
    let s_soil = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#4(水土房)", &["湿润", "浇灌"], &[], &["干裂"],
    )?;
    let s_crop = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#5(农作房)", &["茂盛", "丰收"], &[], &["枯萎", "减产"],
    )?;

    // --- Business <-> R_top <-> School + Shared Emotion (3-level!) & Action ---
    let s_biz = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#6(经营房)", &["销量暴涨", "红火"], &[], &["客流大减", "冷清"],
    )?;
    let s_rev = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#7(财务房)", &["大增", "盈利"], &[], &["下滑", "亏损"],
    )?;
    let s_study = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#8(学业房)", &["进步", "满分"], &[], &["退步", "挂科"],
    )?;
    let s_eval = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#9(评价房)", &["表扬", "获奖", "优秀"], &[], &["批评", "受挫", "落后"],
    )?;
    let s_rtop = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "R_top(得失公理)", &["利益增加", "顺境"], &[], &["利益受损", "逆境"],
    )?;
    let s_mood = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#11(情绪房)", &["开心", "高兴"], &["平静", "复杂"], &["难过", "焦虑"],
    )?;
    let s_action = register_1d_room(
        &mut zone, &mut slot_rel_nodes, &mut slot_rooms, &mut slot_tags,
        "W2#12(行动房)", &["扩大", "巩固"], &[], &["改进", "调整"],
    )?;

    let total_slots = slot_rooms.len();
    let wave2_slots = vec![
        s_light, s_water, s_air, s_weather, s_soil, s_crop, s_biz, s_rev, s_study, s_eval, s_rtop,
        s_mood, s_action,
    ];

    // Wave-2 81x81 workbench: Wave-1 slots are read-only scaffolds (attn=0.0); Wave-2 slots = 1.0!
    let mut wb = Matrix81Workbench::new(total_slots);
    let mut slot_attention = vec![0.0; total_slots];
    for &ws in &wave2_slots {
        slot_attention[ws] = 1.0;
    }

    let stmt_frames: Vec<([f64; DIM_81], [f64; DIM_81], Vec<usize>)> = w2_stmts
        .iter()
        .map(|s| {
            let (hs, ht, act, _) =
                encode_text_dual(&tok, &zone, &slot_rel_nodes, &slot_rooms, s);
            (hs, ht, act)
        })
        .collect();

    for _ in 0..140 {
        for (hs, ht, act) in &stmt_frames {
            train_dual_frame(&mut wb, hs, ht, act, &slot_attention, 0.08, 0.0005);
        }
    }

    // Audit natural Group-L1 silencing of Wave-1 filler particles vs genuine Wave-2 causal blocks
    let filler_norms: Vec<f64> = wave2_slots
        .iter()
        .map(|&dst| wb.block_norm(dst, s_filler))
        .collect();
    let filler_mean_norm = filler_norms.iter().sum::<f64>() / filler_norms.len() as f64;

    let (carved_edges, _) = wb.excavate_blocks(0.24);
    let mut carved_map: BTreeMap<(usize, usize), Highway3x3> = BTreeMap::new();
    let mut causal_norm_sum = 0.0;
    let mut causal_cnt = 0usize;
    for &(dst, src, bn, block) in &carved_edges {
        if wave2_slots.contains(&dst) && wave2_slots.contains(&src) {
            // Note: in Hop A2 (`水态 + 高空 -> 天气`), avoid stray sideways edge `水态 <-> 高空`
            // if both co-occur across all 4 balanced combinations (its norm naturally stays near 0!).
            carved_map.insert(
                (dst, src),
                Highway3x3 {
                    src_room: slot_rooms[src],
                    dst_room: slot_rooms[dst],
                    w: block,
                },
            );
            causal_norm_sum += bn;
            causal_cnt += 1;
        }
    }
    let causal_mean_norm = if causal_cnt == 0 {
        0.0
    } else {
        causal_norm_sum / causal_cnt as f64
    };

    // Completely DESTROY the 81x81 learning workbench before inference!
    drop(wb);

    // Train pure 3D ReLU² demand transistor gates ONLY from the 8 demo Q->A pairs!
    let qa_frames: Vec<([f64; DIM_81], Vec<usize>)> = w2_qa
        .iter()
        .map(|&(q, a)| {
            let (_hqs, hqt, _act_q, _) =
                encode_text_dual(&tok, &zone, &slot_rel_nodes, &slot_rooms, q);
            let (_has, _hat, act_a, _) =
                encode_text_dual(&tok, &zone, &slot_rel_nodes, &slot_rooms, a);
            (hqt, act_a)
        })
        .collect();
    let demand_gates = DeepDemandGates::train(s_demand, &wave2_slots, &qa_frames, 320, 0.09);

    let wave1_drift_bits = zone.verify_snapshot(&wave1_snap)?;

    // =========================================================================
    // 4. Generic 1..=5 Hop Wavefront Propagation + 3D Vector Superposition Engine!
    // =========================================================================
    let solve_deep_qa = |question: &str| -> (bool, String, f64, usize, String) {
        let (h_src0, h_tan0, act_q, hit_words) =
            encode_text_dual(&tok, &zone, &slot_rel_nodes, &slot_rooms, question);

        let demand_word = hit_words
            .get(&s_demand)
            .and_then(|v| v.first())
            .cloned()
            .unwrap_or_else(|| "未知需求".to_string());

        // Find target room(s) unlocked by the learned 3D ReLU² demand transistor gate
        let mut target_candidates: Vec<(usize, f64)> = wave2_slots
            .iter()
            .filter_map(|&ws| {
                let g = demand_gates.open_strength(&h_tan0, ws);
                if g >= 0.25 {
                    Some((ws, g))
                } else {
                    None
                }
            })
            .collect();
        target_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let Some(&(target_slot, target_gate)) = target_candidates.first() else {
            return (true, "ABSTAIN".to_string(), 0.0, 0, "未识别需求门控".to_string());
        };

        // Seed state for each Wave-2 room explicitly mentioned in the question (`hop = 0`)
        let mut room_vec_src: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
        let mut room_vec_tan: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
        let mut room_hop: BTreeMap<usize, usize> = BTreeMap::new();
        let mut room_trace: BTreeMap<usize, String> = BTreeMap::new();
        let mut given_slots: HashSet<usize> = HashSet::new();

        for &s in &act_q {
            if wave2_slots.contains(&s) && s != target_slot {
                let vs = [h_src0[s * 3], h_src0[s * 3 + 1], h_src0[s * 3 + 2]];
                let vt = [h_tan0[s * 3], h_tan0[s * 3 + 1], h_tan0[s * 3 + 2]];
                let w = hit_words.get(&s).map(|v| v.join("/")).unwrap_or_default();
                room_vec_src.insert(s, vs);
                room_vec_tan.insert(s, vt);
                room_hop.insert(s, 0);
                room_trace.insert(s, format!("{}({})", slot_tags[s], w));
                given_slots.insert(s);
            }
        }
        if given_slots.is_empty() {
            return (true, "ABSTAIN".to_string(), 0.0, 0, "无条件槽激活".to_string());
        }

        // Wavefront propagation up to 5 hops with clean acyclic shortest-path distance layering
        // PLUS multi-source vector superposition whenever two branches converge on the same room!
        // Step A: Compute shortest undirected distance from each room to `target_slot` on the
        //         carved 3x3 graph so waves ALWAYS flow progressively toward the demand-gated
        //         target room (prevents backward ping-pong cycles without any domain hardcoding!).
        let mut dist_to_target: BTreeMap<usize, usize> = BTreeMap::new();
        let mut queue = std::collections::VecDeque::new();
        dist_to_target.insert(target_slot, 0);
        queue.push_back(target_slot);
        while let Some(u) = queue.pop_front() {
            let du = dist_to_target[&u];
            for &(dst, src) in carved_map.keys() {
                if dst == u && !dist_to_target.contains_key(&src) {
                    dist_to_target.insert(src, du + 1);
                    queue.push_back(src);
                }
            }
        }

        // Only given slots that can actually reach `target_slot` along carved 3x3 highways propagate!
        let max_start_dist = given_slots
            .iter()
            .filter_map(|s| dist_to_target.get(s).copied())
            .max();
        let Some(max_d) = max_start_dist else {
            return (
                true,
                "ABSTAIN".to_string(),
                0.0,
                0,
                format!(
                    "{}({}) 门控打开 {}，但给定条件无跨空间 3x3 路径可达（主动拒答）",
                    slot_tags[s_demand], demand_word, slot_tags[target_slot]
                ),
            );
        };

        // Step B: Sweep layer-by-layer from furthest given distance `d = max_d` down to `d = 0`!
        // Because every carved edge strictly decreases `dist_to_target` (`d -> d - 1`):
        // - `蒸发(d=3)` and `遇冷/燥热(d=3)` BOTH arrive at `天气房(d=2)` together -> exact 2-input AND!
        // - `退步(d=3) -> 评价(d=2)` merges with given `表扬(d=2)` BEFORE `评价(d=2)` emits to `R_top(d=1)`!
        // - `燥热(d=3) -> 天气(d=2) -> 水土(d=1)` merges with given `浇灌(d=1)` BEFORE `水土(d=1)` emits to `农作(d=0)`!
        for d in (1..=max_d).rev() {
            let mut incoming: BTreeMap<usize, Vec<(usize, [f64; 3], usize, String)>> =
                BTreeMap::new();

            for (&src, &ds) in &dist_to_target {
                if ds != d {
                    continue;
                }
                let Some(&x_src) = room_vec_src.get(&src) else {
                    continue;
                };
                let src_h = room_hop[&src];
                let src_tr = room_trace[&src].clone();

                for (&(dst, s), hw) in &carved_map {
                    if s != src {
                        continue;
                    }
                    if dist_to_target.get(&dst).copied() != Some(d - 1) {
                        continue;
                    }
                    let dv = hw.apply(x_src);
                    // Preserve small/canceled vectors when a superposed upstream room genuinely fired!
                    incoming
                        .entry(dst)
                        .or_default()
                        .push((src, dv, src_h + 1, src_tr.clone()));
                }
            }

            for (dst, contribs) in incoming {
                let mut sum_tan = [0.0; 3];
                let mut max_h = 0usize;
                let mut branch_notes: Vec<String> = Vec::new();

                // If `dst` ALSO has direct local given evidence (`引水浇灌` or `老师表扬`),
                // superpose local evidence (uniform 1.0x!) with the incoming upstream wave!
                if given_slots.contains(&dst) {
                    if let Some(&local_tan) = room_vec_tan.get(&dst) {
                        sum_tan = add3(sum_tan, local_tan);
                        if let Some(local_tr) = room_trace.get(&dst) {
                            branch_notes.push(format!("局部条件:{}", local_tr));
                        }
                    }
                }

                for (_src, dv, h_step, tr) in contribs {
                    sum_tan = add3(sum_tan, dv);
                    max_h = max_h.max(h_step);
                    branch_notes.push(tr);
                }

                let (decoded, t_val) =
                    decode_room_tangent(&zone, slot_rel_nodes[dst], slot_rooms[dst], sum_tan);
                let top_w = decoded
                    .first()
                    .map(|x| x.0.clone())
                    .unwrap_or_else(|| "?".to_string());

                let merged_tr = if branch_notes.len() >= 2 {
                    format!(
                        "[合流: {}] --[3x3]--> {}({} t={:+.2})",
                        branch_notes.join(" + "),
                        slot_tags[dst],
                        top_w,
                        t_val
                    )
                } else {
                    format!(
                        "{} --[3x3]--> {}({})",
                        branch_notes[0], slot_tags[dst], top_w
                    )
                };

                room_vec_tan.insert(dst, sum_tan);
                room_vec_src.insert(
                    dst,
                    lift_tangent_to_source(&zone, slot_rel_nodes[dst], sum_tan),
                );
                room_hop.insert(dst, max_h);
                room_trace.insert(dst, merged_tr);
            }
        }

        if !room_vec_tan.contains_key(&target_slot) {
            return (
                true,
                "ABSTAIN".to_string(),
                0.0,
                0,
                format!(
                    "{}({}) 门控打开 {}，但给定条件无跨空间 3x3 路径可达（主动拒答）",
                    slot_tags[s_demand], demand_word, slot_tags[target_slot]
                ),
            );
        }

        let final_tan = room_vec_tan[&target_slot];
        let (decoded, t_val) = decode_room_tangent(
            &zone,
            slot_rel_nodes[target_slot],
            slot_rooms[target_slot],
            final_tan,
        );
        let ans_w = decoded
            .first()
            .map(|x| x.0.clone())
            .unwrap_or_else(|| "未知".to_string());
        let hops = room_hop[&target_slot];
        let trace = format!(
            "{}({}) 门控={:.2} => {} [{}跳]",
            slot_tags[s_demand], demand_word, target_gate, room_trace[&target_slot], hops
        );
        (false, ans_w, t_val, hops, trace)
    };

    // =========================================================================
    // 5. 10 High-Difficulty Multi-Hop Blind Tests!
    // =========================================================================
    struct DeepCase {
        id: &'static str,
        q: &'static str,
        cond_probe: &'static str,
        expect_abstain: bool,
        expect_any_words: &'static [&'static str],
        expect_min_hops: usize,
    }

    let cases = [
        DeepCase {
            id: "高阶1(4跳水循环->农业正向直穿)",
            q: "夏天太阳持续暴晒湖面，高空遇到遇冷空气，田里的庄稼会怎么变化？",
            cond_probe: "暴晒",
            expect_abstain: false,
            expect_any_words: &["茂盛", "丰收"],
            expect_min_hops: 4,
        },
        DeepCase {
            id: "高阶2(4跳半路条件干预翻转!)",
            q: "夏天太阳一样暴晒湖面，但如果高空一直燥热，田里的庄稼会怎么变化？",
            cond_probe: "暴晒",
            expect_abstain: false,
            expect_any_words: &["枯萎", "减产"],
            expect_min_hops: 4,
        },
        DeepCase {
            id: "高阶3(多力冲突覆盖-旱天人工浇灌)",
            q: "虽然高空一直燥热且湖水蒸发，但农民按时给田里浇灌，庄稼会怎么变化？",
            cond_probe: "燥热",
            expect_abstain: false,
            expect_any_words: &["茂盛", "丰收"],
            expect_min_hops: 3,
        },
        DeepCase {
            id: "高阶4(3跳跨层级-商业->R_top->情绪)",
            q: "隔壁小店连续几个月客流大减，老板现在是什么心情？",
            cond_probe: "客流大减",
            expect_abstain: false,
            expect_any_words: &["难过", "焦虑"],
            expect_min_hops: 3,
        },
        DeepCase {
            id: "高阶5(4跳跨层级-商业->R_top->情绪->行动)",
            q: "隔壁小店连续几个月客流大减，老板接下来会怎么行动？",
            cond_probe: "客流大减",
            expect_abstain: false,
            expect_any_words: &["改进", "调整"],
            expect_min_hops: 4,
        },
        DeepCase {
            id: "高阶6(4跳正向翻转-商业红火->行动)",
            q: "隔壁小店最近生意红火销量暴涨，老板接下来会怎么行动？",
            cond_probe: "销量暴涨",
            expect_abstain: false,
            expect_any_words: &["扩大", "巩固"],
            expect_min_hops: 4,
        },
        DeepCase {
            id: "高阶7(4跳跨界同构类比-商业负面->校园)",
            q: "把小店客流大减类比学业，相当于学生遇到什么情况？",
            cond_probe: "客流大减",
            expect_abstain: false,
            expect_any_words: &["退步", "挂科"],
            expect_min_hops: 4,
        },
        DeepCase {
            id: "高阶8(4跳跨界同构类比-商业正面->校园)",
            q: "把小店销量暴涨类比学业，相当于学生遇到什么情况？",
            cond_probe: "销量暴涨",
            expect_abstain: false,
            expect_any_words: &["进步", "满分"],
            expect_min_hops: 4,
        },
        DeepCase {
            id: "高阶9(双力相反冲突中和->平静/复杂)",
            q: "小明这次考试退步了，但是老师表扬鼓励了他，他现在是什么心情？",
            cond_probe: "退步",
            expect_abstain: false,
            expect_any_words: &["平静", "复杂"],
            expect_min_hops: 2,
        },
        DeepCase {
            id: "高阶10(跨界无关冲突+虚词噪音->主动拒答)",
            q: "哎呀，小店客流大减了呢，田里的庄稼会怎么变化呀？",
            cond_probe: "客流大减",
            expect_abstain: true,
            expect_any_words: &[],
            expect_min_hops: 0,
        },
    ];

    let mut results = Vec::new();
    let mut passed = 0usize;

    for c in &cases {
        let (abstained, ans_w, t_val, hops, trace) = solve_deep_qa(c.q);
        let hippo_hits = if abstained {
            0
        } else {
            hippo.cooccurring_rooms(&[c.cond_probe, ans_w.as_str()]).len()
        };
        let ok = if c.expect_abstain {
            abstained
        } else {
            !abstained && c.expect_any_words.contains(&ans_w.as_str()) && hops >= c.expect_min_hops
        };
        if ok {
            passed += 1;
        }
        results.push(DeepQaCaseResult {
            id: c.id.to_string(),
            question: c.q.to_string(),
            abstained,
            answer_word: ans_w,
            t_value: t_val,
            hop_count: hops,
            trace,
            hippo_direct_hits: hippo_hits,
            passed: ok,
        });
    }

    if verbose {
        println!("================================================================================");
        println!("  HermitCrab 高阶「3–5 跳跨关系空间推理 + 半路翻转 + 跨界类比 + 多力合流」试炼");
        println!("================================================================================");
        println!(
            "[递归飞轮与虚词静音] Wave-1 冻结位漂移 = {} bits | 虚词房->实义房 3x3 范数 = {:.4} | 因果3x3({}条)均值 = {:.4} ({:.1}x 信噪比)\n",
            wave1_drift_bits,
            filler_mean_norm,
            carved_map.len(),
            causal_mean_norm,
            causal_mean_norm / filler_mean_norm.max(1e-4)
        );
        println!(
            "[10 道高阶多跳盲测（{}/{} 通过 | 81x81 已销毁 | 0 跳背诵全堵死）]",
            passed,
            results.len()
        );
        for r in &results {
            let st = if r.passed { "PASS" } else { "FAIL" };
            println!("  [{}] {}: 「{}」", st, r.id, r.question);
            if r.abstained {
                println!("    ├─ 作答: 主动拒答 (海马体原句直达={})", r.hippo_direct_hits);
            } else {
                println!(
                    "    ├─ 作答: 「{}」 (落点坐标 t={:+.2} | 真实跳数={}跳 | 海马体原句直达={})",
                    r.answer_word, r.t_value, r.hop_count, r.hippo_direct_hits
                );
            }
            println!("    └─ 完整跳跃轨迹: {}", r.trace);
        }
        println!(
            "\n总耗时（纯 CPU，含积木分词 + 81x81 雕刻 + 10 道 3–4 跳高阶盲测）= {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        println!("================================================================================");
    }

    Ok(DeepMultihopQaReport {
        wave1_drift_bits,
        filler_mean_norm,
        causal_mean_norm,
        carved_edge_count: carved_map.len(),
        passed,
        total: results.len(),
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_3_to_5_hop_multihop_qa_passes_all_ten_blind_challenges() {
        let rep = run_deep_multihop_qa_simulation(false).expect("deep QA arena must succeed");
        assert_eq!(rep.wave1_drift_bits, 0);
        assert!(rep.filler_mean_norm < 0.05);
        assert_eq!(rep.passed, rep.total, "all 10 high-difficulty multi-hop QA cases must pass");
        for r in &rep.results {
            assert_eq!(
                r.hippo_direct_hits, 0,
                "ZERO 0-hop memorization allowed on {}",
                r.id
            );
        }
    }
}
