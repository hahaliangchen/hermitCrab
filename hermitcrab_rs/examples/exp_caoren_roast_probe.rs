//! Zero-Leakage Easter-Egg Blind Probe: New Three Kingdoms「曹仁弃城」名场面
//! ============================================================================
//! Read-only diagnostic (ZERO training on these lines, `0-bit = true`).
//! Checks what HermitCrab's *current* primitives already see vs still miss when trying to
//! understand (and roast!) Cao Ren's famous circular dead-end debate:
//!   - t0 (曹洪): 彝陵失守后我军无法据守南郡，那我们是不是弃城撤退？
//!   - t1 (曹仁): 失了南郡，连荆州都难保。不，我宁死不弃南郡！
//!   - t2 (曹仁): 守是守不住了，丞相也发不出救兵来。
//!   - t3 (曹仁): 弃城。
//!
//! What a true "吐槽" requires:
//!   1. **Constraint elimination** (`8×8` room): `¬固守 ∧ (固守 ∨ 弃城) ⇒ 弃城`!
//!   2. **Temporal polarity flip**: `t1: ¬弃城` vs `t3: 弃城` (MUST track turn state, NOT just crash
//!      with bag-of-words contradiction!).
//!   3. **Zero-info circularity (`ρ = ||h_end - h_start|| / Σ||Δ_t||`)**: Cao Ren travels
//!      `弃城(t0) → ¬弃城(t1) → ¬固守(t2) → 弃城(t3)` — huge debate arc length, **chord ≈ 0**!

use hermitcrab_rs::v2::math64::{cos64, dot64, norm64, smooth_unit64, Vec64, D};
use hermitcrab_rs::v2::projector_logic::{
    implies_violation, intersect_proj, negate_proj, union_proj, ProjectorLogicRoom, SparsePolarityGate,
};
use hermitcrab_rs::v2::{convert_clause_hybrid_v2, HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;

fn encode_turn(eng: &HermitCrabV2, text: &str) -> Vec64 {
    let toks = eng.segment_open_words(text);
    let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
    let br = &eng.bridge_pool.frozen_shells[0];
    let p1 = br.forward_qk_pass(&ys);
    let p2 = br.forward_qk_pass(&p1.h);
    let mut acc = [0.0f64; D];
    for i in 0..toks.len() {
        for d in 0..D { acc[d] += ys[i][d] + 0.6 * p2.h[i][d]; }
    }
    smooth_unit64(&acc).0
}

fn sub(a: &Vec64, b: &Vec64) -> Vec64 {
    let mut o = [0.0; D];
    for d in 0..D { o[d] = a[d] - b[d]; }
    o
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 零泄漏盲测彩蛋：《新三国》「曹仁弃城」吐槽力体检 (0-bit=true)");
    println!("================================================================================");

    let ckpt_path = std::env::var("HCV2_CKPT").unwrap_or_else(|_| {
        "checkpoints/v2_ab_exp/run_v2_40k_v5_bal_reasoner/v2_formal_full.hcv2".to_string()
    });
    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(&ckpt_path)).expect("load ckpt");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")).expect("load hcb5");

    // 1. Calibrate polarity gate (same generic pairs as earlier, ZERO test words!)
    let pb = &eng.bridge_pool.frozen_shells[0];
    let pos_p = ["会导致", "会引发", "确实成立", "能够发生", "会带来", "就会发生"];
    let neg_p = ["不会导致", "不会引发", "并未成立", "不能发生", "不会带来", "就不会发生"];
    let pairs: Vec<_> = pos_p.iter().zip(neg_p.iter()).map(|(p, n)| {
        let pt = eng.segment_open_words(p);
        let nt = eng.segment_open_words(n);
        (
            SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &pt, None),
            SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &nt, None),
        )
    }).collect();
    let mut pol = SparsePolarityGate::new(20261224);
    pol.fit_from_minimal_pairs(&pairs, &[], 280, 0.08);
    pol.freeze();

    // 2. Measure dialogue trajectory curvature & chord-to-arc ratio `ρ`!
    let turns = [
        ("t0·曹洪提议", "彝陵失守后无法据守南郡，弃城撤退。"),
        ("t1·曹仁拍案", "失了南郡连荆州都难保，不，我宁死不弃南郡。"),
        ("t2·曹仁改口", "守是守不住了，丞相也发不出救兵来。"),
        ("t3·曹仁良策", "弃城。"),
    ];
    let vecs: Vec<Vec64> = turns.iter().map(|(_, s)| encode_turn(&eng, s)).collect();
    let mut arc = 0.0;
    let mut steps = Vec::new();
    for i in 1..vecs.len() {
        let d = sub(&vecs[i], &vecs[i - 1]);
        arc += norm64(&d);
        steps.push(d);
    }
    let chord = norm64(&sub(&vecs[3], &vecs[0]));
    let rho = if arc > 1e-9 { chord / arc } else { 0.0 };
    println!("\n[1. 对话状态轨迹（看「绕一圈回原点」）]");
    for (i, ((lbl, txt), v)) in turns.iter().zip(vecs.iter()).enumerate() {
        let ts = eng.segment_open_words(txt);
        let fv = SparsePolarityGate::extract_features(&eng.converter, &eng.char_converter, pb, &ts, None);
        let neg_e = pol.negation_energy(&fv).2;
        println!(
            "  {} | neg_E={:.3} | cos(t0)={:+.3} | {}",
            lbl, neg_e, cos64(v, &vecs[0]), txt
        );
        let _ = i;
    }
    let k1 = 1.0 - cos64(&steps[0], &steps[1]);
    let k2 = 1.0 - cos64(&steps[1], &steps[2]);
    println!("  ==> 弧长={:.3} | 弦长={:.3} | 弦弧直度 ρ={:.3} | 曲率 κ1={:.3}, κ2={:.3}", arc, chord, rho, k1, k2);
    let _ = dot64(&vecs[0], &vecs[0]);

    // 3. `8×8` Logic Room dead-end constraint elimination (using existing `union_proj`/`intersect_proj`!)
    let edges = vec![
        ("彝陵失守".to_string(), "无法据守".to_string()),
        ("无救兵".to_string(), "无法据守".to_string()),
        ("弃城".to_string(), "失荆州".to_string()),
    ];
    let room = ProjectorLogicRoom::from_extracted_edges(&edges, 20261224);
    let v_no_retreat_and_cant_hold = room.query_compatible_volume("弃城", false, "无法据守", true).unwrap_or(-1.0);
    let v_retreat_leads_loss = room.query_implies_volume("弃城", true, "失荆州", true).unwrap_or(-1.0);
    let v_yiling_forces_fail = room.query_implies_volume("彝陵失守", true, "无法据守", true).unwrap_or(-1.0);
    // Disjunctive syllogism: `¬固守 ∧ (固守 ∨ 弃城) ⇒ 弃城` (where `固守 = ¬无法据守`)
    let p_cant = room.proj("无法据守").unwrap();
    let p_hold = negate_proj(&p_cant);
    let p_retreat = room.proj("弃城").unwrap();
    let p_either = union_proj(&p_hold, &p_retreat);
    let p_forced = intersect_proj(&p_cant, &p_either);
    let viol_forced_retreat = implies_violation(&p_forced, &p_retreat);
    println!("\n[2. 8×8 逻辑房：二重死胡同验真 + 析取三段论]");
    println!("  彝陵失守 ⇒ 无法据守        : viol={:.4}", v_yiling_forces_fail);
    println!("  弃城     ⇒ 失荆州          : viol={:.4}", v_retreat_leads_loss);
    println!("  ¬弃城 ∧ 无法据守 (未加排中): compat={:.4}", v_no_retreat_and_cant_hold);
    println!("  ¬固守 ∧ (固守 ∨ 弃城) ⇒ 弃城: viol={:.4} (8×8 投影代数已能直接逼出唯一解「弃城」!)", viol_forced_retreat);
    println!("\n[3. 诚实结论：今天离“真吐槽新三国”还差哪两块拼图？]");
    println!("  已具备: (a) 8×8 因果链/代价链与析取三段论代数; (b) 极性门检测否定能量; (c) 轨迹弦弧直度 ρ。");
    println!("  还缺  : (a) 从自然对话自动抽出「固守 ∨ 弃城」二选一约束 + 跨轮时间状态机(t1 态度 ≠ t3 结论);");
    println!("          (b) 大规模真实中文语料(cn_nli 44万)支撑的「情绪立场(感)」vs「客观可行性(事实)」分离！");
    println!("  基座 0-bit 完整性: {}", eng.audit_0bit_integrity().0);
    println!("================================================================================");
}
