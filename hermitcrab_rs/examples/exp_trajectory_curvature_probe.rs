//! Representation Trajectory Curvature Probe ("直线 vs 曲线：偷懒坍缩 vs 真捷径自然压缩")
//! =========================================================================================
//! Directly measures the user's geometric diagnostic criterion on HermitCrab's REAL frozen
//! weights (`v4_1b_reasoner` + `ab_deep_v3` `GL(8)` + `8×8` `ProjectorLogicRoom`, `0-bit = true`):
//!
//! For any trajectory `h_0 -> h_1 -> ... -> h_K`:
//!   - **Stepwise curvature** `κ_t = 1 - cos(Δ_t, Δ_{t+1})` where `Δ_t = h_t - h_{t-1}`
//!     - `κ ≈ 0` -> straight line (either lazy collapse OR true 1-step algebraic shortcut!)
//!     - `κ > 0` -> genuine curve (each hop transforms into a new relational subspace!)
//!   - **Chord-to-arc straightness** `ρ = ‖h_K - h_0‖ / Σ ‖h_t - h_{t-1}‖` (`ρ = 1.0` = dead straight!)
//!   - **Distinguishing Lazy Collapse vs True Shortcut (Natural Compression)**:
//!     Only a straight path that ALSO survives **counterfactual / alternative-cause / masking**
//!     verification counts as a high-value **true shortcut**; otherwise it is lazy collapse!

use hermitcrab_rs::v2::hierarchical_folding::CompactGl8AnalogyHead;
use hermitcrab_rs::v2::math64::{
    bridge64_to_gl8, cos64, mat8_identity, mat8_inv, mat8_mul, mat8_to_vec64, smooth_unit64, D, S,
};
use hermitcrab_rs::v2::projector_logic::ProjectorLogicRoom;
use hermitcrab_rs::v2::{convert_clause_hybrid_v2, HermitCrabV2, Hippocampus, V2FormalCheckpoint};
use std::path::Path;

fn l2(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

fn vec_sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
}

fn cos_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let den = (na * nb).sqrt();
    if den > 1e-12 { dot / den } else { 0.0 }
}

/// Returns `(mean_curvature_kappa, straightness_rho, total_arc_len)`.
fn trajectory_metrics(pts: &[Vec<f64>]) -> (f64, f64, f64) {
    if pts.len() < 2 {
        return (0.0, 1.0, 0.0);
    }
    let mut deltas = Vec::new();
    let mut arc = 0.0;
    for i in 1..pts.len() {
        let d = vec_sub(&pts[i], &pts[i - 1]);
        arc += l2(&pts[i], &pts[i - 1]);
        deltas.push(d);
    }
    let chord = l2(&pts[pts.len() - 1], &pts[0]);
    let rho = if arc > 1e-12 { chord / arc } else { 1.0 };
    if deltas.len() < 2 {
        return (0.0, rho, arc);
    }
    let mut k_sum = 0.0;
    for i in 1..deltas.len() {
        k_sum += 1.0 - cos_slice(&deltas[i - 1], &deltas[i]);
    }
    (k_sum / ((deltas.len() - 1) as f64), rho, arc)
}

fn classify(kappa: f64, rho: f64) -> &'static str {
    if rho > 0.96 || kappa < 0.08 {
        "直线! (警惕偷懒坍缩，或待验是否为一步真捷径)"
    } else if kappa < 0.35 {
        "缓曲线 (轻微转向)"
    } else {
        "明显曲线 (每步实质性关系变换!)"
    }
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 表征轨迹曲率探针（直线 vs 曲线：偷懒坍缩 vs 真捷径自然压缩）");
    println!("  ZERO 改权重 · 100% 只读实测 (`0-bit = true`)");
    println!("================================================================================");

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_v4_1b_reasoner/v2_formal_full.hcv2",
    ))
    .expect("load v4_1b_reasoner");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");
    let gl8 = CompactGl8AnalogyHead::load_from_json(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_v4_1b_gl8_qdir/gl8_analogy_head.json",
    ))
    .expect("load gl8");

    // -------------------------------------------------------------------------
    // 1. `BridgeQK64` multi-pass trajectory (`ys -> p1 -> p2 -> p3`)
    // -------------------------------------------------------------------------
    println!("\n[1 · BridgeQK64 层间轨迹（ys → p1.h → p2.h → p3.h，4 点 3 步）]");
    let br = &eng.bridge_pool.frozen_shells[0];
    let b_cases = [
        ("因果链(金融)", "企业虚增收入会引发财务造假，财务造假会导致审计爆雷。"),
        ("历史(刘邦)", "功高震主会引发帝王猜忌，帝王猜忌会导致功臣被杀。"),
        ("历史(李世民)", "战功赫赫会引发皇帝重视，皇帝重视不会导致将领被诛。"),
        ("背景(遮因果)", "蓝晶受热和赤雾摆在同一个房间里，展厅里陈列着赤雾。"),
    ];
    for (lbl, txt) in b_cases {
        let toks = eng.segment_open_words(txt);
        let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
        let p1 = br.forward_qk_pass(&ys);
        let p2 = br.forward_qk_pass(&p1.h);
        let p3 = br.forward_qk_pass(&p2.h);
        // Project via w_br on the last/salient relational state (zero cross-token averaging dilution: max-norm token!)
        let pick_salient = |hs: &[[f64; D]]| -> Vec<f64> {
            let mut best = [0.0f64; D];
            let mut best_n = -1.0;
            for h in hs {
                let mut raw = [0.0f64; D];
                for r in 0..D {
                    let mut acc = 0.0;
                    for c in 0..D { acc += br.w_br[r][c] * h[c]; }
                    raw[r] = acc;
                }
                let u = smooth_unit64(&raw).0;
                let n = h.iter().map(|x| x * x).sum::<f64>();
                if n > best_n {
                    best_n = n;
                    best = u;
                }
            }
            best.to_vec()
        };
        let pts = vec![
            pick_salient(&ys),
            pick_salient(&p1.h),
            pick_salient(&p2.h),
            pick_salient(&p3.h),
        ];
        let (k, r, arc) = trajectory_metrics(&pts);
        println!("  • {:14} | κ={:.4} | ρ={:.4} | arc={:.3} | {}", lbl, k, r, arc, classify(k, r));
    }

    // -------------------------------------------------------------------------
    // 2. `GL(8)` Non-Commutative Composition Trajectory (`I_8 → M_1 → M_2·M_1 → ...`)
    // -------------------------------------------------------------------------
    println!("\n[2 · GL(8) 多分句算子轨迹（I_8 → M_1 → M_2·M_1 → M_3·M_2·M_1）]");
    let gl8_traj = |text: &str| -> (f64, f64, f64, usize) {
        let mut prod = mat8_identity();
        let mut pts = vec![mat8_to_vec64(&prod).to_vec()];
        let clauses = Hippocampus::split_natural_clauses(text);
        let nc = clauses.len();
        for (ci, rc) in clauses.iter().enumerate() {
            let ts = eng.segment_open_words(rc);
            if ts.len() < 2 { continue; }
            let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &ts);
            let p1 = br.forward_qk_pass(&ys);
            let p2 = br.forward_qk_pass(&p1.h);
            let slot = if ci + 1 == nc { 1 } else { 0 };
            let mut qu = [0.0f64; D];
            qu.copy_from_slice(&gl8.q_role[slot][..D]);
            let mut acc = [0.0f64; D];
            let mut ws = 0.0;
            for t in 0..ys.len() {
                let mut py = [0.0f64; D];
                for r in 0..D {
                    let mut s = 0.0;
                    for c in 0..D { s += gl8.w_pol[r][c] * ys[t][c]; }
                    py[r] = s;
                }
                let mut ft = [0.0f64; D];
                let mut vl = [0.0f64; D];
                for d in 0..D {
                    ft[d] = p2.h[t][d] + 0.5 * py[d];
                    vl[d] = p2.h[t][d] + py[d];
                }
                let mut kr = [0.0f64; D];
                for r in 0..D {
                    let mut s = 0.0;
                    for c in 0..D { s += gl8.w_k_shared[r][c] * ft[c]; }
                    kr[r] = s;
                }
                let ku = smooth_unit64(&kr).0;
                let z: f64 = (0..D).map(|d| qu[d] * ku[d]).sum::<f64>() - gl8.tau;
                let w = if z > 0.0 { z * z } else { 0.0 };
                if w > 0.0 {
                    ws += w;
                    for d in 0..D { acc[d] += w * vl[d]; }
                }
            }
            let focus = if ws < 1e-8 {
                let mut f = [0.0f64; D];
                for t in 0..ys.len() {
                    for d in 0..D { f[d] += p2.h[t][d] / (ys.len() as f64); }
                }
                f
            } else {
                let mut f = [0.0f64; D];
                for d in 0..D { f[d] = acc[d] / (ws + 1e-6); }
                f
            };
            let mut r_raw = [0.0f64; D];
            for r in 0..D {
                let mut s = gl8.r_slot_bias[slot][r];
                for c in 0..D { s += gl8.w_cl_shared[r][c] * focus[c]; }
                r_raw[r] = s;
            }
            let r_u = smooth_unit64(&r_raw).0;
            let m = hermitcrab_rs::v2::math64::bridge64_to_gl8(&r_u, gl8.alpha);
            prod = mat8_mul(&m, &prod);
            pts.push(mat8_to_vec64(&prod).to_vec());
        }
        let (k, r, a) = trajectory_metrics(&pts);
        (k, r, a, pts.len() - 1)
    };
    let g_cases = [
        ("3分句·因果演进", "企业虚增收入引发财务造假，财务造假导致审计爆雷，最终股价崩盘。"),
        ("3分句·背叛反转", "船长委任大副保管航海图，大副独自掌舵，竟偷走罗盘逃离。"),
        ("3分句·中性流水", "船长坐在驾驶室核对海图，大副站在甲板边，海面风平浪静。"),
    ];
    for (lbl, txt) in g_cases {
        let (k, r, a, st) = gl8_traj(txt);
        println!("  • {:14} ({}步) | κ={:.4} | ρ={:.4} | arc={:.3} | {}", lbl, st, k, r, a, classify(k, r));
    }

    // -------------------------------------------------------------------------
    // 3. Controlled Reference: Lazy Collapse vs True Reversible Shortcut!
    // -------------------------------------------------------------------------
    println!("\n[3 · 对照锚点：假直线（偷懒重复） vs 真捷径（可逆自然压缩）]");
    // 3a. Lazy linear drift: identical small shift along the exact same direction 3 times
    let base = vec![1.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let lazy_pts = vec![
        base.clone(),
        vec![1.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let (kl, rl, al) = trajectory_metrics(&lazy_pts);
    println!("  • 假直线(同向平移) | κ={:.4} | ρ={:.4} | arc={:.3} | {}", kl, rl, al, classify(kl, rl));

    // 3b. `T⁻¹(T(x)) = x` true algebraic roundtrip (curved outward then canceled back -> ρ=0.000!)
    let mut ru = [0.0f64; D];
    ru[0] = 0.7; ru[1] = 0.5; ru[2] = -0.3; ru[3] = 0.4;
    let ru = smooth_unit64(&ru).0;
    let m1 = bridge64_to_gl8(&ru, 0.55);
    let m1_inv = mat8_inv(&m1).unwrap();
    let p0 = mat8_identity();
    let p1 = m1;
    let p2 = mat8_mul(&m1_inv, &p1);
    let rt_pts = vec![mat8_to_vec64(&p0).to_vec(), mat8_to_vec64(&p1).to_vec(), mat8_to_vec64(&p2).to_vec()];
    let (kr, rr, ar) = trajectory_metrics(&rt_pts);
    println!("  • T⁻¹∘T 可逆抵消   | κ={:.4} | ρ={:.4} | arc={:.3} | 真捷径可塌缩为 I_8 (零误差!)", kr, rr, ar);

    // 3c. 8×8 projector room: compare `from_explicit_graph` (disjoint=&[]) vs `from_extracted_edges`!
    let concepts = ["蓝晶受热", "赤雾", "铁桥软化", "地脉震动"];
    let edges = [(0, 1), (1, 2), (3, 2)];
    let room_raw = ProjectorLogicRoom::from_explicit_graph(&concepts, &edges, &[], 20261224, 400);
    let v_short = room_raw.query_implies_volume("蓝晶受热", true, "铁桥软化", true).unwrap();
    let v_cp = room_raw.query_implies_volume("铁桥软化", false, "蓝晶受热", false).unwrap();
    let v_rev = room_raw.query_implies_volume("铁桥软化", true, "蓝晶受热", true).unwrap();
    let ce_raw = room_raw.find_counterexamples("铁桥软化", "蓝晶受热");
    let ov_raw = room_raw.query_compatible_volume("地脉震动", true, "蓝晶受热", true).unwrap();

    let room_ext = ProjectorLogicRoom::from_extracted_edges(
        &[
            ("蓝晶受热".to_string(), "赤雾".to_string()),
            ("赤雾".to_string(), "铁桥软化".to_string()),
            ("地脉震动".to_string(), "铁桥软化".to_string()),
        ],
        20261224,
    );
    let ce_ext = room_ext.find_counterexamples("铁桥软化", "蓝晶受热");
    let ov_ext = room_ext.query_compatible_volume("地脉震动", true, "蓝晶受热", true).unwrap();
    println!(
        "  • 8×8 跨跳真捷径   | 省掉「赤雾」后: 正推viol={:.4} | 逆否viol={:.4} | 倒推viol={:.4}",
        v_short, v_cp, v_rev
    );
    println!(
        "    - from_explicit_graph(disjoint=&[]) : ov(地脉震动,蓝晶受热)={:.4} (<0.08?) | 反例={:?}",
        ov_raw, ce_raw.iter().map(|x| &x.0).collect::<Vec<_>>()
    );
    println!(
        "    - from_extracted_edges(自带排斥项)  : ov(地脉震动,蓝晶受热)={:.4} (<0.08?) | 反例={:?}",
        ov_ext, ce_ext.iter().map(|x| &x.0).collect::<Vec<_>>()
    );
    let _ = cos64;
    let _ = S;
    println!("\n  基座 0-bit 完整性: {}", eng.audit_0bit_integrity().0);
    println!("================================================================================");
}
