//! Isolated Zero-Training Probe · Dual-Mouth Gap-Driven Closed-Loop Essay Orchestration
//! =======================================================================================
//! Verifies the full multi-organ protocol WITHOUT touching frozen weights:
//!   1. **Reasoning Layer** plans & checks `ChainBreak` / `MissingBeat` / `UnsupportedClaim` / `Contradiction`
//!   2. **Short-Answer Mouth** (`h5.realizer`, `zh v4.10`) distills long raw beats & fills gaps
//!   3. **Writing Mouth** (`writing_realizer`, optional `WRITER_HCR=...`, else fallback to `h5.realizer`)
//!      drafts 3 deterministic guarded candidates from the distilled outline
//!   4. **Semantic Eye** (`nli_cross_512d.hnli`) hard-gates contradictions & triggers targeted repair!

use hermitcrab_rs::v2::{EssayGapKind, HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;

fn format_gap(g: &EssayGapKind) -> String {
    match g {
        EssayGapKind::ChainBreak { from_beat, to_beat } => {
            format!("断链 ChainBreak: 「{}」 ⇢ 「{}」", from_beat, to_beat)
        }
        EssayGapKind::MissingBeat { beat_index, beat, anchors } => {
            format!("漏节点 MissingBeat[{}]: 「{}」 (锚={:?})", beat_index, beat, anchors)
        }
        EssayGapKind::UnsupportedClaim { sentence, nli_scores } => {
            format!(
                "无依据 UnsupportedClaim [N={:+.2} E={:+.2} C={:+.2}]: 「{}」",
                nli_scores[0], nli_scores[1], nli_scores[2], sentence
            )
        }
        EssayGapKind::Contradiction { sentence, conflict_with, nli_scores } => {
            format!(
                "矛盾 Contradiction [N={:+.2} E={:+.2} C={:+.2}]: 「{}」 ↔ 「{}」",
                nli_scores[0], nli_scores[1], nli_scores[2], sentence, conflict_with
            )
        }
    }
}

fn main() {
    let short_path = std::env::var("SHORT_HCR").unwrap_or_else(|_| {
        "checkpoints/exp_chinese_realizer_v410/chinese_realizer_512d_v410.hcr".to_string()
    });
    let writer_path = std::env::var("WRITER_HCR").ok();

    println!("================================================================================");
    println!("  HermitCrab V2 · 双嘴协同 + 四类缺口检测 + 语义眼硬门控闭环验证");
    println!("  短答嘴: {}", short_path);
    println!(
        "  写作嘴: {}",
        writer_path.as_deref().unwrap_or("(未挂载，回退至短答嘴做双角协议验证)")
    );
    println!("================================================================================");

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_v5_bal_reasoner/v2_formal_full.hcv2",
    ))
    .expect("load v5_bal_reasoner");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");
    eng.load_realizer_hcr3(Path::new(&short_path))
        .expect("load short realizer");
    eng.load_nli_cross_512(Path::new("checkpoints/exp_nli_cross_512d/nli_cross_512d.hnli"))
        .expect("load hnli");
    if let Some(ref wp) = writer_path {
        eng.load_writing_realizer_hcr3(Path::new(wp))
            .expect("load writer realizer");
    }

    let cases: Vec<(&str, &str, Vec<String>)> = vec![
        (
            "正常有序提纲·节能减排",
            "减少浪费与保护环境",
            vec![
                "日常生活产生大量浪费".to_string(),
                "节约资源能降低环境消耗".to_string(),
                "从随手关灯和少用一次性用品做起".to_string(),
                "共同守护清新环境".to_string(),
            ],
        ),
        (
            "长原始材料蒸馏·防汛报道",
            "防汛抢排",
            vec![
                "连续三天的强降雨让城东多处低洼道路积水严重，市政部门连夜出动抽水泵车抢排，截至清晨主干道已经基本恢复通行。".to_string(),
                "交警清晨仍在路口疏导早高峰车流，保障市民出行安全。".to_string(),
            ],
        ),
        (
            "跳跃断链提纲·曹仁弃城",
            "曹仁南郡决策",
            vec![
                "曹仁宣称南郡乃要害之地宁死不弃城".to_string(),
                "曹仁估量固守待援也无救兵可盼".to_string(),
                "曹仁最终决定弃城撤退".to_string(),
            ],
        ),
    ];

    for (lbl, theme, beats) in cases {
        let tr = eng.compose_essay_dual_mouth(theme, &beats);
        println!("\n[案例] {} | 主题: {}", lbl, tr.theme);
        println!("  审稿: {}", tr.audit_note);
        println!("  短答嘴原子事实 ({} 条):", tr.short_mouth_facts.len());
        for f in &tr.short_mouth_facts {
            println!("    - {}", f);
        }
        if tr.gaps_found.is_empty() {
            println!("  缺口检测: 无");
        } else {
            println!("  缺口检测 ({} 项):", tr.gaps_found.len());
            for g in &tr.gaps_found {
                println!("    * {}", format_gap(g));
            }
        }
        println!("  终稿 ({}): {}", tr.writer_used, tr.draft);
    }

    println!("\n  全器官 0-bit 完整性: {:?}", eng.audit_0bit_integrity());
    println!("================================================================================");
}
