//! Step 2 · Live `nli_cross_512d.hnli` Critic Behind `zh v4.10` vs `zh v5` (总结 / 阅读理解 / 写作文)
//! =================================================================================================
//! Tests the exact three core natural-language abilities the user cares about — on **zero-leakage
//! unseen prompts** — with our OWN `512D` cross-encoder semantic eye (`nli_cross_512d.hnli`) acting
//! as an automatic **reviewer / critic**:
//!   1. **总结 (Summary)**: checks `nli(passage, summary)` isn't `矛盾` (anti-hallucination) + compression!
//!   2. **阅读理解 (Reading QA)**: checks factual detail, entailment/contradiction verification, & abstain!
//!   3. **写作文 (Structured Essay)**: checks consecutive-sentence consistency `(s_k, s_{k+1})` and
//!      opening-to-closing consistency `(s_0, s_last)` with ZERO hardcoded rules!
//!
//! Run against either `zh v4.10` or `zh v5` by passing `ZH_HCR=<path>`.

use hermitcrab_rs::hippocampus_v2::nli_cross::NliVerdict;
use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;
use std::time::Instant;

fn split_sents(text: &str) -> Vec<String> {
    text.split(&['。', '！', '？', '；', '\n'][..])
        .map(|s| s.trim().to_string())
        .filter(|s| s.chars().count() >= 6)
        .collect()
}

fn generate(eng: &HermitCrabV2, prompt: &str, max_tokens: usize) -> (String, f64) {
    let t0 = Instant::now();
    let h5 = eng.hippo_512.as_ref().expect("hcb5");
    let rz = h5.realizer.as_ref().expect("realizer");
    let out = rz.generate(prompt, &h5.char_to_id, &h5.id_to_char, max_tokens, 1.08);
    (out, t0.elapsed().as_secs_f64() * 1000.0)
}

fn main() {
    let zh_path = std::env::var("ZH_HCR").unwrap_or_else(|_| {
        "checkpoints/exp_chinese_realizer_v410/chinese_realizer_512d_v410.hcr".to_string()
    });
    println!("================================================================================");
    println!("  HermitCrab V2 · 总结 / 阅读理解 / 写作文 + `nli_cross_512d` 自动审稿闭环");
    println!("  表达嘴: {}", zh_path);
    println!("================================================================================");

    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_v5_bal_reasoner/v2_formal_full.hcv2",
    )).expect("load v5_bal_reasoner");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")).expect("load hcb5");
    eng.load_realizer_hcr3(Path::new(&zh_path)).expect("load zh realizer");
    eng.load_nli_cross_512(Path::new("checkpoints/exp_nli_cross_512d/nli_cross_512d.hnli")).expect("load hnli");

    // 1. 总结 (Summarization)
    println!("\n[1. 总结 · 生成 + 语义眼审稿]");
    let sum_cases = [
        (
            "天气防汛",
            "连续三天的强降雨让城东多处低洼道路积水严重，市政部门连夜出动抽水泵车抢排，\
             截至清晨主干道已经基本恢复通行，交警仍在路口疏导早高峰车流。",
        ),
        (
            "湿地保护",
            "城郊湿地公园改造时保留了原有的芦苇荡和浅滩，为迁徙水鸟留出了栖息空间。\
             三年下来，观测到的候鸟种类从二十多种增加到四十多种，市民也多了一处亲近自然的地方。",
        ),
    ];
    for (lbl, body) in sum_cases {
        let t0 = Instant::now();
        let (out, v, sc, fell_back) = eng.summarize_with_nli_guard(body, 120).expect("guard");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ratio = (out.chars().count() as f64) / (body.chars().count().max(1) as f64);
        let verdict = if v == NliVerdict::Contradict {
            "REJECT(矛盾)"
        } else if fell_back {
            "PASS(语义眼兜底)"
        } else {
            "PASS"
        };
        println!("  [{}] {} | 压缩比={:.2} | 审稿={} [N={:+.2} E={:+.2} C={:+.2}] | {:.0}ms", verdict, lbl, ratio, v.as_zh(), sc[0], sc[1], sc[2], ms);
        println!("    输出: {}", out);
    }

    // 2. 阅读理解 (Reading Comprehension: factual + contradiction check + abstain!)
    println!("\n[2. 阅读理解 · 细节 / 矛盾判定 / 拒答 + 语义眼审稿]");
    let rc_cases = [
        (
            "细节摘答",
            "明朝科学家徐光启与利玛窦合作翻译了《几何原本》前六卷，为中国近代数学发展奠定了基础。",
            "徐光启和谁合作翻译了《几何原本》前六卷？",
        ),
        (
            "真伪判定(矛盾)",
            "明朝科学家徐光启与利玛窦合作翻译了《几何原本》前六卷，为中国近代数学发展奠定了基础。",
            "根据短文，“徐光启独立翻译了整本《几何原本》。”这个说法符合原文吗？",
        ),
        (
            "真伪判定(蕴含)",
            "城郊湿地公园保留了芦苇荡和浅滩，使观测到的候鸟种类增加到四十多种。",
            "根据短文，“湿地公园里出现了更多种类的候鸟。”这个说法符合原文吗？",
        ),
        (
            "无答案拒答",
            "明朝科学家徐光启与利玛窦合作翻译了《几何原本》前六卷。",
            "《几何原本》前六卷当时卖多少钱一本？",
        ),
    ];
    for (lbl, body, q) in rc_cases {
        let t0 = Instant::now();
        if let Some(claim) = HermitCrabV2::extract_quoted_claim(q) {
            let (v, sc, out) = eng.verify_claim_against_passage(body, &claim).expect("nli");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("  {} [语义眼直判] | {} [N={:+.2} E={:+.2} C={:+.2}] | {:.0}ms", lbl, v.as_zh(), sc[0], sc[1], sc[2], ms);
            println!("    问: {}", q);
            println!("    答: {}", out);
        } else {
            let prompt = format!("[阅读问答] 短文:{} | 问题:{}", body, q);
            let (out, ms) = generate(&eng, &prompt, 120);
            let (v, sc) = eng.score_nli_pair(body, &out).unwrap();
            println!("  {} [表达嘴] | 审稿={} [N={:+.2} E={:+.2} C={:+.2}] | {:.0}ms", lbl, v.as_zh(), sc[0], sc[1], sc[2], ms);
            println!("    问: {}", q);
            println!("    答: {}", out);
        }
    }

    // 3. 写作文 (Structured Essay Writing + Self-Contradiction Review!)
    println!("\n[3. 写作文 · 提纲成文 + 逐句自相矛盾审稿]");
    let essay_cases = [
        (
            "节能减排议论文",
            "[提纲成文] 主题:减少浪费与保护环境 | 提纲:日常生活产生大量浪费 → 节约资源能降低消耗 → 从随手关灯和少用一次性用品做起 → 共同守护清新环境",
        ),
        (
            "坚持与积累",
            "[提纲成文] 主题:坚持的力量 | 提纲:很多事情短期难见成效 → 持续积累带来质变 → 每天进步一点点 → 最终收获成长与自信",
        ),
    ];
    for (lbl, prompt) in essay_cases {
        let (out, ms) = generate(&eng, prompt, 240);
        let sents = split_sents(&out);
        let mut bad_pairs = Vec::new();
        for w in sents.windows(2) {
            let (v, sc) = eng.score_nli_pair(&w[0], &w[1]).unwrap();
            if v == NliVerdict::Contradict && sc[2] > 0.5 {
                bad_pairs.push((w[0].clone(), w[1].clone(), sc[2]));
            }
        }
        let open_close = if sents.len() >= 2 {
            let (v, sc) = eng.score_nli_pair(&sents[0], sents.last().unwrap()).unwrap();
            format!("{} [E={:+.2} C={:+.2}]", v.as_zh(), sc[1], sc[2])
        } else {
            "-".to_string()
        };
        println!(
            "  {} | 句数={} | 连续矛盾对={} | 首尾呼应={} | {:.0}ms",
            lbl, sents.len(), bad_pairs.len(), open_close, ms
        );
        println!("    作文: {}", out);
        for (a, b, c) in bad_pairs {
            println!("    [审稿预警 C={:+.2}] 「{}」 ↔ 「{}」", c, a, b);
        }
    }

    println!("\n  全器官 0-bit 完整性: {:?}", eng.audit_0bit_integrity());
    println!("================================================================================");
}
