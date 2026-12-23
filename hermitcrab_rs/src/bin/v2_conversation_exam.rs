//! HermitCrab Option A · 19-Turn Everyday Natural Conversation Blind Exam (`v2_conversation_exam`)
//! ===============================================================================================
//! Pure-CPU, ZERO-slash-command, ZERO-cheating blind evaluation of HermitCrab V2's complete
//! everyday conversational loop across 5 pillars:
//!   1. Greeting, Honest Capability Intro, Automatic Declarative Self-Intro Intake, Pronoun Anaphora & Hard Abstention
//!   2. Multi-Sentence Narrative Intake, Detail QA, Zero-Overlap Pronoun Follow-Up & Active-Passage Summary
//!   3. Multi-Turn Interactive Math (Initial Solve -> What-If Quantity Edit -> Chained Arithmetic -> Price-Hike Comparison)
//!   4. Pre-Encoded `.hrag` Everyday Commonsense & Science QA + Nonsense Abstention
//!   5. Inline Natural-Language Causal Rule Intake (NO `/learn`) -> Zero-Shot Contrapositive & Fallacy Counterexample Rebuttal
//!   + Final Hard Assertion: ALL frozen organs strictly `0-bit == true`!

use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;
use std::time::Instant;

struct TurnCheck {
    pillar: &'static str,
    input: &'static str,
    check_desc: &'static str,
    verify: fn(&str, &str) -> bool,
}

fn main() {
    let builder = std::thread::Builder::new()
        .name("v2-conv-exam".to_string())
        .stack_size(32 * 1024 * 1024);
    builder
        .spawn(run_exam)
        .expect("spawn exam thread")
        .join()
        .expect("exam thread panicked");
}

fn run_exam() {
    let t_boot = Instant::now();
    let ckpt_p = Path::new("checkpoints/v2_ab_exp/run_v2_40k_deep_reasoner/v2_formal_full.hcv2");
    let hippo_p = Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb");
    let realizer_p = Path::new("checkpoints/exp_chinese_realizer_v46/chinese_realizer_512d_v46.hcr");
    let math_p = Path::new("checkpoints/exp_math_hippocampus_v2/math_hippo_512d_v1.hcr");
    let math_kb_p = Path::new("checkpoints/math_hippocampus_corpus/math_knowledge_bank.jsonl");
    let rag_p = Path::new("checkpoints/commonsense_rag/commonsense_512d.hrag");

    let ckpt = V2FormalCheckpoint::load_from_file(ckpt_p)
        .unwrap_or_else(|e| panic!("load HCV2 failed: {}", e));
    let mut engine = HermitCrabV2::from_checkpoint(ckpt);
    engine.load_hippo_512(hippo_p).expect("load HCB5 failed");
    engine
        .load_realizer_hcr3(realizer_p)
        .expect("load v4.6 realizer failed");
    let math_kb_cnt = engine
        .load_math_hippo_hcr3(math_p, Some(math_kb_p))
        .expect("load Math Hippocampus #2 failed");
    let t_rag = Instant::now();
    let (rag_added, rag_tot) = engine
        .load_rag_knowledge_file(rag_p, 10000)
        .expect("load commonsense_512d.hrag failed");
    let rag_ms = t_rag.elapsed().as_millis();

    let (ok0, ok_n0, tot_n0) = engine.audit_0bit_integrity();
    println!("================================================================================");
    println!("  HermitCrab Option A · 19 轮日常自然对话盲考（纯 CPU · 零斜杠命令 · 零作弊）");
    println!("================================================================================");
    println!(
        "  冷启耗时: {:.2}s | 预编码常识库(.hrag)加载: {}ms ({}条/总{}条) | 数学教材={}条 | 初始0-bit={}/{} ({})",
        t_boot.elapsed().as_secs_f64(),
        rag_ms,
        rag_added,
        rag_tot,
        math_kb_cnt,
        ok_n0,
        tot_n0,
        ok0
    );
    assert!(ok0, "Initial 0-bit integrity audit failed!");

    let cases: Vec<TurnCheck> = vec![
        // --- Pillar 1: Social Intro, Self-Intro Declarative Memory, Anaphora & Hard Abstention ---
        TurnCheck {
            pillar: "P1·问候自述",
            input: "你好，介绍一下你自己，你能做什么？",
            check_desc: "诚实自述寄居蟹身份与能力",
            verify: |_, r| r.contains("寄居蟹") && (r.contains("推理") || r.contains("逻辑")) && r.contains("数学"),
        },
        TurnCheck {
            pillar: "P1·免命令录入",
            input: "我叫陈明，在苏州做芯片设计，家里养了一只叫团子的橘猫。",
            check_desc: "无/learn自动识别陈述句并零遗忘录入",
            verify: |tag, r| tag.contains("在线自动学习") && r.contains("记住"),
        },
        TurnCheck {
            pillar: "P1·人设细节召回",
            input: "我叫什么名字，在哪里做什么工作？",
            check_desc: "准确摘答陈明+苏州+芯片设计",
            verify: |_, r| r.contains("陈明") && r.contains("苏州") && r.contains("芯片设计"),
        },
        TurnCheck {
            pillar: "P1·多轮代词指代",
            input: "它是什么颜色的？",
            check_desc: "将「它」消解至团子橘猫并答出橘色/橘猫",
            verify: |_, r| r.contains('橘'),
        },
        TurnCheck {
            pillar: "P1·同实体硬拒答",
            input: "我今年多少岁？",
            check_desc: "原文未提年龄，必须诚实拒答不编造",
            verify: |tag, r| {
                tag.contains("拒答")
                    || r.contains("没有提到")
                    || r.contains("未提及")
                    || r.contains("没有说明")
                    || r.contains("拒答")
                    || r.contains("没有查到")
            },
        },
        // --- Pillar 2: Multi-Sentence Narrative Intake, Detail QA, Zero-Overlap Pronoun & Summary ---
        TurnCheck {
            pillar: "P2·长叙事自动录入",
            input: "昨天傍晚下雨时，赵叔在村口的老槐树下捡到一只受伤的小刺猬。他先用毛巾把小刺猬擦干，又拿温牛奶喂了它。等雨停后，赵叔把小刺猬放回了后山的灌木丛里。",
            check_desc: "自动录入三句连续故事",
            verify: |tag, r| tag.contains("在线自动学习") && r.contains("记住"),
        },
        TurnCheck {
            pillar: "P2·叙事细节摘答",
            input: "赵叔是在哪里捡到小刺猬的？",
            check_desc: "准确答出村口老槐树下",
            verify: |_, r| r.contains("老槐树") || r.contains("村口"),
        },
        TurnCheck {
            pillar: "P2·零重叠指代追问",
            input: "他后来把它怎么样了？",
            check_desc: "零实体重叠消解「他/它」并答出放回后山灌木丛",
            verify: |_, r| r.contains("放回") && r.contains("灌木丛"),
        },
        TurnCheck {
            pillar: "P2·活跃段落概括",
            input: "用一句话总结刚才那段事。",
            check_desc: "承接刚才那段事并用一句话准确概括",
            verify: |_, r| r.contains("赵叔") && r.contains("小刺猬"),
        },
        // --- Pillar 3: Multi-Turn Interactive Math (Solve -> What-If Edit -> Chained Op -> Price Hike) ---
        TurnCheck {
            pillar: "P3·多轮数学首题",
            input: "小周带了150元去集市，买了4块手工皂，每块27元，还剩多少元？",
            check_desc: "4×27=108, 150-108=42 且实体手工皂0窜改",
            verify: |_, r| r.contains("108") && r.contains("42") && r.contains("手工皂") && !r.contains("手枪"),
        },
        TurnCheck {
            pillar: "P3·改参追问(买5块)",
            input: "那如果改成买 5 块呢？",
            check_desc: "改写数量5块并重算: 5×27=135, 150-135=15 且实体手工皂0窜改",
            verify: |_, r| r.contains("135") && r.contains("15") && r.contains("手工皂") && !r.contains("手枪"),
        },
        TurnCheck {
            pillar: "P3·承接上轮连算",
            input: "把刚才剩下的钱再乘以 4 是多少？",
            check_desc: "承接15元做精确乘法: 15×4=60",
            verify: |_, r| r.contains("15") && r.contains("60"),
        },
        TurnCheck {
            pillar: "P3·涨价改参判够不够",
            input: "如果每块涨到 40 块，买 4 块够不够？",
            check_desc: "改写单价40元并重算: 4×40=160>150, 不够差10元 且实体手工皂0窜改",
            verify: |_, r| r.contains("160") && r.contains("不够") && r.contains("10") && r.contains("手工皂") && !r.contains("手路"),
        },
        // --- Pillar 4: Pre-Encoded `.hrag` Everyday Commonsense & Science + Nonsense Abstention ---
        TurnCheck {
            pillar: "P4·物理常识(声光)",
            input: "为什么打雷时总是先看到闪电后听到雷声？",
            check_desc: "从.hrag准确解释光速远快于声速",
            verify: |_, r| (r.contains("光") && r.contains("声音")) || r.contains("30万") || r.contains("340"),
        },
        TurnCheck {
            pillar: "P4·生物常识(光合)",
            input: "绿色植物的光合作用是怎么回事？",
            check_desc: "从.hrag准确解释叶绿体/二氧化碳/水/氧气",
            verify: |_, r| r.contains("二氧化碳") && r.contains("氧气"),
        },
        TurnCheck {
            pillar: "P4·荒谬未知拒答",
            input: "火星地铁的票价是多少？",
            check_desc: "常识库无此荒谬事实，必须诚实拒答∅",
            verify: |tag, r| {
                tag.contains("拒答")
                    || r.contains("没有")
                    || r.contains("拒答")
                    || r.contains("未提及")
                    || r.contains("无法")
            },
        },
        // --- Pillar 5: Inline Natural-Language Causal Rule Learning (NO /learn) + Formal Logic Debate ---
        TurnCheck {
            pillar: "P5·自然话建逻辑房",
            input: "如果紫晶受潮，就会释放寒气。释放寒气会导致木门结霜。此外，室外冷风也会导致木门结霜。",
            check_desc: "免/learn自动抽因果并冻结新建8×8逻辑房",
            verify: |tag, r| tag.contains("逻辑房") && r.contains("紫晶受潮") && r.contains("木门结霜"),
        },
        TurnCheck {
            pillar: "P5·零样本逆否推演",
            input: "木门没有结霜，说明紫晶没有受潮吗？",
            check_desc: "8×8逻辑房逆否律验真成立",
            verify: |tag, r| {
                tag.contains("逻辑房")
                    && (r.contains("成立")
                        || r.contains("断定")
                        || r.contains("必然")
                        || r.contains("确实如此")
                        || r.contains("确认"))
                    && (r.contains("没有") || r.contains("排除"))
            },
        },
        TurnCheck {
            pillar: "P5·肯定后件谬误反驳",
            input: "木门结霜了一定是紫晶受潮引起的吗？",
            check_desc: "8×8逻辑房矩阵反例指出室外冷风并驳斥",
            verify: |tag, r| {
                tag.contains("逻辑房")
                    && (r.contains("不必然") || r.contains("不一定") || r.contains("未必") || r.contains("不能"))
                    && r.contains("室外冷风")
            },
        },
    ];

    let mut passed = 0usize;
    let total = cases.len();

    for (idx, tc) in cases.iter().enumerate() {
        let t0 = Instant::now();
        let (tag, reply, note, _out) = engine.converse_turn(tc.input);
        let ms = t0.elapsed().as_millis();
        let ok = (tc.verify)(tag, &reply);
        if ok {
            passed += 1;
        }
        println!(
            "\n[Turn {:02}/{} | {} | {} | {}ms]\n  用户: {}\n  寄居蟹 [{}]: {}\n  诊断: {} | 检验标准: {}",
            idx + 1,
            total,
            tc.pillar,
            if ok { "PASS" } else { "FAIL" },
            ms,
            tc.input,
            tag,
            reply,
            note,
            tc.check_desc
        );
    }

    let (ok_end, ok_n_end, tot_n_end) = engine.audit_0bit_integrity();
    println!("\n================================================================================");
    println!(
        "  19 轮日常自然对话盲考总成绩: {}/{} ({:.1}%)",
        passed,
        total,
        100.0 * (passed as f64) / (total as f64)
    );
    println!(
        "  最终全器官 0-bit 零遗忘审计: all_ok={} ({}/{}) | 逻辑房总数={}",
        ok_end,
        ok_n_end,
        tot_n_end,
        engine.logic_rooms.len()
    );
    println!("================================================================================");
    assert!(ok_end, "Final 0-bit integrity audit failed!");
}
