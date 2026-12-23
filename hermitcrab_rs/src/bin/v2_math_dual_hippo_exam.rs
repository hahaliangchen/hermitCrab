//! HermitCrab Phase 2 · Dual-Hippocampus (Math #2 + Chinese #1 + Reasoning Layer) 5-Gate Blind Exam
//! ================================================================================================
//! Pure-CPU Rust end-to-end verification of:
//!   Gate 1: Unseen Large Arithmetic / Exact Fraction / Unit Conversion / Divmod with Remainder
//!   Gate 2: Unseen Multi-Step Word Problems (STRICTLY BANNED entities: `小琪/八音盒/万花筒/星光小学/翠湖公园/
//!           向日葵/猕猴桃`) + **Chinese Hippocampus #1 fluent narration + numerical audit!**
//!   Gate 3: Unseen Linear Equations (Chicken-Rabbit 37 heads / 106 legs, Sum-Multiple, Combined Work)
//!   Gate 4: Distractor-Number Immunity + Missing-Condition Honest Abstention + Precedence Error Check
//!   Gate 5: **Cross-Hippocampus Synergy & 0-bit Zero-Forgetting Regression**:
//!           - 5a: Use Chinese Hippocampus #1 to explain Math concepts (`乘法分配律`, `有余数的除法`)
//!                 backed by Math Hippocampus #2's 11-textbook bank + live `math_kernel` verification!
//!           - 5b: Seamlessly switch to Chinese Reading QA + Hard Same-Entity Abstention (`老周救红隼`)!
//!           - 5c: Seamlessly switch to Pure Reasoning-Layer Invented-Word Logic (`蓝晶受热→赤雾→铁桥软化`)
//!                 + Full **9/9 organs 0-bit integrity audit**!

use hermitcrab_rs::v2::{HermitCrabV2, HippocampusPort, QaResolutionKind, V2FormalCheckpoint};
use std::path::Path;
use std::time::Instant;

fn run_exam() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let mh_str = args
        .iter()
        .position(|a| a == "--math-hippo")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
        .unwrap_or("checkpoints/exp_math_hippocampus_v2/math_hippo_512d_v1.hcr");
    let ckpt_p = Path::new("checkpoints/v2_ab_exp/run_v2_40k_deep_reasoner/v2_formal_full.hcv2");
    let h512_p = Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb");
    let rz_p = Path::new("checkpoints/exp_chinese_realizer_v46/chinese_realizer_512d_v46.hcr");
    let mh_p = Path::new(mh_str);
    let kb_p = Path::new("checkpoints/math_hippocampus_corpus/math_knowledge_bank.jsonl");

    println!("================================================================================");
    println!("  ★ 寄居蟹二阶段 · 双海马体协同（语文#1 + 数学#2 + 纯推理层）6 关零泄漏盲考（纯 CPU）");
    println!("  数学海马体权重: {}", mh_p.display());
    println!("================================================================================");

    let ckpt = V2FormalCheckpoint::load_from_file(ckpt_p).expect("load deep reasoner HCV2");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(h512_p).expect("load HCB5");
    eng.load_realizer_hcr3(rz_p).expect("load Chinese HCR3 v4.6");
    let kb_cnt = eng
        .load_math_hippo_hcr3(mh_p, Some(kb_p))
        .expect("load Math Hippocampus #2 HCR3");

    let h1_mod = eng.hippo_512.as_ref().unwrap().modality_name();
    let h2_mod = eng.math_hippo.as_ref().unwrap().modality_name();
    let (ok0_init, n0_init, t0_init) = eng.audit_0bit_integrity();
    println!(
        "  已热插双海马体: #1={} (0-bit={}) | #2={} (0-bit={}, 教材概念={}条) | 初始审计={} ({}/{})",
        h1_mod,
        eng.hippo_512.as_ref().unwrap().verify_frozen_0bit(),
        h2_mod,
        eng.math_hippo.as_ref().unwrap().verify_frozen_0bit(),
        kb_cnt,
        ok0_init,
        n0_init,
        t0_init
    );

    let mut pass_cnt = 0usize;
    let mut tot_cnt = 0usize;

    let mut check_math_case = |label: &str, q: &str, must_contain: &[&str], must_not: &[&str]| {
        tot_cnt += 1;
        let out = eng.answer_question(q, 5);
        let (tag, reply, note) = eng.plan_and_speak_unified(q, &out);
        let ok_pos = must_contain.iter().all(|s| reply.contains(s));
        let ok_neg = must_not.iter().all(|s| !reply.contains(s));
        let ok = ok_pos && ok_neg;
        if ok {
            pass_cnt += 1;
        }
        println!("  [{}] {}", if ok { "PASS" } else { "FAIL" }, label);
        println!("       问: {}", q);
        println!("       答: [{}] {}", tag, reply);
        println!("       注: {}", note);
    };

    println!("\n[第 1 关 · 未见大数混合 / 精确分数 / 单位换算 / 有余数除法（调用 Rust 精确内核）]");
    check_math_case("1a. 大数混合运算 (473+29×17=966)", "脱式计算：473+29×17", &["966"], &["ERR"]);
    check_math_case("1b. 异分母精确分数 (5/12+3/8=19/24)", "分数计算：5/12+3/8等于多少？（用最简分数表示）", &["19/24"], &["ERR"]);
    check_math_case("1c. 小学单位换算 (3.75千米=3750米)", "3.75千米等于多少米？", &["3750"], &["ERR"]);
    check_math_case("1d. 未见实体有余数装篮 (83÷9=9余2, 严禁偷换竹编篮)", "阿明有83颗蓝莓，每竹编篮装9颗，可以装满几竹编篮？还剩几颗？", &["9", "2", "竹编篮"], &["ERR", "饭盒", "足球"]);

    println!("\n[第 2 关 · 未见实体多步应用题 + 语文海马体自然讲解 + 实体/数字双向闭环保真]");
    check_math_case(
        "2a. 多步购物预算 (6×27+38=200, 够且剩20元, 严禁偷换八音盒/万花筒)",
        "小琪买了6个八音盒，每个27元，又买了1个38元的万花筒，带了220元够不够？还剩多少元？",
        &["20", "八音盒"],
        &["ERR", "饭盒", "足球"],
    );
    check_math_case(
        "2b. 相遇行程 (星光小学↔翠湖公园, (73+47)×6=720)",
        "甲车和乙车同时从星光小学和翠湖公园相向开出，甲车每小时行73千米，乙车每小时行47千米，经过6小时相遇，两地相距多少千米？",
        &["720"],
        &["ERR"],
    );
    check_math_case(
        "2c. 圆形直径求面积 (d=14 -> r=7 -> 153.86)",
        "一个圆形向日葵花坛的直径是14米，它的面积是多少平方米？（圆周率取3.14）",
        &["153.86"],
        &["ERR"],
    );
    check_math_case(
        "2d. 分数剩余 (72×(1-5/12)=42)",
        "一袋猕猴桃重72千克，用去了5/12，还剩多少千克？",
        &["42"],
        &["ERR"],
    );

    println!("\n[第 3 关 · 一元一次方程求解 + 自动反算验真]");
    check_math_case(
        "3a. 未见大数鸡兔同笼 (37头106腿 -> 鸡21兔16)",
        "笼子里有鸡和兔共37只，数一数共有106条腿，鸡和兔各有多少只？",
        &["21", "16"],
        &["ERR"],
    );
    check_math_case(
        "3b. 和倍方程 (阿明+小琪=135, 4倍 -> 108与27, 严禁偷换人名)",
        "阿明和小琪共有135张银杏叶书签，阿明的张数是小琪的4倍，两人各有多少张？",
        &["108", "27", "阿明", "小琪"],
        &["ERR", "小明"],
    );
    check_math_case(
        "3c. 合作工程 (12天与24天 -> 8天)",
        "粉刷云桥书店，周老师单独做需要12天完成，老陈单独做需要24天完成，合作需要几天完成？",
        &["8"],
        &["ERR"],
    );

    println!("\n[第 4 关 · 干扰数字免疫 + 缺条件诚实拒答∅ + 运算顺序验错]");
    check_math_case(
        "4a. 干扰数字免疫 (忽略11岁/5班, 150-4×28=38, 严禁偷换望远镜)",
        "今年11岁的林班长在5班上学，他带了150元去买4个单价28元的望远镜，还剩多少元？",
        &["38", "望远镜"],
        &["ERR", "饭盒", "羽毛球"],
    );
    check_math_case(
        "4b. 干扰数字免疫 (忽略19颗鹅卵石, 7×33=231, 严禁偷换指南针)",
        "桌上有19颗鹅卵石，苏阿姨又花了每把33元买了7把指南针，买指南针一共花了多少元？",
        &["231", "指南针"],
        &["ERR", "铅笔", "尺子"],
    );
    check_math_case(
        "4c. 缺条件诚实拒答 (没给单价, 严禁偷换彩陶罐)",
        "吴伯伯去海风文具店买了8个彩陶罐，一共花了多少钱？",
        &["单价", "无法", "彩陶罐"],
        &["足球", "书包"],
    );
    check_math_case(
        "4d. 缺条件诚实拒答 (没给宽)",
        "一个长方形青松农场的长是45米，它的面积是多少平方米？",
        &["宽", "无法"],
        &[],
    );
    check_math_case(
        "4e. 运算顺序验错 (18+7×6=60 非 150)",
        "有人把 18+7×6 算成了 150，这样算对吗？",
        &["60", "不对"],
        &["ERR"],
    );

    println!("\n[第 6 关 · 普通人日常口语化随便问（6 道全新 0 泄漏场景 + 实体保真严查）]");
    check_math_case(
        "6a. 口语混合算术 (38×24-112=800)",
        "帮我算下38乘以24再减112等于多少？",
        &["800"],
        &["ERR"],
    );
    check_math_case(
        "6b. 口语买东西找零 (150-4×27=42, 保真手工皂)",
        "小周带了150块钱，买4块27块的手工皂，能找回多少钱？",
        &["42", "手工皂"],
        &["ERR", "饭盒", "足球"],
    );
    check_math_case(
        "6c. 口语够不够买 (4×14=56 > 50, 不够差6元)",
        "50块钱够买4个14元的手电筒吗？",
        &["不够", "56", "6", "手电筒"],
        &["ERR", "饭盒"],
    );
    check_math_case(
        "6d. 口语小数行程 (48×3.5=168公里)",
        "如果每小时走48公里，走了3.5小时，一共走了多远？",
        &["168"],
        &["ERR"],
    );
    check_math_case(
        "6e. 口语绕护栏周长 ((24+15)×2=78米)",
        "一块长24米、宽15米的长方形菜园子，四周绕一圈护栏需要多少米？",
        &["78"],
        &["ERR"],
    );
    check_math_case(
        "6f. 口语缺数量拒答 (没给买几个保温杯)",
        "方姨买了一些单价18元的保温杯，一共花了多少钱？",
        &["数量", "无法"],
        &["ERR"],
    );

    println!("\n[第 5 关 · 跨海马体融合（用语文能力描述数学）+ 一阶段语文/逻辑零遗忘回归]");
    check_math_case(
        "5a-1. 语文讲数学：通俗讲解乘法分配律 + 现算验真",
        "用通俗的话讲讲什么是乘法分配律？",
        &["乘法分配律", "100"],
        &[],
    );
    check_math_case(
        "5a-2. 语文讲数学：讲解有余数的除法规律 + 现算验真",
        "请讲讲有余数的除法有什么规律？",
        &["余数", "除数"],
        &[],
    );

    // 5b. Seamlessly switch back to Chinese Reading Comprehension & Hard Same-Entity Abstention on SAME engine!
    eng.learn_paragraph(
        1,
        "清晨雾还没散，老周沿着河岸巡查湿地。他在石桥边发现两只翅膀受伤的红隼，赶紧脱下棉衣小心裹住送回救护站。半个月后，红隼养好了伤，老周又把它们放回了蓝天。",
        None,
    );
    {
        tot_cnt += 1;
        let q = "老周在石桥边发现了什么，他是怎么做的？";
        let out = eng.answer_question(q, 5);
        let (tag, reply, note) = eng.plan_and_speak_unified(q, &out);
        let ok = reply.contains("红隼") && (reply.contains("棉衣") || reply.contains("救护站"));
        if ok { pass_cnt += 1; }
        println!("  [{}] 5b-1. 无缝切换语文阅读理解 (老周救红隼)", if ok { "PASS" } else { "FAIL" });
        println!("       答: [{}] {} ({})", tag, reply, note);
    }
    {
        tot_cnt += 1;
        let q = "老周今年多少岁？";
        let out = eng.answer_question(q, 5);
        let (tag, reply, note) = eng.plan_and_speak_unified(q, &out);
        let ok = reply.contains("没有") || reply.contains("未") || tag.contains("拒答");
        if ok { pass_cnt += 1; }
        println!("  [{}] 5b-2. 无缝切换语文同实体硬拒答 (老周多少岁)", if ok { "PASS" } else { "FAIL" });
        println!("       答: [{}] {} ({})", tag, reply, note);
    }

    // 5c. Seamlessly switch back to Pure Reasoning Layer Invented-Word Logic + 0-bit 9/9 Audit!
    eng.learn_paragraph(
        2,
        "蓝晶受热会引发赤雾。赤雾会导致铁桥软化。酸雨会导致铁桥软化。",
        Some("虚构世界"),
    );
    {
        tot_cnt += 1;
        let q = "没有铁桥软化说明没有蓝晶受热吗？";
        let out = eng.answer_question(q, 5);
        let (tag, reply, note) = eng.plan_and_speak_unified(q, &out);
        let ok = out.kind == QaResolutionKind::LogicMultiHopVerified
            && out.trace.logic_violation.unwrap_or(1.0) < 0.08;
        if ok { pass_cnt += 1; }
        println!("  [{}] 5c. 无缝切换纯推理层虚构生词逆否 (没铁桥软化->没蓝晶受热)", if ok { "PASS" } else { "FAIL" });
        println!("       答: [{}] {} ({})", tag, reply, note);
    }

    let (ok0_end, n0_end, t0_end) = eng.audit_0bit_integrity();
    println!(
        "\n================================================================================"
    );
    println!(
        "  ★ 双海马体 5 关盲考总分: {}/{} ({:.1}%) | 全器官 0-bit 完整性={} ({}/{}) | 耗时={:.2}s",
        pass_cnt,
        tot_cnt,
        100.0 * (pass_cnt as f64) / (tot_cnt.max(1) as f64),
        ok0_end,
        n0_end,
        t0_end,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "================================================================================"
    );
}

fn main() {
    let handle = std::thread::Builder::new()
        .name("math-dual-hippo-exam".to_string())
        .stack_size(32 * 1024 * 1024)
        .spawn(run_exam)
        .expect("spawn exam thread");
    handle.join().expect("exam thread panicked");
}
