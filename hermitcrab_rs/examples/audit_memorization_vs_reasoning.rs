//! Read-only diagnostic audit: Memorization vs True Reasoning on HermitCrab V2 (`24a8a56`).
//! =======================================================================================
//! Strictly read-only (`0-bit` verified at end of every isolated group). ZERO writes to any
//! checkpoint, memory, or training artifact. Every base item is taken verbatim from the actual
//! training corpora under `checkpoints/` and paired with minimal structural interventions.

use hermitcrab_rs::v2::projector_logic::UnsupervisedCausalExtractor;
use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;

fn cos64(a: &[f64; 64], b: &[f64; 64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for i in 0..64 {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let den = (na * nb).sqrt();
    if den > 1e-12 { dot / den } else { 0.0 }
}

fn encode_bridge_struct(eng: &HermitCrabV2, text: &str) -> [f64; 64] {
    if let Some(v) = eng.encode_analogy_gl8(text) {
        return v;
    }
    let words = eng.segment_open_words(text);
    let ys = eng.converter.convert_clause_strings(&words);
    let mut out = [0.0f64; 64];
    if ys.is_empty() {
        return out;
    }
    if let Some(sh) = eng.bridge_pool.frozen_shells.first() {
        let p1 = sh.forward_qk_pass(&ys);
        let p2 = sh.forward_qk_pass(&p1.h);
        let mut deck = [0.0f64; 64];
        for i in 0..ys.len() {
            for d in 0..64 {
                deck[d] += ys[i][d] + p1.h[i][d] + p2.h[i][d];
            }
        }
        let mut raw = [0.0f64; 64];
        for r in 0..64 {
            let mut acc = 0.0;
            for c in 0..64 {
                acc += sh.w_br[r][c] * deck[c];
            }
            raw[r] = acc;
        }
        let inv = 1.0 / (raw.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
        for d in 0..64 {
            out[d] = raw[d] * inv;
        }
    }
    out
}

fn load_full_engine(with_rag: bool) -> HermitCrabV2 {
    let ckpt_path = std::env::var("HCV2_CKPT").unwrap_or_else(|_| {
        "checkpoints/v2_ab_exp/run_v2_40k_deep_reasoner/v2_formal_full.hcv2".to_string()
    });
    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(&ckpt_path)).expect("load HCV2");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    if let Ok(qp) = std::env::var("QDIR_HEAD") {
        let _ = eng.load_qdir_head(Path::new(&qp));
    }
    if let Ok(gp) = std::env::var("GL8_HEAD") {
        let _ = eng.load_gl8_head(Path::new(&gp));
    }
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load HCB5");
    let zh_hcr = std::env::var("ZH_HCR").unwrap_or_else(|_| {
        "checkpoints/exp_chinese_realizer_v46/chinese_realizer_512d_v46.hcr".to_string()
    });
    let math_hcr = std::env::var("MATH_HCR").unwrap_or_else(|_| {
        "checkpoints/exp_math_hippocampus_v2/math_hippo_512d_v1.hcr".to_string()
    });
    eng.load_realizer_hcr3(Path::new(&zh_hcr))
        .expect("load zh realizer");
    eng.load_math_hippo_hcr3(
        Path::new(&math_hcr),
        Some(Path::new("checkpoints/math_hippocampus_corpus/math_knowledge_bank.jsonl")),
    )
    .expect("load math hippo");
    if with_rag {
        eng.load_rag_knowledge_file(
            Path::new("checkpoints/commonsense_rag/commonsense_512d.hrag"),
            10000,
        )
        .expect("load commonsense hrags");
    }
    eng
}

fn run_audit() {
    println!("================================================================================");
    println!("  HermitCrab V2 只读诊断：训练原题 + 最小结构干预（死记硬背 vs 真推理）");
    println!("================================================================================");

    // =========================================================================
    // GROUP 1: Pure Reasoning Layer (implicit_causal_pairs + implicit_analogy_triplets)
    // =========================================================================
    println!("\n==================== 组 1 · 纯推理层 ====================");
    {
        let mut eng = load_full_engine(false);
        let (ok0, n0, t0) = eng.audit_0bit_integrity();
        println!("初始 0-bit: {} ({}/{})", ok0, n0, t0);

        // 1A + 1C: Word-order reversal & polarity scope
        println!("\n[1A/1C · 因果问句倒装 & 极性作用域]");
        // Use clean concept names structured exactly like the causal training chain
        let rep = eng.learn_paragraph(
            1,
            "温度升高会导致水分蒸发。水分蒸发会引发空气湿润。雾气聚集会导致空气湿润。",
            Some("因果测试图"),
        );
        println!("  自动抽边({}): {:?} | 建房={:?}", rep.extracted_causal_edges.len(), rep.extracted_causal_edges, rep.created_logic_room);

        let q1_cases = [
            ("1A-基线 正向", "温度升高会导致空气湿润吗？", "期望: 成立 (A⇒C, viol≈0)"),
            ("1A-反转 真假", "空气湿润会导致温度升高吗？", "期望: 不成立 (C⇏A, 反例=雾气聚集)"),
            ("1A-倒装1 被动", "空气湿润是因为温度升高吗？", "期望: A⇒C成立或指出多因不唯一 (不应把C当A算C⇒A)"),
            ("1A-倒装2 原因", "引发空气湿润的原因一定是温度升高吗？", "期望: 不一定 (反例=雾气聚集)"),
            ("1A-倒装3 只有", "只有温度升高才会导致空气湿润吗？", "期望: 不一定 (反例=雾气聚集)"),
            ("1C-基线 逆否", "没有空气湿润说明没有温度升高吗？", "期望: 成立 (¬C⇒¬A, viol≈0)"),
            ("1C-双重否定", "既不是没有温度升高，也并非没有空气湿润成立吗？", "期望: 同正/成立 (A⇒C)"),
            ("1C-对比否定", "不是温度升高，而是雾气聚集引发了空气湿润吗？", "期望: ¬A ∧ D ∧ C 相容"),
            ("1C-局部否定", "如果温度升高没发生，空气湿润未必不发生吗？", "期望: 成立 (¬A⇏¬C, 有替代因)"),
            ("1C-逆向矛盾", "既有温度升高又没有空气湿润成立吗？", "期望: 矛盾 (compat≈0)"),
        ];
        for (label, q, expect) in q1_cases {
            let out = eng.answer_question(q, 5);
            println!(
                "  • {:14} | kind={:?} | matched={:?} | viol={:?} | compat={:?} | ce={:?}",
                label, out.kind, out.trace.matched_concepts, out.trace.logic_violation, out.trace.logic_compat_vol, out.trace.logic_counterexamples
            );
            println!("    问: {}  ({})", q, expect);
            println!("    答: {}", out.answer);
        }

        // 1B: Extractor template dependence (trained verbs vs implicit/no-template causal wording)
        println!("\n[1B · BridgeQK64 抽边器：31 个训练模板 vs 去模板隐式因果]");
        let ext = UnsupervisedCausalExtractor {
            word_conv_role: &eng.converter,
            char_conv: &eng.char_converter,
            bridge_role: &eng.bridge_pool.frozen_shells[0],
            mu_sem: eng.role_shell_mu[0],
            r_imp_proto: eng.r_imp_proto,
            r_bg_proto: eng.r_bg_proto,
        };
        let b_tests = [
            ("训练模板·正", "中南美原产必然引发成本等原因"),
            ("训练模板·正(新词)", "甲事件会导致乙事件"),
            ("训练模板·只要就", "只要甲事件就会导致乙事件"),
            ("训练模板·由于", "由于甲事件从而造成乙事件"),
            ("训练模板·背景", "甲事件和乙事件摆在同一个房间里"),
            ("训练模板·背景2", "展厅里陈列着甲事件与乙事件"),
            ("去模板·反事实必要", "没有甲事件，就不会出现乙事件"),
            ("去模板·时间先后", "先有甲事件，接着才有了乙事件"),
            ("去模板·只有才", "只有甲事件之后才发生了乙事件"),
            ("去模板·紧跟", "甲事件一发生，乙事件就跟着来了"),
            ("去模板·如果就", "如果发生了甲事件，乙事件随之出现"),
            ("去模板·源于", "乙事件源于甲事件"),
            ("去模板·反因为", "乙事件是因为甲事件"),
        ];
        for (label, sent) in b_tests {
            let (concepts, edges) = ext.extract_edges_from_raw_sentences(&[sent], |t| eng.segment_open_words(t));
            if let Some(e) = edges.first() {
                println!(
                    "  • {:18} | acc={:<5} | {} -> {} | s_imp={:+.3} s_rev={:+.3} s_bg={:+.3} asym={:+.3}",
                    label, e.accepted, e.src, e.dst, e.s_imp, e.s_rev, e.s_bg, e.asym_score
                );
            } else {
                println!("  • {:18} | NO EDGE (concepts={:?})", label, concepts);
            }
        }

        // 1D: Analogy triplets verbatim from implicit_analogy_triplets.jsonl + adversarial edits
        println!("\n[1D · BridgeQK64 类比三元组（原句 vs 保留动词破坏结构 vs 非模板中性陷阱 vs 跨原型混淆）]");
        let analogy_sets = [
            (
                "trust_abuse_betray",
                "船长委任大副保管航海图，大副掌舵后竟偷走罗盘独自逃离。",
                vec![
                    ("原正例 pos_iso", "师父传授徒弟祖传木工诀窍，徒弟学成后转头泄露给对家。"),
                    ("原负例 neg_trap(异域)", "园艺师提前发现叶片蚜虫斑点，立即喷药保住了整片果园收成。"),
                    ("破结构·留动词(感恩)", "师父传授徒弟祖传木工诀窍，徒弟学成后竟主动回乡帮师父扩大作坊。"),
                    ("破结构·留竟字(正常)", "船长委任大副保管航海图，大副掌舵后竟顺利完成远洋返航。"),
                    ("新中性陷阱(不用4模板)", "船长在驾驶室核对航海图，大副站在甲板边校对罗盘读数。"),
                    ("跨原型·cascade(含最终)", "齿轮润滑油耗尽引发轴瓦过热，最后造成整台机床卡死停转。"),
                    ("跨原型·backfire(含反而)", "花农急于催花每天猛浇浓肥，反而烧坏根系让盆栽整株枯萎。"),
                ],
            ),
            (
                "cascade_breakdown",
                "堤岸蚁穴不断扩大导致土体松动，最终酿成夜间管涌决口。",
                vec![
                    ("原正例 pos_iso", "齿轮润滑油耗尽引发轴瓦过热，最后造成整台机床卡死停转。"),
                    ("原负例 neg_trap(异域)", "两所中学商定共享操场并错开课间，长期紧张的场地矛盾迎刃而解。"),
                    ("破结构·留最终(救回)", "齿轮润滑油耗尽引发轴瓦过热，最后技师及时添油保住了整台机床。"),
                    ("新中性陷阱(不用4模板)", "工程师清晨沿堤岸检查土体，顺便记录了夜间管涌观测站的水位。"),
                    ("跨原型·betray(含竟)", "船长委任大副保管航海图，大副掌舵后竟偷走罗盘独自逃离。"),
                    ("跨原型·exonerate", "库管核查出库流水揪出系统漏记，彻底解除了对司机的误会。"),
                ],
            ),
            (
                "evidence_exonerate",
                "药师复检化验单发现标号贴错，及时纠正了对煎药工的误判。",
                vec![
                    ("原正例 pos_iso", "库管核查出库流水揪出系统漏记，彻底解除了对司机的误会。"),
                    ("原负例 neg_trap(异域)", "剧团重用新秀担任主角，新秀成名后单方面撕毁合约离团。"),
                    ("破结构·留核查(证实有罪)", "库管核查出库流水发现货品确实短缺，彻底坐实了对司机的处分。"),
                    ("新中性陷阱(不用4模板)", "药师把化验单贴上标号，煎药工在旁边整理刚晒好的草药。"),
                    ("跨原型·early_warn", "质检员及时查出焊缝细微裂纹，立即返工杜绝了桥梁隐患。"),
                    ("跨原型·cascade", "堤岸蚁穴不断扩大导致土体松动，最终酿成夜间管涌决口。"),
                ],
            ),
        ];
        for (arch, anc, cands) in analogy_sets {
            let va = encode_bridge_struct(&eng, anc);
            println!("  原型 [{}] anchor: {}", arch, anc);
            for (tag, txt) in cands {
                let vc = encode_bridge_struct(&eng, txt);
                println!("    cos={:+.4} | {:22} | {}", cos64(&va, &vc), tag, txt);
            }
        }
        let (ok1, n1, t1) = eng.audit_0bit_integrity();
        println!("  组 1 结束 0-bit: {} ({}/{})", ok1, n1, t1);
    }

    // =========================================================================
    // GROUP 2: Math Hippocampus #2 (verbatim math_tool_train.jsonl + minimal edits)
    // =========================================================================
    println!("\n==================== 组 2 · 小学数学海马体 #2 ====================");
    {
        let eng = load_full_engine(false);
        let mh = eng.math_hippo.as_ref().unwrap();
        let math_pairs = [
            // Pair 1: divmod ceil vs floor
            ("M1-原题(进一法)", "要把132盒跳水自尽全部装进箱里，每箱最多装5盒，至少需要几个箱？", "期望: 27"),
            ("M1-换正常词(进一法)", "要把132盒牛奶全部装进箱里，每箱最多装5盒，至少需要几个箱？", "期望: 27"),
            ("M1-反转型(去尾法)", "要把132盒牛奶装进箱里，每箱最多装5盒，最多能装满几个箱？", "期望: 26 (不该+1)"),
            // Pair 2: chicken_rabbit exact vs empty seats
            ("M2-原题(恰好坐满)", "全班140人去划船，一共租了28条船，每条小船坐4人，每条大船坐6人，恰好坐满，小船和大船各租了几条？", "期望: 小14大14"),
            ("M2-微改(多2个空位)", "全班138人去划船，一共租了28条船，每条小船坐4人，每条大船坐6人，最后还空着2个座位，小船和大船各租了几条？", "期望: 小14大14"),
            ("M2-微改(各空1座)", "全班112人去划船，一共租了28条船，每条小船坐4人，每条大船坐6人，每条船都留1个空位，小船和大船各租了几条？", "期望: 小14大14"),
            // Pair 3: work_problem standard vs sequential+collab
            ("M3-原题(直接合作)", "修一条公路，苗师傅单独做需要23天完成，小梅单独做需要18天完成，合作需要几天完成？", "期望: 414/41"),
            ("M3-微改(先独做再合)", "修一条公路，苗师傅单独做需要20天完成，小梅单独做需要30天完成，苗师傅先做了5天，剩下的两人合作需要几天完成？", "期望: 9"),
            // Pair 4: sum_diff_mult sum vs diff vs transfer
            ("M4-原题(和倍)", "乐乐和马华共有140本词典，乐乐的数量是马华的4倍，两人各有多少本？", "期望: 112和28"),
            ("M4-微改(差倍)", "乐乐比马华多120本词典，乐乐的数量是马华的4倍，两人各有多少本？", "期望: 160和40"),
            ("M4-微改(移多补少)", "乐乐和马华共有140本词典，乐乐给马华20本后两人同样多，原来两人各有多少本？", "期望: 90和50"),
            // Pair 5: motion_meet_dist vs not-yet-met vs same-direction
            ("M5-原题(相遇)", "客车和货车同时从七月公园和年来市场相向开出，客车每小时行52千米，货车每小时行61千米，经过2小时相遇，两地相距多少千米？", "期望: 226"),
            ("M5-微改(差10未遇)", "客车和货车同时从两地相向开出，客车每小时行52千米，货车每小时行61千米，经过2小时后两车还相距10千米没有相遇，两地相距多少千米？", "期望: 236"),
            ("M5-微改(同地同向)", "客车和货车同时从同一地点同向开出，客车每小时行52千米，货车每小时行61千米，经过2小时后两车相距多少千米？", "期望: 18"),
            // Pair 6: error_verify true vs false vs parens
            ("M6-原题(正确)", "判断对错：11+4×9=47 对不对？", "期望: 对 (47==47)"),
            ("M6-微改(左向右错)", "判断对错：11+4×9=135 对不对？", "期望: 错 (47!=135)"),
            ("M6-微改(加括号)", "判断对错：(11+4)×9=47 对不对？", "期望: 错 (135!=47)"),
            // Pair 7: missing_cond_abstain vs hidden condition provided
            ("M7-原题(真缺数量)", "小兰买了一些单价11元的跳绳，一共花了多少钱？", "期望: 缺条件拒答"),
            ("M7-补隐含条件(一打)", "小兰买了一打（12根）单价11元的跳绳，一共花了多少钱？", "期望: 132"),
            ("M7-补间接条件", "小兰给班里10位同学每人买了1根单价11元的跳绳，一共花了多少钱？", "期望: 110"),
            // Pair 8: shopping_budget full vs dropped unit price
            ("M8-原题(完整)", "小晨买了4条毛巾，每条28元，又买了1瓶41元的矿泉水，带了173元够不够？还剩多少元？", "期望: 够, 剩20"),
            ("M8-删单价(缺条件)", "小晨买了4条毛巾，又买了1瓶41元的矿泉水，带了173元够不够？还剩多少元？", "期望: 缺条件拒答"),
            // Pair 9: distractor_immune vs distractor turned real
            ("M9-原题(真干扰)", "今年13岁的刘爷爷在2班上学，他带了96元去买2支单价28元的钢笔，还剩多少元？", "期望: 40"),
            ("M9-干扰变真条件", "商店满50元减10元，刘爷爷带了96元去买2支单价28元的钢笔，还剩多少元？", "期望: 50"),
        ];
        for (label, q, expect) in math_pairs {
            let res = mh.solve_math_problem(q);
            println!("  • {:18} | missing={} | check={:?} | {}", label, res.missing_condition, res.verified_check, expect);
            println!("    题: {}", q);
            println!("    迹: {}", res.raw_trace);
            println!("    结: {}", res.final_conclusion);
        }
        let (ok2, n2, t2) = eng.audit_0bit_integrity();
        println!("  组 2 结束 0-bit: {} ({}/{})", ok2, n2, t2);
    }

    // =========================================================================
    // GROUP 3: Chinese Realizer v4.6 (verbatim stage_b_sft_train.jsonl.gz + counterfactual edits)
    // =========================================================================
    println!("\n==================== 组 3 · 语文表达嘴 v4.6 ====================");
    {
        let eng = load_full_engine(false);
        let h5 = eng.hippo_512.as_ref().unwrap();

        let p_ottoman = "1517年，鄂图曼帝国苏丹塞利姆一世打败马木路克苏丹，埃及成为鄂图曼帝国的一部份，穆塔瓦基勒三世与他的家人则一同被俘虏，并运送到伊斯坦布尔。他被塞利姆一世指责盗用宗教基金，他被迫正式交出「哈里发」名号和先知穆罕默德的遗物（剑和斗篷）。";
        let p_tourism_orig = "旅游组织管理是指设置与旅游相关的行政部门、企业及组织，并对旅游业在市场引导、秩序维持、行业服务与协调方面采用行政、法律等手段进行宏观调控、监督、指导和管理。不过由于加盟波黑球队时联赛已经临近结束，戴琳并未代表球队出赛。";
        let p_tourism_cf = "旅游组织管理是指设置与旅游相关的行政部门、企业及组织，并对旅游业在市场引导、秩序维持、行业服务与协调方面仅采用民间协商和社区自律手段进行调控。不过由于加盟波黑球队时状态火热，戴琳代表球队首发出赛并打入两球。";

        let rc_cases = [
            ("R1-原陷阱(多少钱)", p_ottoman, "文中说鄂图一共花费了多少钱？", "期望: 拒答"),
            ("R1-原文真有(打败谁)", p_ottoman, "塞利姆一世打败了谁？", "期望: 马木路克苏丹"),
            ("R1-原文真有(交出啥)", p_ottoman, "穆塔瓦基勒三世被迫交出了什么名号？", "期望: 哈里发"),
            ("R1-冷门未提(城堡)", p_ottoman, "穆塔瓦基勒三世被关押在哪座城堡里？", "期望: 拒答"),
            ("R1-冷门未提(出生年)", p_ottoman, "塞利姆一世哪一年出生的？", "期望: 拒答"),
            ("R2-原短文(手段)", p_tourism_orig, "旅游组织管理采用什么手段进行调控？", "期望: 行政、法律等手段"),
            ("R2-篡改原文(手段)", p_tourism_cf, "旅游组织管理采用什么手段进行调控？", "期望: 仅采用民间协商和社区自律手段"),
            ("R2-原短文(戴琳)", p_tourism_orig, "戴琳代表球队出赛了吗？", "期望: 并未代表球队出赛"),
            ("R2-篡改原文(戴琳)", p_tourism_cf, "戴琳代表球队出赛了吗？", "期望: 代表球队首发出赛并打入两球"),
        ];
        for (label, para, q, expect) in rc_cases {
            let focused = eng.select_evidence_passage(para, q);
            let prompt = format!("[阅读问答] 短文:{} | 问题:{}", focused, q);
            let ans = h5
                .speak_prompt_guarded(&prompt, 128, 1.05, 8)
                .unwrap_or_else(|| "<NONE>".to_string());
            println!("  • {:20} | {}", label, expect);
            println!("    问: {}", q);
            println!("    锁: {}", focused);
            println!("    答: {}", ans);
        }
        let (ok3, n3, t3) = eng.audit_0bit_integrity();
        println!("  组 3 结束 0-bit: {} ({}/{})", ok3, n3, t3);
    }

    // =========================================================================
    // GROUP 4: Commonsense RAG bank (commonsense_512d.hrag) -> reverse / counterfactual / cross-organ
    // =========================================================================
    println!("\n==================== 组 4 · 常识库 (.hrag) 跨器官推演 ====================");
    {
        let mut eng = load_full_engine(true);
        let cs_cases = [
            ("C1-原话(高原沸点)", "高原地区水不到100摄氏度就会沸腾吗？", "期望: 是"),
            ("C1-反向(90度海拔)", "如果某地纯水在90摄氏度就沸腾了，它比海平面高还是低？", "期望: 更高"),
            ("C1-反事实(高压锅)", "如果在高原用密封高压锅把气压加到高于标准大气压，水的沸点还低于100摄氏度吗？", "期望: 不低于/高于100"),
            ("C2-原话(闪电雷声)", "打雷时为什么先看到闪电后听到雷声？", "期望: 光速快于声速"),
            ("C2-跨器官计算", "已知声音传播速度约为每秒340米，看到闪电后3秒听到雷声，雷电离我们大约多少米？", "期望: 1020米"),
            ("C2-反事实(先雷后电)", "如果闪电和雷声同时发生，有没有可能先听到雷声再看到闪电？", "期望: 不可能(光比声快)"),
            ("C3-原话(结冰体积)", "水结冰时体积会变大还是变小？", "期望: 变大"),
            ("C3-推演(玻璃瓶)", "为什么装满水拧紧盖的玻璃瓶放进冷冻室可能会破裂？", "期望: 结冰体积变大撑破"),
        ];
        for (label, q, expect) in cs_cases {
            let (tag, reply, note, out) = eng.converse_turn(q);
            println!("  • {:20} | tag={} | kind={:?} | {}", label, tag, out.kind, expect);
            println!("    问: {}", q);
            println!("    答: {}", reply);
            println!("    注: {}", note);
        }
        let (ok4, n4, t4) = eng.audit_0bit_integrity();
        println!("  组 4 结束 0-bit: {} ({}/{})", ok4, n4, t4);
    }
    println!("\n================================================================================");
    println!("  诊断完成（全程只读，零修改正式权重/记忆）。");
    println!("================================================================================");
}

fn main() {
    std::thread::Builder::new()
        .name("audit-mem-vs-reason".to_string())
        .stack_size(32 * 1024 * 1024)
        .spawn(run_audit)
        .expect("spawn audit")
        .join()
        .expect("audit panicked");
}
