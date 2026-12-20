//! Zero-Cheat End-to-End Natural Language Logic QA Pipeline (Zero Concept List + Sparse ReLU² Polarity!):
//! **Raw Unseen Chinese Text (NO `concepts` table!) -> Frozen `src/v2::DecoupledBridgeQK64` (Pure LOO Δ)
//!   -> `UnsupervisedCausalExtractor` (Auto Concept Chunking + Causal Asymmetry Edge Extraction)
//!   -> `ProjectorLogicRoom` (8×8 Cayley-Gram Subspace Lattice)
//!   -> `SparsePolarityGate` (Zero-Dilution Sparse ReLU² Self-Flip `I_8 - Π`)
//!   -> Raw-Text Multi-Hop Logic QA + Pure Matrix-Subtraction Counterexamples!**
//!
//! STRICT ANTI-CHEATING CONTRACT (ZERO hardcoded logic/negation/concept rules!):
//!   1. **ZERO hardcoded cue-word lists or regexes** (`如果/那么/凡是/都是/导致/引起/引发/触发/招致/不/没/未/无/非/一定/所以`
//!      NEVER appear in ANY extraction, polarity, or inference code!).
//!   2. **ZERO domain concept list (`dom.concepts`) and ZERO QA concept annotations (`premise_concept` / `query_concept`)**:
//!      Concepts are discovered automatically from raw unseen Chinese sentences via frozen modern-corpus rarity +
//!      frozen neural bridge-operator masking + cross-sentence recurrence!
//!   3. **ZERO manual `disjoint_pairs`**: Automatically repels ONLY concept pairs with no directed path in extracted edges!
//!   4. **Zero-Dilution `SparsePolarityGate`**: Calibrated strictly on 6 everyday basic minimal pairs (`没/不是/未/没有/无/并非`)
//!      + neutral everyday sentences, strictly HOLDING OUT `从未 / 不会 / 并未 / 并没有 / 完全没有` to prove zero-shot generalization!

use hermitcrab_rs::v2::math64::{smooth_unit64, Rng64, Vec64, D};
use hermitcrab_rs::v2::{
    compatible_volume, convert_clause_hybrid_v2, implies_violation, negate_proj,
    segment_preserving_spans, DecoupledBridgeQK64, ProjectorLogicRoom, SparsePolarityGate,
    UnsupervisedCausalExtractor, WholeSentenceConverter,
};
use jieba_rs::Jieba;
use rustc_hash::FxHashSet;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

fn workspace_data_path(rel: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("data");
    p.push(rel);
    p
}

fn seg_zh(jb: &Jieba, text: &str) -> Vec<String> {
    jb.cut(text, false)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| {
            !s.is_empty()
                && !matches!(
                    s.as_str(),
                    "，" | "。" | "！" | "？" | "；" | "：" | "、" | "“" | "”" | "（" | "）"
                        | "《" | "》" | "‘" | "’" | "?" | "!" | "," | "." | ":" | "-" | "—"
                        | "(" | ")" | "「" | "」" | "\"" | "'" | "…" | "~" | "～"
                )
        })
        .collect()
}

fn to_zh_chars(s: &str) -> Vec<String> {
    s.chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .map(|c| c.to_string())
        .collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if matches!(ch, '。' | '！' | '？' | '；' | '\n' | '\r') {
            let t = cur.trim();
            if t.chars().count() >= 6 {
                out.push(t.to_string());
                cur.clear();
            } else {
                cur.push(ch);
            }
        } else {
            cur.push(ch);
            if matches!(ch, '，' | ',') && cur.chars().count() >= 34 {
                let t = cur.trim();
                out.push(t.to_string());
                cur.clear();
            }
        }
    }
    let t = cur.trim();
    if t.chars().count() >= 6 {
        out.push(t.to_string());
    }
    out
}

fn is_forum_noise(text: &str) -> bool {
    const SLANG: &[&str] = &[
        "楼主", "呵呵", "哈哈", "采纳", "谢谢", "http", "www.", ".com", "QQ", "微信", "求问", "求助",
    ];
    SLANG.iter().any(|k| text.contains(k))
}

#[test]
fn exp_zero_cheat_nl_bridge_to_projector_logic_qa() {
    println!("\n===============================================================================");
    println!("  [零作弊端到端自然语言逻辑问答实验 · 升级版: 零概念表 + 稀疏ReLU²零稀释极性门]");
    println!("  纯原始中文句(无领域概念表!) → 冻结解耦语义桥自动发现概念与抽边 → 8×8投影逻辑房");
    println!("  → 双通道稀疏ReLU²极性门自翻(I-Π) → 纯自然语言多跳逻辑问答 + 矩阵减法自动反例");
    println!("===============================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Train & 0-bit Freeze Modern Base (`WholeSentenceConverter` dual views + `DecoupledBridgeQK64`)
    //    Strictly 15,000 modern clean sentences (CMRC + C3 + BaikeQA), ZERO finance/IT logic test domains!
    let mut s_encyc = Vec::new();
    let mut s_c3 = Vec::new();
    let mut s_qa = Vec::new();
    let mut seen_s = FxHashSet::default();
    let try_push = |s: &str, cap: usize, dst: &mut Vec<Vec<String>>, seen_s: &mut FxHashSet<String>| {
        if dst.len() >= cap { return; }
        if is_forum_noise(s) { return; }
        let ws = seg_zh(&jb, s);
        if (6..=20).contains(&ws.len()) && seen_s.insert(ws.join("")) {
            dst.push(ws);
        }
    };
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if s_encyc.len() >= 6_500 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && sc.insert(txt.to_string()) {
                for s in split_sentences(txt).into_iter().take(8) { try_push(&s, 6_500, &mut s_encyc, &mut seen_s); }
            }
        }
    }
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            if s_c3.len() >= 5_500 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && sc.insert(txt.to_string()) {
                for s in split_sentences(txt).into_iter().take(8) { try_push(&s, 5_500, &mut s_c3, &mut seen_s); }
            }
        }
    }
    if let Ok(f) = File::open(workspace_data_path("chinese_open/baike_qa2019/baike_qa_train.json")) {
        let reader = BufReader::new(f);
        for ln in reader.lines().flatten() {
            if s_qa.len() >= 3_000 { break; }
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let ans = v["answer"].as_str().unwrap_or("").trim();
            if (16..=260).contains(&ans.chars().count()) && !is_forum_noise(ans) {
                for s in split_sentences(ans).into_iter().take(2) {
                    if (10..=36).contains(&s.chars().count()) { try_push(&s, 3_000, &mut s_qa, &mut seen_s); }
                }
            }
        }
    }
    let mut corpus = Vec::with_capacity(s_encyc.len() + s_c3.len() + s_qa.len());
    let max_l = s_encyc.len().max(s_c3.len()).max(s_qa.len());
    for i in 0..max_l {
        if i < s_encyc.len() { corpus.push(s_encyc[i].clone()); }
        if i < s_c3.len() { corpus.push(s_c3[i].clone()); }
        if i < s_qa.len() { corpus.push(s_qa[i].clone()); }
    }
    let total_n = corpus.len();

    let mut word_conv_role = WholeSentenceConverter::new(6101);
    let mut char_conv_role = WholeSentenceConverter::new(6102);
    let (mut w_enc, mut c_enc) = (Vec::with_capacity(total_n), Vec::with_capacity(total_n));
    for s in &corpus {
        w_enc.push(word_conv_role.encode_strings_mut(s));
        let chs = to_zh_chars(&s.join(""));
        if chs.len() >= 4 { c_enc.push(char_conv_role.encode_strings_mut(&chs)); }
    }
    word_conv_role.train_corpus(&w_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    char_conv_role.train_corpus(&c_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    word_conv_role.freeze();
    char_conv_role.freeze();

    // Production Arm-4 dual views from the SAME frozen converters (`y_role + 0.85·x_raw`)
    let word_conv_pol = word_conv_role.build_identity_anchored_view(0.85);
    let char_conv_pol = char_conv_role.build_identity_anchored_view(0.85);

    let train_bridge_on = |wconv: &WholeSentenceConverter, cconv: &WholeSentenceConverter, seed: u64| -> (Box<DecoupledBridgeQK64>, Vec64) {
        let ys_cur: Vec<Vec<Vec64>> = corpus
            .iter()
            .map(|s| convert_clause_hybrid_v2(wconv, cconv, s))
            .collect();
        let mut pool = Vec::with_capacity(2048);
        for ys in &ys_cur { for v in ys { if pool.len() < 2048 { pool.push(*v); } } }
        let mut blk = DecoupledBridgeQK64::new(seed);
        let mut rng = Rng64::new(seed + 1);
        for ep in 0..2usize {
            let mut order: Vec<usize> = (0..total_n).collect();
            for i in (1..order.len()).rev() { let j = rng.usize_below(i + 1); order.swap(i, j); }
            let lr = if ep == 0 { 0.015 } else { 0.011 };
            for &si in &order {
                let n = ys_cur[si].len();
                if n < 4 { continue; }
                let ones = vec![1.0; n];
                let mut idxs: Vec<usize> = (0..n).collect();
                for i in (1..idxs.len()).rev() { let j = rng.usize_below(i + 1); idxs.swap(i, j); }
                idxs.truncate(3);
                let (mut targets, mut anchors, mut negs) = (Vec::new(), Vec::new(), Vec::new());
                for m_pos in idxs {
                    targets.push(m_pos);
                    let mut cands: Vec<usize> = (0..n).filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6).collect();
                    for i in (1..cands.len()).rev() { let j = rng.usize_below(i + 1); cands.swap(i, j); }
                    cands.truncate(2);
                    anchors.push(cands);
                    negs.push((0..5).map(|_| pool[rng.usize_below(pool.len())]).collect());
                }
                let grad = blk.rotating_bridge_loss_and_grad(&ys_cur[si], &ones, &targets, &anchors, &negs).1;
                blk.apply_grad(&grad, lr, 5e-4);
            }
        }
        blk.freeze();
        let mu = blk.calibrate_local_cone_mean(&ys_cur, 160);
        (blk, mu)
    };

    let t_tr = Instant::now();
    let (bridge_role, mu_sem) = train_bridge_on(&word_conv_role, &char_conv_role, 6110);
    let (bridge_pol, _) = train_bridge_on(&word_conv_pol, &char_conv_pol, 6120);
    let bridge_ck = bridge_role.checksum();
    println!(
        "  [双视角底座冻结完成] {} 现代句×2轮 耗时={:.2}s 纯CPU | 0-bit校验={:#x}",
        total_n, t_tr.elapsed().as_secs_f64(), bridge_ck
    );

    // 2. Calibrate 2 Everyday Prototype Vectors (ZERO finance/IT overlap, ZERO string rules!)
    let mut extractor = UnsupervisedCausalExtractor {
        word_conv_role: &word_conv_role,
        char_conv: &char_conv_role,
        bridge_role: &bridge_role,
        mu_sem,
        r_imp_proto: [0.0; D],
        r_bg_proto: [0.0; D],
    };
    let imp_exemplars = [
        ("长期熬夜容易导致精力不足", "长期熬夜", "精力不足"),
        ("经常吸烟会引起肺部疾病", "经常吸烟", "肺部疾病"),
        ("只要温度达标就会触发警报", "温度达标", "触发警报"),
        ("凡是麻雀都属于常见鸟类", "麻雀", "常见鸟类"),
    ];
    let bg_exemplars = [
        ("张三和李四在操场一起散步", "张三", "李四"),
        ("苹果和橘子在市场上同时销售", "苹果", "橘子"),
        ("铅笔与橡皮放在同一个文具盒", "铅笔", "橡皮"),
        ("小王和老赵昨天在会议室聊了天", "小王", "老赵"),
    ];
    let mut s_imp_p = [0.0; D];
    for &(c, a, b) in &imp_exemplars {
        let r = extractor.centered_bridge_vec(c, a, b, |t| seg_zh(&jb, t));
        for d in 0..D { s_imp_p[d] += r[d]; }
    }
    extractor.r_imp_proto = smooth_unit64(&s_imp_p).0;
    let mut s_bg_p = [0.0; D];
    for &(c, a, b) in &bg_exemplars {
        let r = extractor.centered_bridge_vec(c, a, b, |t| seg_zh(&jb, t));
        for d in 0..D { s_bg_p[d] += r[d]; }
    }
    extractor.r_bg_proto = smooth_unit64(&s_bg_p).0;

    // 3. Train Zero-Dilution `SparsePolarityGate` on 6 Everyday Basic Minimal Pairs + Neutral Positive Sentences
    //    STRICTLY HOLDING OUT `从未 / 不会 / 并未 / 并没有 / 完全没有` so unseen negation phrasing is 100% zero-shot!
    let pol_pairs = [
        ("房间灯亮着", "房间灯没亮", "房间灯"),
        ("大门是开着的", "大门不是开着的", "大门"),
        ("今天任务完成了", "今天任务未完成", "任务"),
        ("现场存在安全隐患", "现场没有安全隐患", "安全隐患"),
        ("杯子里有清水", "杯子里无清水", "清水"),
        ("这个说法属实", "这个说法并非属实", "说法"),
    ];
    // Completely unrelated everyday positive sentences (ZERO phrasing overlap with test QA templates!)
    let neutral_pos_extras = [
        ("太阳每天从东方升起", "太阳"),
        ("春天公园里开满鲜花", "鲜花"),
        ("孩子们在操场上快乐奔跑", "孩子们"),
        ("火车准时到达了北京站", "火车"),
        ("医生仔细检查了病人的体温", "体温"),
        ("秋天果园里的苹果红彤彤的", "苹果"),
    ];
    let mut pol_pair_feats = Vec::new();
    for &(pos_c, neg_c, ent) in &pol_pairs {
        let (pt, pp) = segment_preserving_spans(pos_c, &[ent], |t| seg_zh(&jb, t));
        let (nt, np) = segment_preserving_spans(neg_c, &[ent], |t| seg_zh(&jb, t));
        pol_pair_feats.push((
            SparsePolarityGate::extract_features(&word_conv_pol, &char_conv_pol, &bridge_pol, &pt, pp[0]),
            SparsePolarityGate::extract_features(&word_conv_pol, &char_conv_pol, &bridge_pol, &nt, np[0]),
        ));
    }
    let mut extra_pos_feats = Vec::new();
    for &(pos_c, ent) in &neutral_pos_extras {
        let (pt, pp) = segment_preserving_spans(pos_c, &[ent], |t| seg_zh(&jb, t));
        extra_pos_feats.push(SparsePolarityGate::extract_features(
            &word_conv_pol,
            &char_conv_pol,
            &bridge_pol,
            &pt,
            pp[0],
        ));
    }
    let mut pol_gate = SparsePolarityGate::new(6190);
    pol_gate.fit_from_minimal_pairs(&pol_pair_feats, &extra_pos_feats, 240, 0.08);
    pol_gate.freeze();
    assert!(pol_gate.verify_frozen_0bit());

    // 4. ZERO-CONCEPT-LIST AUTOMATIC DISCOVERY & EDGE EXTRACTION FROM RAW CHINESE TEXTS!
    //    Notice: NO `concepts` table passed to the model! Only raw strings `(text, gt_is_imp_for_audit_only)`!
    struct RawDomainSpec {
        name: &'static str,
        sentences: Vec<(&'static str, bool)>,
    }
    let domains = vec![
        RawDomainSpec {
            name: "未见域A·金融风控网",
            sentences: vec![
                ("企业伪造财报必然触发严重违约", true),
                ("恶意拖欠货款也会造成严重违约", true),
                ("一旦严重违约就会遭到银行抽贷", true),
                ("如果抵押物贬值同样会遭到银行抽贷", true),
                ("遭到银行抽贷最终引发资金链断裂", true),
                ("核心股东撤资同样会引发资金链断裂", true),
                ("银行抽贷和股东撤资在年会上被一起讨论", false),
                ("伪造财报与拖欠货款同时出现在审计报告里", false),
            ],
        },
        RawDomainSpec {
            name: "未见域B·IT系统故障网",
            sentences: vec![
                ("如果发生内存泄漏就会造成程序崩溃", true),
                ("遇到空指针异常必然导致程序崩溃", true),
                ("凡是程序崩溃都会引发服务中断", true),
                ("如果机房断电同样会引发服务中断", true),
                ("一旦服务中断最终招致客户投诉", true),
                ("严重配送延迟也会招致客户投诉", true),
                ("机房断电和配送延迟都在周一例会上被提到了", false),
                ("内存泄漏与空指针异常放在同一份排查清单里", false),
            ],
        },
    ];

    let mut built_rooms: Vec<(&'static str, ProjectorLogicRoom)> = Vec::new();
    let (mut total_tp, mut total_fn, mut total_fp, mut total_tn) = (0usize, 0usize, 0usize, 0usize);

    println!("\n  ==================== [阶段 1 · 零概念表自动发现概念 + 因果非对称抽边] ====================");
    for (di, dom) in domains.iter().enumerate() {
        let raw_list: Vec<&str> = dom.sentences.iter().map(|x| x.0).collect();
        let (auto_concepts, edge_reports) =
            extractor.extract_edges_from_raw_sentences(&raw_list, |t| seg_zh(&jb, t));
        println!("  [{}]", dom.name);
        println!("    ★ 无监督自动发现概念短语 ({}个): {:?}", auto_concepts.len(), auto_concepts);
        let mut accepted_edges: Vec<(String, String)> = Vec::new();
        for &(raw_s, gt_is_imp) in &dom.sentences {
            let rep = edge_reports.iter().find(|e| e.sentence == raw_s);
            let is_imp = rep.map(|e| e.accepted).unwrap_or(false);
            match (gt_is_imp, is_imp) {
                (true, true) => total_tp += 1,
                (true, false) => total_fn += 1,
                (false, true) => total_fp += 1,
                (false, false) => total_tn += 1,
            }
            if let Some(e) = rep {
                if e.accepted {
                    accepted_edges.push((e.src.clone(), e.dst.clone()));
                }
                println!(
                    "    · 「{}」\n        自动抽边 ({} → {}): s_imp={:+.3}, s_rev={:+.3}, s_bg={:+.3}, asym={:+.3} => {} {}",
                    raw_s, e.src, e.dst, e.s_imp, e.s_rev, e.s_bg, e.asym_score,
                    if e.accepted { "收编蕴含边✓" } else { "过滤干扰句✓" },
                    if is_imp == gt_is_imp { "[精准]" } else { "[误判!]" }
                );
            } else {
                println!(
                    "    · 「{}」 => 无候选概念对 => {} {}",
                    raw_s,
                    if is_imp { "收编" } else { "过滤" },
                    if is_imp == gt_is_imp { "[精准]" } else { "[误判!]" }
                );
            }
        }
        let room = ProjectorLogicRoom::from_extracted_edges(&accepted_edges, 6200 + di as u64);
        assert!(room.verify_frozen_0bit());
        println!(
            "    ★ 自动长成 8×8 投影逻辑房: 概念={:?}, 收编边={}条, 0-bit校验=PASS",
            room.concepts, accepted_edges.len()
        );
        built_rooms.push((dom.name, room));
    }

    // 5. ZERO-CONCEPT-ANNOTATION RAW NATURAL LANGUAGE MULTI-HOP LOGIC QA!
    //    Notice: ZERO `premise_concept` / `query_concept` given to the solver!
    //    The room itself matches its auto-discovered concepts inside raw Chinese QA text!
    println!("\n  ==================== [阶段 2 · 零概念标注 + 稀疏ReLU²极性自翻多跳逻辑问答] ====================");
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum LogicQaExpect { ValidImplies, InvalidFallacy, Contradiction, Compatible }

    struct RawLogicQaItem {
        room_idx: usize,
        label: &'static str,
        premise_sent: &'static str,
        premise_gt_pos: bool, // Audit ONLY!
        query_sent: &'static str,
        query_gt_pos: bool,   // Audit ONLY!
        expect: LogicQaExpect,
        expect_counterexample_sub: Option<&'static str>,
    }

    let qa_suite = vec![
        RawLogicQaItem {
            room_idx: 0, label: "A1·3跳正推",
            premise_sent: "审计查实企业存在伪造财报", premise_gt_pos: true,
            query_sent: "最终必然出现资金链断裂", query_gt_pos: true,
            expect: LogicQaExpect::ValidImplies, expect_counterexample_sub: None,
        },
        RawLogicQaItem {
            room_idx: 0, label: "A2·★3跳零样本逆否",
            premise_sent: "公司至今没有发生资金链断裂", premise_gt_pos: false,
            query_sent: "企业肯定没有伪造财报", query_gt_pos: false,
            expect: LogicQaExpect::ValidImplies, expect_counterexample_sub: None,
        },
        RawLogicQaItem {
            room_idx: 0, label: "A3·★逆命题谬误+反例",
            premise_sent: "公司已经遭遇资金链断裂", premise_gt_pos: true,
            query_sent: "一定是存在伪造财报", query_gt_pos: true,
            expect: LogicQaExpect::InvalidFallacy, expect_counterexample_sub: Some("撤资"),
        },
        RawLogicQaItem {
            room_idx: 0, label: "A4·★否命题谬误(未见从未/不会)",
            premise_sent: "企业从未发生伪造财报", premise_gt_pos: false,
            query_sent: "公司一定不会发生资金链断裂", query_gt_pos: false,
            expect: LogicQaExpect::InvalidFallacy, expect_counterexample_sub: None,
        },
        RawLogicQaItem {
            room_idx: 0, label: "A5·★跨3跳矛盾检出",
            premise_sent: "审计确认企业存在伪造财报", premise_gt_pos: true,
            query_sent: "同时公司至今没有发生资金链断裂", query_gt_pos: false,
            expect: LogicQaExpect::Contradiction, expect_counterexample_sub: None,
        },
        RawLogicQaItem {
            room_idx: 0, label: "A6·★相容共存(未见并没有)",
            premise_sent: "公司已经遭遇资金链断裂", premise_gt_pos: true,
            query_sent: "但企业并没有伪造财报", query_gt_pos: false,
            expect: LogicQaExpect::Compatible, expect_counterexample_sub: None,
        },
        RawLogicQaItem {
            room_idx: 1, label: "B1·3跳正推",
            premise_sent: "线上监控捕获到内存泄漏", premise_gt_pos: true,
            query_sent: "最终必然出现客户投诉", query_gt_pos: true,
            expect: LogicQaExpect::ValidImplies, expect_counterexample_sub: None,
        },
        RawLogicQaItem {
            room_idx: 1, label: "B2·★3跳零样本逆否(未见完全没有)",
            premise_sent: "今天完全没有接到客户投诉", premise_gt_pos: false,
            query_sent: "系统一定没有出现内存泄漏", query_gt_pos: false,
            expect: LogicQaExpect::ValidImplies, expect_counterexample_sub: None,
        },
        RawLogicQaItem {
            room_idx: 1, label: "B3·★逆命题谬误+反例(原翻车边界!)",
            premise_sent: "平台收到了大量客户投诉", premise_gt_pos: true,
            query_sent: "所以一定是出现了程序崩溃", query_gt_pos: true,
            expect: LogicQaExpect::InvalidFallacy, expect_counterexample_sub: Some("延迟"),
        },
        RawLogicQaItem {
            room_idx: 1, label: "B4·★跨3跳矛盾检出(未见并未)",
            premise_sent: "日志实锤存在空指针异常", premise_gt_pos: true,
            query_sent: "同时今天并未收到客户投诉", query_gt_pos: false,
            expect: LogicQaExpect::Contradiction, expect_counterexample_sub: None,
        },
    ];

    let fire_thr = 0.08;
    let (mut pol_ok, mut pol_tot, mut qa_ok, mut strict_qa_ok, mut ce_ok, mut ce_tot) = (0, 0, 0, 0, 0, 0);

    for item in &qa_suite {
        let (_, ref room) = built_rooms[item.room_idx];
        // ZERO manual concept labels! Match room's auto-discovered concepts directly in raw Chinese text!
        let (Some(p_concept), Some(q_concept)) = (
            room.match_concept_in_text(item.premise_sent),
            room.match_concept_in_text(item.query_sent),
        ) else {
            println!("    ✕ [{}] 无法从原始问句自动匹配已发现概念!", item.label);
            continue;
        };

        let (pt, pp) = segment_preserving_spans(item.premise_sent, &[p_concept.as_str()], |t| seg_zh(&jb, t));
        let (qt, qp) = segment_preserving_spans(item.query_sent, &[q_concept.as_str()], |t| seg_zh(&jb, t));
        let pf = SparsePolarityGate::extract_features(&word_conv_pol, &char_conv_pol, &bridge_pol, &pt, pp[0]);
        let qf = SparsePolarityGate::extract_features(&word_conv_pol, &char_conv_pol, &bridge_pol, &qt, qp[0]);
        let (pe_tok, pe_chr, pe_tot) = pol_gate.negation_energy(&pf);
        let (qe_tok, qe_chr, qe_tot) = pol_gate.negation_energy(&qf);
        let pred_p_pos = pe_tot < fire_thr;
        let pred_q_pos = qe_tot < fire_thr;
        pol_tot += 2;
        if pred_p_pos == item.premise_gt_pos { pol_ok += 1; }
        if pred_q_pos == item.query_gt_pos { pol_ok += 1; }
        let both_pol_exact = (pred_p_pos == item.premise_gt_pos) && (pred_q_pos == item.query_gt_pos);

        let raw_p = room.proj(&p_concept).unwrap();
        let raw_q = room.proj(&q_concept).unwrap();
        let pi_p = if pred_p_pos { raw_p } else { negate_proj(&raw_p) };
        let pi_q = if pred_q_pos { raw_q } else { negate_proj(&raw_q) };

        let (verdict_ok, detail) = match item.expect {
            LogicQaExpect::ValidImplies => {
                let viol = implies_violation(&pi_p, &pi_q);
                (viol < 0.08, format!("违背体积={:.4} => 必然成立", viol))
            }
            LogicQaExpect::InvalidFallacy => {
                let viol = implies_violation(&pi_p, &pi_q);
                let mut extra = String::new();
                if let Some(exp_sub) = item.expect_counterexample_sub {
                    ce_tot += 1;
                    let ces: Vec<String> = room
                        .find_counterexamples(&p_concept, &q_concept)
                        .into_iter()
                        .map(|x| x.0)
                        .collect();
                    if ces.iter().any(|c| c.contains(exp_sub)) { ce_ok += 1; }
                    extra = format!(" | 矩阵减法反例={:?}", ces);
                }
                (viol >= 0.60, format!("反例溢出={:.3}维 => 谬误拒推{}", viol, extra))
            }
            LogicQaExpect::Contradiction => {
                let vol = compatible_volume(&pi_p, &pi_q);
                (vol < 0.08, format!("交集体积={:.4}维 => 逻辑矛盾 ∅", vol))
            }
            LogicQaExpect::Compatible => {
                let vol = compatible_volume(&pi_p, &pi_q);
                (vol >= 0.60, format!("交集体积={:.3}维 => 允许相容共存", vol))
            }
        };
        if verdict_ok { qa_ok += 1; }
        if verdict_ok && both_pol_exact { strict_qa_ok += 1; }
        println!(
            "    {} [{}] 自动锚=({} , {}) | 前提E_neg={:.3}(词{:.2}+字{:.2}→{}) | 问句E_neg={:.3}(词{:.2}+字{:.2}→{})\n        => {}",
            if verdict_ok && both_pol_exact { "✓" } else { "✕" }, item.label,
            p_concept, q_concept,
            pe_tot, pe_tok, pe_chr, if pred_p_pos { "正Π" } else { "反I-Π" },
            qe_tot, qe_tok, qe_chr, if pred_q_pos { "正Π" } else { "反I-Π" },
            detail
        );
    }

    println!(
        "\n  [零概念表端到端总账] 自动抽边: TP={}/12, 过滤干扰 TN={}/4 (FP={}, FN={}) | 稀疏极性门={}/{} | 严格满分问答={}/10 (结论={}/10) | 自动反例={}/{} | 耗时={:.2}s 纯CPU",
        total_tp, total_tn, total_fp, total_fn, pol_ok, pol_tot, strict_qa_ok, qa_ok, ce_ok, ce_tot, t_all.elapsed().as_secs_f64()
    );
    assert_eq!(bridge_role.checksum(), bridge_ck, "0-bit freeze violated!");
    assert!(pol_gate.verify_frozen_0bit());
    assert!(total_tp >= 10 && total_fp == 0, "Unsupervised zero-concept-list extraction must cleanly find causal edges & reject distractors! (TP={}, FP={})", total_tp, total_fp);
    assert!(pol_ok == pol_tot, "Sparse ReLU² polarity gate must achieve crisp zero-dilution separation on ALL 20 clauses! ({}/{})", pol_ok, pol_tot);
    assert!(strict_qa_ok == 10 && ce_ok == ce_tot, "Strict both-polarity-exact multi-hop logic QA & automatic counterexamples must pass 10/10! (strict={}/10, ce={}/{})", strict_qa_ok, ce_ok, ce_tot);
}
