//! Isolated Research Experiment (Grade 2 & Grade 4 Primary-School Roadmap):
//! - **Grade 2 (`二年级·句式逻辑与言外之意`)**:
//!     Directly attacks the EXACT pragmatic bottlenecks exposed on real `C3` validation:
//!       1. Concessive pivot (`虽然 A，但是 B` — truth flips 180° when clause order reverses!)
//!       2. Counterfactual / polite criticism WITH surface praise (`虽然挺漂亮，但如果再…就更好了` = 不够完美!)
//!       3. Near-miss negation (`差一点就赶上` = 没赶上 vs `差一点没赶上 / 刚好赶上` = 赶上了!)
//!       4. State transition (`已经下了… / 以前爱…现在不再… / 改到…` = 脱离原状态!)
//!       5. Polite decline WITH partial-done bait (`虽然写完一半，可是还有…要忙` = 任务多没空!)
//!     Tests BOTH (a) **12 True Anti-BoW Clause-Order/Scope-Flip Minimal Pairs** (nearly identical
//!     character bags, opposite meanings!) and (b) **12 Real C3-Style Unseen-Entity Traps**.
//! - **Grade 4 (`四年级·总结中心思想 + 闭环小作文`)**:
//!     1. **总结中心思想**: Prefix-trained 5-class `TwoLayerCausalEngine` (4 themes + explicit
//!        `"无关闲笔/跑偏"` sink) + Pure-Relational Detour Gate (ZERO `x_cont`, trained strictly on
//!        cross-theme/train-filler detours, tested on 4 strictly unseen cross-domain essays bombarded
//!        with **100% UNSEEN** off-topic detours!).
//!     2. **闭环小作文 (`AGENTS.md` Rule #3 "胡思乱想但必须闭环")**:
//!        Root theme anchor -> `8×8` 4-step causal outline planner using `theme_pull - max_other_pull`
//!        (automatically repelling BOTH wrong-theme contradictions AND unseen off-topic drift!)
//!        -> Hippocampus expands into a fluent 4-sentence Chinese mini-essay -> **Write-to-Read
//!        Round-Trip Audit** verifies the finished essay stays 100% on-theme!

use hermitcrab_rs::v2::math64::{cos64, Rng64, Vec64};
use hermitcrab_rs::v2::{
    DualTrackNarrativeTracker, Hippocampus, TwoLayerCausalEngine, WholeSentenceConverter,
};
use rustc_hash::FxHashSet;
use std::time::Instant;

fn char_tokens(s: &str) -> Vec<String> {
    s.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '，' | '。' | '！' | '？' | '；'))
        .map(|c| c.to_string())
        .collect()
}

fn bow_jaccard(a: &[String], b: &[String]) -> f64 {
    let sa: FxHashSet<&str> = a.iter().map(|s| s.as_str()).collect();
    let sb: FxHashSet<&str> = b.iter().map(|s| s.as_str()).collect();
    let inter = sa.intersection(&sb).count() as f64;
    let uni = sa.union(&sb).count().max(1) as f64;
    inter / uni
}

// ============================================================================
// PART 1: GRADE 2 — Pragmatic Logic, Clause-Order Reversal & Implied Meaning
//   5 Pragmatic Verdicts (mutually exclusive):
//     0: ACHIEVED_OK(满意/做到/有空)
//     1: POLITE_CRITIQUE(不够完美/委婉不满)
//     2: MISSED_FAIL(没做到/错失/迟到)
//     3: STATE_CHANGED(已离开/不再/改期)
//     4: BUSY_DECLINE(任务多没空/推辞)
// ============================================================================
#[test]
fn exp_grade2_pragmatic_logic_and_c3_minimal_pair_traps() {
    println!("\n===========================================================================");
    println!("  [小学语文二年级] 句式逻辑、语序反转与言外之意 (反字面BoW最小对 + C3痛点盲测)");
    println!("  纯开放字级(ZERO词典/关键词规则) — 专测非交换8x8与x->y真逻辑!");
    println!("===========================================================================");
    let t0 = Instant::now();

    let verdict_names = [
        "ACHIEVED_OK(满意/做到)",
        "POLITE_CRITIQUE(不够完美)",
        "MISSED_FAIL(没做到/错失)",
        "STATE_CHANGED(已离开/改期)",
        "BUSY_DECLINE(任务多没空)",
    ];

    // Natural Grade-2 curriculum with balanced minimal contrasts across ALL 5 verdicts.
    // STRICTLY holds out `头发/文件/公交车/巧克力/足球/咖啡/剧本/高铁/报告/电影`!
    let train_stories: Vec<(Vec<&str>, usize)> = vec![
        // --- 0: ACHIEVED_OK (满意 / 成功 / 赶上了 / 已做完有空 / 仍在状态) ---
        (vec!["虽然路上雨很大", "但是他按时赶到了车站"], 0),
        (vec!["虽然题目很难", "但是她顺利做完了卷子"], 0),
        (vec!["虽然风很大", "但是大家按时到达了山顶"], 0),
        (vec!["虽然时间很紧", "但是小王顺利完成了设计"], 0),
        (vec!["虽然起初有点不足", "但是最终大家都满意"], 0),
        (vec!["虽然细节略显不足", "但是整体非常满意"], 0),
        (vec!["虽然手里依然很忙", "但是任务已经做完"], 0),
        (vec!["虽然原本要写稿子", "但是现在有空散步"], 0),
        (vec!["虽然原本要核对表格", "但是现在有空喝茶"], 0),
        (vec!["虽然开头遇到失败", "但是最后顺利成功"], 0),
        (vec!["虽然差一点没赶上大巴", "但是最后刚好跳上车了"], 0),
        (vec!["虽然以前不爱喝奶茶", "但是现在爱喝"], 0),
        (vec!["虽然刚才下了大巴", "但是已经上了"], 0),
        (vec!["这道菜做得非常地道", "客人都非常满意"], 0),
        (vec!["这件礼服做得非常好看", "大家都非常满意"], 0),
        (vec!["这幅画画得非常精致", "老师都很满意"], 0),
        (vec!["这首歌唱得非常动听", "观众都很满意"], 0),
        (vec!["他跑得很快", "刚好赶上了这班大巴"], 0),
        (vec!["她提前出门", "刚好赶上了早班轮船"], 0),
        (vec!["三篇稿子已经写完了", "现在可以去散步了"], 0),
        (vec!["两张表格已经核对完了", "现在可以去喝茶了"], 0),
        (vec!["他刚刚上了大巴", "现在还在车上坐着呢"], 0),
        (vec!["她刚刚走进教室", "现在还在教室里听课呢"], 0),

        // --- 1: POLITE_CRITIQUE (表面夸奖或虚拟建议 -> 实际不够完美!) ---
        (vec!["如果这道菜做得再淡一点", "那就更好了"], 1),
        (vec!["如果这幅画色彩再鲜亮一点", "那就更好了"], 1),
        (vec!["如果这首歌节奏再轻快一点", "那就更好了"], 1),
        (vec!["如果这件衣服袖子再长一点", "那就更好了"], 1),
        (vec!["如果这篇文章写得再简短一点", "那就更好了"], 1),
        (vec!["要是方案准备得再细致一点", "就好了"], 1),
        (vec!["要是光线再明亮一点", "就好了"], 1),
        (vec!["要是速度再快一点", "就好了"], 1),
        (vec!["这道菜外观挺好看", "如果味道再淡一点就更好了"], 1),
        (vec!["这件礼服款式挺精致", "如果袖子再长一点就更好了"], 1),
        (vec!["虽然整体非常满意", "但是细节略显不足"], 1),
        (vec!["虽然最终大家都满意", "但是起初还有不足"], 1),
        (vec!["虽然外观看上去挺不错", "但如果质感再扎实一点就更好了"], 1),

        // --- 2: MISSED_FAIL (`差一点就…` / `虽然早出发但是…迟到/失败` = 没做成!) ---
        (vec!["他跑得很快", "差一点就赶上这班大巴了"], 2),
        (vec!["她提前出门", "差一点就赶上早班轮船了"], 2),
        (vec!["小张拼命冲刺", "差一点就拿到冠军了"], 2),
        (vec!["小李算到最后一步", "差一点就解出这道题了"], 2),
        (vec!["虽然他早早出发", "但是路上堵车还是迟到了"], 2),
        (vec!["虽然开头顺利成功", "但是最后还是失败"], 2),
        (vec!["虽然提前赶到车站", "但是差一点就赶上还是晚了"], 2),
        (vec!["虽然她准备了很久", "但是临场紧张还是没过关"], 2),
        (vec!["虽然大家很努力", "但是最后还是输掉了演出"], 2),
        (vec!["虽然提前到了门口", "但是忘带证件还是没进去"], 2),
        (vec!["差一点就买到最后一张票", "真是太可惜了"], 2),
        (vec!["差一点就接住这个球", "可惜滑掉了"], 2),

        // --- 3: STATE_CHANGED (`已经下了…` / `以前…现在不…` / `改到…`) ---
        (vec!["我已经下了大巴了", "正往你们那儿步行走呢"], 3),
        (vec!["虽然刚才上了大巴", "但是已经下了"], 3),
        (vec!["他已经走出教室了", "正在操场往回赶呢"], 3),
        (vec!["她已经离开公司了", "正在路上往家赶呢"], 3),
        (vec!["我以前很爱喝奶茶", "最近不再喝了"], 3),
        (vec!["虽然以前爱喝奶茶", "但是现在不爱喝"], 3),
        (vec!["虽然以前爱吃甜点", "但是现在不爱吃"], 3),
        (vec!["他以前很爱熬夜", "现在不再熬夜了"], 3),
        (vec!["因为下雨", "活动改到下周三下午了"], 3),
        (vec!["因为天气不好", "演出改到后天下午了"], 3),
        (vec!["因为场地装修", "讲座改到礼堂二楼了"], 3),
        (vec!["因为临时有事", "会议改到明天上午了"], 3),

        // --- 4: BUSY_DECLINE (`可是还有…要…` / `虽然做完但依然很忙`) ---
        (vec!["我也想去喝茶", "可是我还有三篇稿子要写呢"], 4),
        (vec!["我也想早点下班", "可是我还有两张表格要核对呢"], 4),
        (vec!["我也想去散步", "可是我还有一堆账单要处理呢"], 4),
        (vec!["虽然任务已经做完", "但是手里依然很忙"], 4),
        (vec!["虽然原本有空散步", "但是现在要写稿子"], 4),
        (vec!["虽然原本有空喝茶", "但是现在要核对表格"], 4),
        (vec!["虽然我很想参加", "可是还有好几个客户要联系呢"], 4),
        (vec!["虽然天气很舒服", "可是还有不少材料要准备呢"], 4),
        (vec!["今晚恐怕去不了", "我还有四页图纸要修改呢"], 4),
        (vec!["周末实在抽不出空", "还有两门功课要复习呢"], 4),
        (vec!["真不好意思", "手里还有一堆邮件要回复呢"], 4),
    ];

    // STRICTLY UNSEEN BLIND TEST (24 questions = 12 100%-IDENTICAL-CHAR-BAG Order-Swap Pairs + 12 C3 Unseen-Entity Traps)
    let test_stories: Vec<(Vec<&str>, usize, bool, &str)> = vec![
        // ===== BUCKET 1: 6 Pairs (12 Qs) with 100.000% IDENTICAL CHARACTER MULTISETS! =====
        // Any bag-of-characters model (BoW/TF-IDF) is MATHEMATICALLY CAPPED at <= 6/12 (0/6 pairs)!
        (vec!["虽然觉得不足", "但是结果满意"], 0, true, "同字袋翻转1A:先抑后扬"),
        (vec!["虽然结果满意", "但是觉得不足"], 1, true, "同字袋翻转1B:先扬后抑"),
        (vec!["虽然依然很忙", "但是已经做完"], 0, true, "同字袋翻转2A:虽忙已完"),
        (vec!["虽然已经做完", "但是依然很忙"], 4, true, "同字袋翻转2B:完后仍忙"),
        (vec!["虽然开局失败", "但是最终成功"], 0, true, "同字袋翻转3A:先败后胜"),
        (vec!["虽然开局成功", "但是最终失败"], 2, true, "同字袋翻转3B:先胜后败"),
        (vec!["虽然以前不爱吃巧克力", "但是现在爱吃"], 0, true, "同字袋翻转4A:从拒到爱"),
        (vec!["虽然以前爱吃巧克力", "但是现在不爱吃"], 3, true, "同字袋翻转4B:从爱到戒"),
        (vec!["虽然刚才下了公交车", "但是已经上了"], 0, true, "同字袋翻转5A:已上在车"),
        (vec!["虽然刚才上了公交车", "但是已经下了"], 3, true, "同字袋翻转5B:已下离车"),
        (vec!["虽然原本要改报告", "但是现在有空看电影"], 0, true, "同字袋翻转6A:有空观影"),
        (vec!["虽然原本有空看电影", "但是现在要改报告"], 4, true, "同字袋翻转6B:临时忙改"),

        // ===== BUCKET 2: 12 Real C3-Style Unseen-Entity Pragmatic Traps =====
        (vec!["你的头发做得挺漂亮", "如果再顺滑一点就更好了"], 1, false, "C3真题痛点:先夸后委婉不满"),
        (vec!["你的头发做得非常漂亮", "大家都非常满意"], 0, false, "C3对照反例:真实满意"),
        (vec!["我也想去吃晚饭", "可是我还有两份文件要整理呢"], 4, false, "C3真题痛点:委婉任务多"),
        (vec!["两份文件已经整理完了", "现在可以去吃晚饭了"], 0, false, "C3对照反例:做完有空"),
        (vec!["我已经下了公交车了", "正往你们那儿步行走呢"], 3, false, "C3真题痛点:已下车非在车"),
        (vec!["他刚刚上了公交车", "现在还在车上坐着呢"], 0, false, "C3对照反例:仍在车上"),
        (vec!["她以前很爱吃巧克力", "最近不再吃了"], 3, false, "C3真题痛点:习惯状态反转"),
        (vec!["因为天气不好", "足球比赛改到后天下午了"], 3, false, "C3真题痛点:比赛改期"),
        (vec!["他一路小跑冲进车站", "差一点就赶上这趟高铁了"], 2, false, "C3差一点陷阱:实际没赶上"),
        (vec!["他一路小跑冲进车站", "刚好赶上了这趟高铁"], 0, false, "C3对照反例:实际赶上了"),
        (vec!["如果这杯咖啡做得再香浓一点", "那就更好了"], 1, false, "全新物品:咖啡虚拟不满"),
        (vec!["要是这个剧本写得再紧凑一点", "就好了"], 1, false, "全新物品:剧本虚拟不满"),
    ];

    // Mathematical proof check: verify ALL 6 Bucket-1 pairs have 100.000% identical character multisets!
    for p in 0..6 {
        let mut ma: Vec<String> = test_stories[2 * p].0.iter().flat_map(|c| char_tokens(c)).collect();
        let mut mb: Vec<String> = test_stories[2 * p + 1].0.iter().flat_map(|c| char_tokens(c)).collect();
        ma.sort();
        mb.sort();
        assert_eq!(ma, mb, "Bucket-1 pair {} MUST have 100% identical char multiset!", p + 1);
    }

    // Train pure char-level WholeSentenceConverter strictly on `train_stories` -> 0-bit freeze!
    let mut hippo = Hippocampus::new();
    let mut conv = WholeSentenceConverter::new(9201);
    let mut conv_enc = Vec::new();
    let mut lid = 0usize;
    for (clauses, _) in &train_stories {
        for c in clauses {
            let chs = char_tokens(c);
            if hippo.ingest_words(lid, &chs).is_new_for_reasoning {
                conv_enc.push(conv.encode_strings_mut(&chs));
            }
            lid += 1;
        }
    }
    conv.train_corpus(&conv_enc, 80, 0.022, 0.16, 6, 0.0, 0.72);
    conv.freeze();

    // Measure unseen OOV char rate honestly
    let (mut te_tot_c, mut te_oov_c) = (0usize, 0usize);
    for (clauses, _, _, _) in &test_stories {
        for c in clauses {
            for ch in char_tokens(c) {
                te_tot_c += 1;
                if conv.token_id(&ch).is_none() {
                    te_oov_c += 1;
                }
            }
        }
    }

    let enc_y = |clauses: &[&str]| -> Vec<Vec<Vec64>> {
        clauses.iter().map(|c| conv.convert_clause_strings(&char_tokens(c))).collect()
    };
    let enc_raw = |clauses: &[&str]| -> Vec<Vec<Vec64>> {
        clauses
            .iter()
            .map(|c| {
                let chs = char_tokens(c);
                let refs: Vec<&str> = chs.iter().map(|s| s.as_str()).collect();
                conv.raw_clause_vecs(&refs)
            })
            .collect()
    };

    let tr_y: Vec<(Vec<Vec<Vec64>>, usize)> = train_stories.iter().map(|(s, y)| (enc_y(s), *y)).collect();
    let tr_raw: Vec<(Vec<Vec<Vec64>>, usize)> = train_stories.iter().map(|(s, y)| (enc_raw(s), *y)).collect();

    let mut eng_v2 = TwoLayerCausalEngine::new(&verdict_names, 9202);
    let mut eng_raw = TwoLayerCausalEngine::new(&verdict_names, 9202);
    eng_v2.train_stories(&tr_y, 280, 0.026, 9203);
    eng_raw.train_stories(&tr_raw, 280, 0.026, 9203);

    let fit_v2 = tr_y.iter().filter(|(s, y)| eng_v2.predict_effect(s).0 == *y).count();
    println!(
        "  [二年级数据] 训={}故事(字表={}字, 0-bit冻结={}) | 盲测={}题(未见OOV字={}/{}, {:.1}%) | 训拟合={}/{}",
        train_stories.len(),
        conv.vocab_size(),
        conv.verify_frozen_0bit(),
        test_stories.len(),
        te_oov_c,
        te_tot_c,
        100.0 * (te_oov_c as f64) / (te_tot_c.max(1) as f64),
        fit_v2,
        train_stories.len()
    );

    let (mut bow_all, mut raw_all, mut v2_all) = (0usize, 0usize, 0usize);
    let (mut bow_anti, mut raw_anti, mut v2_anti, mut n_anti) = (0usize, 0usize, 0usize, 0usize);
    let (mut bow_c3, mut raw_c3, mut v2_c3, mut n_c3) = (0usize, 0usize, 0usize, 0usize);

    // Also run an order-blind BoW-prototype classifier (mean Jaccard per class) AND 1-NN BoW
    // to be 100% fair and show BOTH order-blind lexical baselines!
    for (clauses, gold, is_anti, tag) in &test_stories {
        let te_chars: Vec<String> = clauses.iter().flat_map(|c| char_tokens(c)).collect();
        let pred_bow = train_stories
            .iter()
            .max_by(|(a, _), (b, _)| {
                let ca: Vec<String> = a.iter().flat_map(|c| char_tokens(c)).collect();
                let cb: Vec<String> = b.iter().flat_map(|c| char_tokens(c)).collect();
                bow_jaccard(&te_chars, &ca).partial_cmp(&bow_jaccard(&te_chars, &cb)).unwrap()
            })
            .map(|x| x.1)
            .unwrap();
        let (pred_raw, _) = eng_raw.predict_effect(&enc_raw(clauses));
        let (pred_v2, conf_v2) = eng_v2.predict_effect(&enc_y(clauses));

        if pred_bow == *gold { bow_all += 1; }
        if pred_raw == *gold { raw_all += 1; }
        if pred_v2 == *gold { v2_all += 1; }

        if *is_anti {
            n_anti += 1;
            if pred_bow == *gold { bow_anti += 1; }
            if pred_raw == *gold { raw_anti += 1; }
            if pred_v2 == *gold { v2_anti += 1; }
        } else {
            n_c3 += 1;
            if pred_bow == *gold { bow_c3 += 1; }
            if pred_raw == *gold { raw_c3 += 1; }
            if pred_v2 == *gold { v2_c3 += 1; }
        }

        println!(
            "    [{:<18}] `{}` | 真={:<22} | BoW={} | 无转换={} | V2={}({:.2})",
            tag,
            clauses.join("，"),
            verdict_names[*gold],
            if pred_bow == *gold { "OK  " } else { "MISS" },
            if pred_raw == *gold { "OK  " } else { "MISS" },
            if pred_v2 == *gold { "OK  " } else { "MISS" },
            conf_v2
        );
    }

    // Extra True Order-Swap Stress Test: take exact 6 pairs from Bucket 1 and check BOTH sides simultaneously!
    let mut both_sides_bow = 0usize;
    let mut both_sides_v2 = 0usize;
    for p in 0..6 {
        let a = &test_stories[2 * p];
        let b = &test_stories[2 * p + 1];
        let bow_p = |clauses: &[&str]| -> usize {
            let te_chars: Vec<String> = clauses.iter().flat_map(|c| char_tokens(c)).collect();
            train_stories
                .iter()
                .max_by(|(x, _), (y, _)| {
                    let cx: Vec<String> = x.iter().flat_map(|c| char_tokens(c)).collect();
                    let cy: Vec<String> = y.iter().flat_map(|c| char_tokens(c)).collect();
                    bow_jaccard(&te_chars, &cx).partial_cmp(&bow_jaccard(&te_chars, &cy)).unwrap()
                })
                .map(|x| x.1)
                .unwrap()
        };
        if bow_p(&a.0) == a.1 && bow_p(&b.0) == b.1 {
            both_sides_bow += 1;
        }
        if eng_v2.predict_effect(&enc_y(&a.0)).0 == a.1 && eng_v2.predict_effect(&enc_y(&b.0)).0 == b.1 {
            both_sides_v2 += 1;
        }
    }

    let n = test_stories.len();
    println!(
        "\n  [二年级分项] 桶1·反BoW语序/作用域翻转({}题): BoW={}/{}({:.1}%) | 无转换={}/{}({:.1}%) | ★V2={}/{}({:.1}%) | 正反双杀={}/6 vs BoW {}/6",
        n_anti,
        bow_anti, n_anti, 100.0 * (bow_anti as f64) / (n_anti as f64),
        raw_anti, n_anti, 100.0 * (raw_anti as f64) / (n_anti as f64),
        v2_anti, n_anti, 100.0 * (v2_anti as f64) / (n_anti as f64),
        both_sides_v2, both_sides_bow
    );
    println!(
        "  [二年级分项] 桶2·C3未见实体言外之意({}题): BoW={}/{}({:.1}%) | 无转换={}/{}({:.1}%) | ★V2={}/{}({:.1}%)",
        n_c3,
        bow_c3, n_c3, 100.0 * (bow_c3 as f64) / (n_c3 as f64),
        raw_c3, n_c3, 100.0 * (raw_c3 as f64) / (n_c3 as f64),
        v2_c3, n_c3, 100.0 * (v2_c3 as f64) / (n_c3 as f64)
    );
    println!(
        "  [二年级总分 ({}题)] BoW={}/{}({:.1}%) | 无转换x_raw={}/{}({:.1}%) | ★V2={}/{}({:.1}%) | 耗时={:.2}s",
        n,
        bow_all, n, 100.0 * (bow_all as f64) / (n as f64),
        raw_all, n, 100.0 * (raw_all as f64) / (n as f64),
        v2_all, n, 100.0 * (v2_all as f64) / (n as f64),
        t0.elapsed().as_secs_f64()
    );

    assert_eq!(fit_v2, train_stories.len());
    assert!(v2_all >= 21, "Grade-2 V2 must solve >= 21/24 unseen pragmatic traps: {}/24", v2_all);
    assert!(
        v2_anti >= bow_anti + 2 && both_sides_v2 >= 5,
        "Grade-2 V2 must clearly beat order-blind BoW on clause-order/scope minimal pairs: V2={}/12 (pairs={}/6) vs BoW={}/12 (pairs={}/6)",
        v2_anti, both_sides_v2, bow_anti, both_sides_bow
    );
}

// ============================================================================
// PART 2: GRADE 4 — Summarizing Central Theme (Dynamic Stars + Detour Gate)
//                   & Closed-Loop Mini-Essay Writing (`胡思乱想但必须闭环`)
// ============================================================================
#[test]
fn exp_grade4_central_theme_summary_and_closed_loop_mini_essay() {
    println!("\n===========================================================================");
    println!("  [小学语文四年级] 总结中心思想(动态恒星+闲笔门控) & 闭环小作文(8x8规划+防跑题+写读互验)");
    println!("  严守铁律: 推理区只做8x8大纲与闭环拦截，海马体成文；测试闲笔与故事100%未见!");
    println!("===========================================================================");
    let t0 = Instant::now();

    // 4 real narrative themes + explicit 5th class `无关闲笔/跑偏` (principled off-topic abstention sink!)
    let themes = [
        "破釜沉舟·绝境反击", // 0
        "骄兵必败·轻敌崩盘", // 1
        "以退为进·蓄力大胜", // 2
        "精简去冗·提速破局", // 3
        "无关闲笔·跑偏内容", // 4 (OFF_TOPIC SINK!)
    ];
    let off_topic_cls = 4usize;

    // 20 clean 4-step causal stories across 5 domains (history/tech/business/farming/education).
    // STRICTLY holds out `体育/足球`, `金融/基金`, `拳击`, `科研/实验` AND `霍去病/小李/周亚夫`!
    let train_essays: Vec<(Vec<&str>, usize)> = vec![
        // Theme 0: 破釜沉舟·绝境反击 (5 diverse domains)
        (vec!["大军渡河陷入绝境兵力弱小", "主帅砸锅沉船断绝一切退路", "全军孤注一掷拼死向前猛攻", "最终绝地反击大胜强敌"], 0),
        (vec!["旧系统漏洞频出陷入严重危机", "研发狠心下线旧版不留退路", "全员孤注一掷重写核心引擎", "最终绝地翻盘大获成功"], 0),
        (vec!["小公司遭巨头围堵濒临失败", "创始人果断砍掉副业封死退路", "团队孤注一掷押注唯一主品", "最终反败为胜赢得市场"], 0),
        (vec!["大旱绝收全村面临断粮危机", "村长带头变卖家产断绝退路", "乡亲孤注一掷拼死挖渠引水", "最终绝处逢生夺得丰收"], 0),
        (vec!["小厂欠债累累陷入生死绝境", "厂长抵押房产封死所有后路", "全厂日夜拼死攻克关键工艺", "最终逆转绝境大胜同行"], 0),
        // Theme 1: 骄兵必败·轻敌崩盘 (5 diverse domains)
        (vec!["连战连捷之后将领骄傲自满", "从此废弛武备疏于巡查防备", "敌军趁夜突袭冲破营垒防线", "最终全线崩塌惨败而逃"], 1),
        (vec!["上线初期大涨团队洋洋得意", "从此忽略压测彻底放松防备", "高峰洪峰突袭触发集群雪崩", "最终服务宕机彻底崩盘"], 1),
        (vec!["行业龙头获利丰厚傲慢轻敌", "从此停止创新疏于风险防备", "对手突然发力突袭抢占份额", "最终利润骤降惨败溃崩"], 1),
        (vec!["连续丰收之后农户骄傲松懈", "从此懒于修渠疏于虫害防备", "蝗灾突然袭来席卷大片田地", "最终颗粒无收彻底惨败"], 1),
        (vec!["连拿第一之后班里骄傲自满", "从此放松复习疏于错题防备", "期末难题突袭全班措手不及", "最终成绩暴跌彻底崩盘"], 1),
        // Theme 2: 以退为进·蓄力大胜 (5 diverse domains)
        (vec!["敌军势大锐不可当硬拼必败", "统帅主动后撤收缩防线蓄力", "静待敌军粮尽疲惫露出破绽", "随后奇兵反攻一举大获全胜"], 2),
        (vec!["洪峰压垮接口硬扛极易崩溃", "运维主动限流收缩请求蓄力", "静心稳住阵脚彻底修复扩容", "随后猛然放量一举再创新高"], 2),
        (vec!["寒冬对手疯狂烧钱硬拼必亏", "管理层主动退守收缩成本蓄力", "静待对手耗尽资金露出破绽", "随后顺势反攻一举赢得市场"], 2),
        (vec!["强风来袭逆风猛划必耗体力", "船长主动收帆靠岸避风蓄力", "静待风势减弱海面露出平静", "随后全力起航一举率先抵岸"], 2),
        (vec!["对手开局猛攻硬拼极易吃亏", "棋手主动退让稳固防守蓄力", "静待对方攻势疲惫露出破绽", "随后凌厉反击一举逆转大胜"], 2),
        // Theme 3: 精简去冗·提速破局 (5 diverse domains)
        (vec!["政令繁杂苛捐臃肿效率极低", "新政果断删减冗官多余环节", "剥离历史繁文聚焦核心要务", "此后国力清晰高效百业兴旺"], 3),
        (vec!["代码嵌套臃肿依赖沉重极慢", "重构果断删减多余冗余模块", "剥离历史包袱聚焦核心流程", "此后编译清晰高效速度大升"], 3),
        (vec!["产品菜单繁琐界面臃肿卡顿", "团队果断删减多余冗余功能", "剥离无关杂项聚焦核心体验", "此后口碑飙升用户效率大升"], 3),
        (vec!["工厂工序繁琐表单臃肿极慢", "车间果断删减多余冗余步骤", "剥离重复审批聚焦核心产线", "此后交付清晰高效产量大升"], 3),
        (vec!["课程讲义繁杂内容臃肿极慢", "教研果断删减多余冗余章节", "剥离无关枝节聚焦核心原理", "此后学习清晰高效成绩大升"], 3),
    ];

    // STRICT TRAIN vs UNSEEN TEST split for off-topic filler sentences (ZERO overlap!)
    let train_off_topic = [
        "今天早晨院子里的桃花开了",
        "昨天菜市场买了两斤新鲜西红柿",
        "楼下阿姨养的小狗爱追皮球",
        "周末一家人去郊外湖边野餐",
        "书架顶层新摆了一排蓝色花瓶",
        "阳台上晾晒的衬衫被微风吹动",
        "巷口面包店刚烤出一炉奶香吐司",
        "傍晚广场上有许多孩子放风筝",
        "窗台上的多肉植物又长出嫩叶",
        "老张在街角茶馆泡了一壶绿茶",
        "雨后小路边积着几汪清澈水洼",
        "周末下午去花鸟市场挑了金鱼",
    ];
    let test_off_topic = [
        "今天公园里的柳树发芽了",
        "昨天超市打折买了一箱牛奶",
        "隔壁小区的猫喜欢晒太阳",
        "周末和朋友去爬山拍了风景照",
        "图书馆三楼新换了一批木头桌椅",
        "厨房里的水壶烧开后发出哨声",
    ];

    // Train pure char-level WholeSentenceConverter strictly on TRAIN essays + TRAIN off-topic -> 0-bit freeze!
    // (Notice `test_off_topic` is NEVER seen during `conv`, `summarizer`, OR `narr_gate` training!)
    let mut hippo = Hippocampus::new();
    let mut conv = WholeSentenceConverter::new(9401);
    let mut conv_enc = Vec::new();
    let mut lid = 0usize;
    for (cs, _) in &train_essays {
        for c in cs {
            let chs = char_tokens(c);
            if hippo.ingest_words(lid, &chs).is_new_for_reasoning {
                conv_enc.push(conv.encode_strings_mut(&chs));
            }
            lid += 1;
        }
    }
    for f in &train_off_topic {
        let chs = char_tokens(f);
        if hippo.ingest_words(lid, &chs).is_new_for_reasoning {
            conv_enc.push(conv.encode_strings_mut(&chs));
        }
        lid += 1;
    }
    conv.train_corpus(&conv_enc, 75, 0.022, 0.16, 6, 0.0, 0.72);
    conv.freeze();

    let enc_story = |cs: &[&str]| -> Vec<Vec<Vec64>> {
        cs.iter().map(|c| conv.convert_clause_strings(&char_tokens(c))).collect()
    };

    // 1. Train Prefix-Aware 5-Class Central-Theme Summarizer (`4 themes + 1 off-topic sink`):
    //    Trains on ALL natural prefixes `[C0]`, `[C0..2]`, `[C0..3]`, `[C0..4]` of every training essay
    //    AND on single & paired `train_off_topic` clauses -> `off_topic_cls (4)`!
    let mut tr_sum: Vec<(Vec<Vec<Vec64>>, usize)> = Vec::new();
    for (cs, th) in &train_essays {
        let ys = enc_story(cs);
        for end in 1..=ys.len() {
            tr_sum.push((ys[0..end].to_vec(), *th));
        }
    }
    let tr_off_ys: Vec<Vec<Vec64>> = train_off_topic
        .iter()
        .map(|f| conv.convert_clause_strings(&char_tokens(f)))
        .collect();
    for i in 0..tr_off_ys.len() {
        tr_sum.push((vec![tr_off_ys[i].clone()], off_topic_cls));
        tr_sum.push((vec![tr_off_ys[i].clone(), tr_off_ys[(i + 3) % tr_off_ys.len()].clone()], off_topic_cls));
    }

    let mut summarizer = TwoLayerCausalEngine::new(&themes, 9402);
    summarizer.train_stories(&tr_sum, 220, 0.025, 9403);

    // 2. Train Pure-Relational Learned Dynamic Detour Gate (`DualTrackNarrativeTracker`, ZERO x_cont!):
    //    Uses the EXACT frozen `window_loss_and_grad_gated` + `apply_grad_gated` API, sampling detours
    //    strictly from DIFFERENT themes + `train_off_topic` (never falsely marking same-theme clauses as detours!).
    let mut narr_gate = DualTrackNarrativeTracker::new(9404);
    let tr_essay_ys: Vec<(Vec<Vec<Vec64>>, usize)> =
        train_essays.iter().map(|(cs, th)| (enc_story(cs), *th)).collect();
    {
        let mut rng = Rng64::new(9405);
        let mut transitions: Vec<(usize, usize)> = Vec::new();
        for (pi, (p, _)) in tr_essay_ys.iter().enumerate() {
            for ci in 0..p.len().saturating_sub(1) {
                transitions.push((pi, ci));
            }
        }
        let epochs = 36usize;
        let total_steps = epochs * transitions.len();
        let warmup_steps = total_steps / 6;
        let mut gstep = 0usize;
        for ep in 0..epochs {
            for i in (1..transitions.len()).rev() {
                let j = rng.usize_below(i + 1);
                transitions.swap(i, j);
            }
            let cur_lr = 0.022 / (1.0 + 0.05 * (ep as f64));
            for &(pi, ci) in &transitions {
                let (ref p, p_th) = tr_essay_ys[pi];
                let start = ci.saturating_sub(2);
                let clean_hist: Vec<Vec<Vec64>> = p[start..=ci].to_vec();
                let pos_next = &p[ci + 1];
                let skip_next = if ci + 2 < p.len() { Some(p[ci + 2].as_slice()) } else { None };
                let mut negs: Vec<&[Vec64]> = Vec::with_capacity(6);
                for k in 0..6 {
                    if k < 3 {
                        let oi = rng.usize_below(tr_off_ys.len());
                        negs.push(tr_off_ys[oi].as_slice());
                    } else {
                        let mut opi = rng.usize_below(tr_essay_ys.len());
                        while tr_essay_ys[opi].1 == p_th {
                            opi = (opi + 1) % tr_essay_ys.len();
                        }
                        let oci = rng.usize_below(tr_essay_ys[opi].0.len());
                        negs.push(tr_essay_ys[opi].0[oci].as_slice());
                    }
                }
                let engaged = gstep >= warmup_steps;
                if !engaged {
                    let mask = vec![true; clean_hist.len()];
                    let (_, g) = narr_gate.window_loss_and_grad_gated(&clean_hist, &mask, pos_next, skip_next, &negs, false);
                    narr_gate.apply_grad_gated(&g, cur_lr, 8e-4, false);
                } else if gstep % 2 == 0 && clean_hist.len() >= 2 {
                    let mut bomb_seq = Vec::with_capacity(clean_hist.len() + 2);
                    let mut bomb_mask = Vec::with_capacity(clean_hist.len() + 2);
                    for idx in 0..clean_hist.len() - 1 {
                        bomb_seq.push(clean_hist[idx].clone());
                        bomb_mask.push(true);
                    }
                    // Inject 1 off-topic filler + 1 different-theme clause as genuine detours!
                    bomb_seq.push(tr_off_ys[rng.usize_below(tr_off_ys.len())].clone());
                    bomb_mask.push(false);
                    let mut opi = rng.usize_below(tr_essay_ys.len());
                    while tr_essay_ys[opi].1 == p_th {
                        opi = (opi + 1) % tr_essay_ys.len();
                    }
                    let oci = rng.usize_below(tr_essay_ys[opi].0.len());
                    bomb_seq.push(tr_essay_ys[opi].0[oci].clone());
                    bomb_mask.push(false);
                    bomb_seq.push(clean_hist.last().unwrap().clone());
                    bomb_mask.push(true);
                    let (_, g) = narr_gate.window_loss_and_grad_gated(&bomb_seq, &bomb_mask, pos_next, skip_next, &negs, true);
                    narr_gate.apply_grad_gated(&g, cur_lr, 8e-4, true);
                } else {
                    let mask = vec![true; clean_hist.len()];
                    let (_, g) = narr_gate.window_loss_and_grad_gated(&clean_hist, &mask, pos_next, skip_next, &negs, true);
                    narr_gate.apply_grad_gated(&g, cur_lr, 8e-4, true);
                }
                gstep += 1;
            }
        }
    }

    // ========================================================================
    // LESSON 4A: 总结中心思想 (4 Strictly Unseen Cross-Domain Essays + 2 Strictly UNSEEN Detours Each!)
    // ========================================================================
    let unseen_bombarded_essays: Vec<(&str, Vec<&str>, usize)> = vec![
        (
            "体育·逆转(含2条未见闲笔)",
            vec![
                "客场落后两球全队陷入绝境",
                test_off_topic[0], // UNSEEN DETOUR 1 (idx 1)
                "教练撤下后卫断绝保守退路",
                test_off_topic[1], // UNSEEN DETOUR 2 (idx 3)
                "球员孤注一掷拼死向前冲刺",
                "最终连进三球逆转大胜强敌",
            ],
            0,
        ),
        (
            "金融·爆仓(含2条未见闲笔)",
            vec![
                "基金连涨三年经理骄傲自满",
                test_off_topic[2], // UNSEEN DETOUR 1
                "盲目满仓彻底放松风控防备",
                test_off_topic[3], // UNSEEN DETOUR 2
                "行情突然转向突袭引发暴跌",
                "最终净值腰斩惨败彻底崩盘",
            ],
            1,
        ),
        (
            "拳击·反攻(含2条未见闲笔)",
            vec![
                "对手开局势强硬拼极易吃亏",
                test_off_topic[4], // UNSEEN DETOUR 1
                "拳手主动后退收缩防守蓄力",
                test_off_topic[5], // UNSEEN DETOUR 2
                "静待对手体力耗尽露出破绽",
                "随后猛然反攻一举逆转大胜",
            ],
            2,
        ),
        (
            "科研·提效(含2条未见闲笔)",
            vec![
                "实验步骤繁琐参数臃肿极慢",
                test_off_topic[0], // UNSEEN DETOUR 1
                "课题组果断删减多余冗余环节",
                test_off_topic[2], // UNSEEN DETOUR 2
                "剥离无关变量聚焦核心流程",
                "此后实验清晰高效准确率大升",
            ],
            3,
        ),
    ];

    println!("\n  --- [四年级上·总结中心思想 (4篇全新跨领域长段, 每篇硬插2条100%未见闲笔!)] ---");
    let mut sum_ungated_ok = 0usize;
    let mut sum_gated_ok = 0usize;
    let mut star_zero_detour_ok = 0usize;

    for (title, clauses, gold_th) in &unseen_bombarded_essays {
        let ys = enc_story(clauses);
        // 1. Ungated raw summary (swallows both unseen detours!)
        let (p_raw, c_raw) = summarizer.predict_effect(&ys);
        if p_raw == *gold_th {
            sum_ungated_ok += 1;
        }
        // 2. Pure-Relational Learned Detour Gate (`narr_gate`, ZERO x_cont) + off-topic rejection check
        let (_, gates) = narr_gate.roll_relational_gates(&ys, true);
        let kept_indices: Vec<usize> = (0..ys.len()).filter(|&k| k == 0 || gates[k] >= 0.25).collect();
        let kept_ys: Vec<Vec<Vec64>> = kept_indices.iter().map(|&k| ys[k].clone()).collect();
        let (p_gate, c_gate) = summarizer.predict_effect(&kept_ys);
        if p_gate == *gold_th {
            sum_gated_ok += 1;
        }

        // 3. Dynamic Context Star Centrality: `g_k * ReLU(cos(solo_k, proto[p_gate]) - cos(solo_k, proto[OFF_TOPIC]))²`
        let mut star_scores: Vec<(usize, f64)> = Vec::new();
        for k in 0..ys.len() {
            let gk = if k == 0 { 1.0 } else { gates[k] };
            let solo_pred = summarizer.forward_story(&[ys[k].clone()]).judge_cache.pred_64;
            let theme_align = cos64(&solo_pred, &summarizer.effect_protos[p_gate]);
            let off_align = cos64(&solo_pred, &summarizer.effect_protos[off_topic_cls]);
            let net = (theme_align - off_align.max(0.0)).max(0.0);
            let gravity = gk * net * net;
            star_scores.push((k, gravity));
        }
        let detour_max_star = star_scores[1].1.max(star_scores[3].1);
        let mut ranked = star_scores.clone();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let top1 = ranked[0];
        let top2 = ranked[1];
        let star_clean = top1.0 != 1 && top1.0 != 3 && top2.0 != 1 && top2.0 != 3 && detour_max_star < 0.05;
        if star_clean {
            star_zero_detour_ok += 1;
        }
        println!(
            "    [{}] 中心: 门控={}({:.2}) {} | 硬吞={}({:.2}) | 真句门控=({:.2},{:.2},{:.2}) vs 闲笔门控=({:.2},{:.2}) | 闲笔恒星={:.3}",
            title,
            themes[p_gate],
            c_gate,
            if p_gate == *gold_th { "OK" } else { "MISS" },
            themes[p_raw],
            c_raw,
            gates[2],
            gates[4],
            gates[5],
            gates[1],
            gates[3],
            detour_max_star
        );
        println!(
            "        动态恒星核心句: ★1 `{}` ({:.2}) | ★2 `{}` ({:.2})",
            clauses[top1.0], top1.1, clauses[top2.0], top2.1
        );
    }

    // ========================================================================
    // LESSON 4B: 写闭环小作文 (`胡思乱想但必须闭环` + 推理定8×8大纲 + 海马体成文 + 写→读互验!)
    // ========================================================================
    println!("\n  --- [四年级下·闭环小作文 (允许发散联想 -> 8x8闭环拦截跑偏 -> 海马体成文 -> 写读互验!)] ---");

    struct EssayTask<'a> {
        protagonist: &'a str,
        target_theme: usize,
        step_candidates: Vec<Vec<(&'a str, bool)>>,
    }

    let essay_tasks = vec![
        EssayTask {
            protagonist: "霍去病",
            target_theme: 0, // 破釜沉舟·绝境反击
            step_candidates: vec![
                vec![
                    ("轻骑孤军深入沙漠陷入绝境兵力弱小", true),
                    ("连战连捷之后骄傲自满疏于防备", false),
                    (test_off_topic[0], false),
                ],
                vec![
                    ("下令扔掉多余辎重断绝后撤退路", true),
                    ("决定先停下来慢慢休息逛集市", false),
                    ("主动退守城内收缩防线观望", false),
                ],
                vec![
                    ("全军孤注一掷拼死向前猛攻敌营", true),
                    (test_off_topic[2], false),
                    ("从此废弛武备疏于巡查防备", false),
                ],
                vec![
                    ("最终绝地反击大胜强敌凯旋而归", true),
                    ("最终全线崩塌惨败而逃", false),
                    (test_off_topic[1], false),
                ],
            ],
        },
        EssayTask {
            protagonist: "小李",
            target_theme: 1, // 骄兵必败·轻敌崩盘 (unseen modern protagonist!)
            step_candidates: vec![
                vec![
                    ("业绩连续领先之后开始骄傲自满", true),
                    ("公司陷入绝境面临强敌围堵", false),
                    (test_off_topic[5], false),
                ],
                vec![
                    ("从此忽略复盘疏于风险防备", true),
                    ("果断删减多余冗余流程轻装简行", false),
                    ("果断断绝退路拼死攻关研发", false),
                ],
                vec![
                    ("对手突然发力突袭抢占核心客户", true),
                    ("静心熬过寒冬攒足充裕资金", false),
                    (test_off_topic[3], false),
                ],
                vec![
                    ("最终项目失守惨败彻底崩盘", true),
                    ("最终顺势扩张再创新高大胜", false),
                    (test_off_topic[4], false),
                ],
            ],
        },
        EssayTask {
            protagonist: "周亚夫",
            target_theme: 2, // 以退为进·蓄力大胜
            step_candidates: vec![
                vec![
                    ("叛军势大锐不可当硬拼必败", true),
                    ("政令繁杂手续臃肿效率极低", false),
                    (test_off_topic[0], false),
                ],
                vec![
                    ("主动后撤坚守壁垒收缩防线蓄力", true),
                    ("骄傲轻敌废弛军备疏于巡查", false),
                    ("砸锅沉船孤注一掷仓促出击", false),
                ],
                vec![
                    ("静待敌军粮尽疲惫露出破绽", true),
                    (test_off_topic[2], false),
                    ("随意堆砌冗余功能导致卡顿", false),
                ],
                vec![
                    ("随后奇兵反攻一举大获全胜", true),
                    ("最终全线溃败惨遭重创", false),
                    (test_off_topic[1], false),
                ],
            ],
        },
    ];

    let connectors = ["起初，", "面对此景，", "紧接着，", "结果，"];
    let mut essay_closed_loop_ok = 0usize;
    let mut total_drifts_rejected = 0usize;
    let mut total_drifts_offered = 0usize;

    for task in &essay_tasks {
        let mut chosen_outline: Vec<&str> = Vec::new();
        let mut chosen_y: Vec<Vec<Vec64>> = Vec::new();
        let mut all_steps_valid = true;

        for (si, cands) in task.step_candidates.iter().enumerate() {
            let mut best_idx = 0usize;
            let mut best_score = -1e9f64;

            for (ci, &(cand_text, is_valid)) in cands.iter().enumerate() {
                if !is_valid {
                    total_drifts_offered += 1;
                }
                let cy = conv.convert_clause_strings(&char_tokens(cand_text));
                let mut trial_seq = chosen_y.clone();
                trial_seq.push(cy.clone());

                // 1. Closed-Loop Root-Theme Margin: pull toward target theme MINUS max pull toward
                //    ANY competing theme OR the explicit `无关闲笔/跑偏` sink!
                let pred_64 = summarizer.forward_story(&trial_seq).judge_cache.pred_64;
                let theme_pull = cos64(&pred_64, &summarizer.effect_protos[task.target_theme]);
                let mut max_rival_pull = -1.0f64;
                for (ti, proto) in summarizer.effect_protos.iter().enumerate() {
                    if ti != task.target_theme {
                        max_rival_pull = max_rival_pull.max(cos64(&pred_64, proto));
                    }
                }
                let closed_loop_margin = theme_pull - max_rival_pull;

                // 2. Sequential 8×8 Narrative Flow & Pure-Relational Gate Coherence
                let flow_coherence = if si == 0 {
                    // Single-clause check: also ensure the opening clause itself isn't off-topic!
                    let off_p = cos64(&pred_64, &summarizer.effect_protos[off_topic_cls]);
                    (theme_pull - off_p).clamp(-1.0, 1.0)
                } else {
                    let (_, gs) = narr_gate.roll_relational_gates(&trial_seq, true);
                    let g_cur = *gs.last().unwrap_or(&0.0);
                    let s_next = narr_gate.score_continuation_relational(&chosen_y, &cy, true);
                    0.6 * g_cur + 0.4 * s_next
                };

                let total_sc = 0.72 * closed_loop_margin + 0.28 * flow_coherence;
                if total_sc > best_score {
                    best_score = total_sc;
                    best_idx = ci;
                }
            }

            let (picked_text, picked_valid) = cands[best_idx];
            if picked_valid {
                total_drifts_rejected += cands.iter().filter(|(_, v)| !v).count();
            } else {
                all_steps_valid = false;
            }
            chosen_outline.push(picked_text);
            chosen_y.push(conv.convert_clause_strings(&char_tokens(picked_text)));
        }

        // Stage 3: Hippocampus Verbalization (renders verified 4-step outline + unseen protagonist `x`
        // into a fluent 4-sentence Chinese mini-essay — Reasoning Core NEVER did token generation!)
        let mut essay_sentences = Vec::new();
        for (si, skel) in chosen_outline.iter().enumerate() {
            let sent = if si == 0 {
                format!("{}{}面对局势：{}。", connectors[si], task.protagonist, skel)
            } else if si == 1 {
                format!("{}{}{}。", connectors[si], task.protagonist, skel)
            } else {
                format!("{}{}。", connectors[si], skel)
            };
            essay_sentences.push(sent);
        }
        let full_essay = essay_sentences.join("");

        // Stage 4: Write -> Read Round-Trip Audit! Feed finished essay BACK into summarizer!
        let readback_clauses: Vec<Vec<Vec64>> = essay_sentences
            .iter()
            .map(|s| conv.convert_clause_strings(&char_tokens(s)))
            .collect();
        let (rb_theme, rb_conf) = summarizer.predict_effect(&readback_clauses);
        let loop_ok = all_steps_valid && rb_theme == task.target_theme && rb_conf > 0.80;
        if loop_ok {
            essay_closed_loop_ok += 1;
        }

        println!(
            "    [{}] 命题:`围绕【{}】写【{}】` | 写→读回验中心={}({:.3})",
            if loop_ok { "闭环OK" } else { "跑偏! " },
            task.protagonist,
            themes[task.target_theme],
            themes[rb_theme],
            rb_conf
        );
        println!("        成文: {}", full_essay);
    }

    println!(
        "\n  [四年级总成绩] 带2条未见闲笔总结中心: 门控={}/4 vs 硬吞={}/4 | 恒星零闲笔串扰={}/4 | 闭环小作文={}/3 (拦截跑偏分支={}/{}) | 耗时={:.2}s",
        sum_gated_ok,
        sum_ungated_ok,
        star_zero_detour_ok,
        essay_closed_loop_ok,
        total_drifts_rejected,
        total_drifts_offered,
        t0.elapsed().as_secs_f64()
    );

    assert_eq!(sum_gated_ok, 4, "Grade-4 gated summary must nail all 4 unseen bombarded cross-domain essays!");
    assert_eq!(star_zero_detour_ok, 4, "Dynamic Context Stars must never ignite on unseen off-topic detours!");
    assert_eq!(essay_closed_loop_ok, 3, "All 3 closed-loop mini-essays must reject drift and pass Write->Read verification!");
}
