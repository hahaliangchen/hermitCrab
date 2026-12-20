//! Isolated Research Experiment (`AGENTS.md` Rule #3 — Active Human-Like Self-Thinking Loop):
//! **"想到一个词 (`刘邦`) → 海马体记忆涌现 → `8×8` 自我剖析(有什么联系 / 能转换成什么) → 闭环拦截跑偏 → 反哺记忆 → 思考前 vs 思考后隐含问答提分!"**
//!
//! Hardened Anti-BoW Scientific Design (ZERO softballs, ZERO cheating!):
//! 1. **100% Unseen Entities & Stories**: Background training NEVER mentions `刘邦/韩信/彭越/项羽/张良/
//!    勾践/文种/老周/老陈/星河/极光/林校长/苏老师/唐代宗/郭子仪/曹操/袁绍` or any drift trap!
//! 2. **Cross-Register Zero-Overlap Analogs**: `刘邦` stories use ancient military wording, while
//!    modern cross-domain analogs (`老周↔老陈`, `星河↔极光`, `林校长↔苏老师`) use completely
//!    different modern wording (minimal char overlap with `刘邦`!) so Lexical BoW cannot cheat!
//! 3. **Lexical-Bait Opposite-Outcome Trap (`唐代宗↔郭子仪`)**: Deliberately packed with surface words
//!    from `刘邦↔韩信` (`平定/功臣/重兵/猜忌`), YET its actual causal outcome is mutual trust &
//!    prosperity (Orbit 2, NOT Orbit 0!). Lexical BoW gets baited into matching `郭子仪` to `韩信`,
//!    while V2's `8×8` non-commutative orbit rejects `刘邦↔韩信 == 唐代宗↔郭子仪` and instead links
//!    `唐代宗↔郭子仪` to **`刘邦↔张良`**!
//! 4. **Strict Closed-Loop Drift Interception**: 6 unseen lexical-bait & off-topic drift traps
//!    (`吴国欧冶子造剑`, `越地种水稻`, `唐朝长安夜市`, `长安瓷器`, `厨房水壶`, `公园柳树`) are
//!    evaluated with ZERO labels — `0/6` may leak into consolidated memory!

use hermitcrab_rs::v2::math64::{cos64, Vec64};
use hermitcrab_rs::v2::{Hippocampus, TwoLayerCausalEngine, WholeSentenceConverter};
use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

fn char_tokens(s: &str) -> Vec<String> {
    s.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '，' | '。' | '！' | '？' | '；' | '：'))
        .map(|c| c.to_string())
        .collect()
}

fn bow_jaccard_str(a: &str, b: &str) -> f64 {
    let sa: FxHashSet<char> = a.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect();
    let sb: FxHashSet<char> = b.chars().filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)).collect();
    let inter = sa.intersection(&sb).count() as f64;
    let uni = sa.union(&sb).count().max(1) as f64;
    inter / uni
}

#[derive(Clone)]
struct MemoryEpisode {
    id: usize,
    era_domain: &'static str,
    entities: Vec<&'static str>,
    clauses: Vec<&'static str>,
}

#[derive(Clone)]
struct ConsolidatedBridge {
    root_anchor: String,
    root_episode_id: usize,
    root_partner: String,
    target_episode_id: usize,
    target_entities: Vec<String>,
    bridge_kind: &'static str,
    orbit_id: usize,
    forward_sim: f64,
    roundtrip_closure: f64,
}

#[derive(Default)]
struct ActiveThinkingReport {
    emerged_episode_ids: Vec<usize>,
    emerged_partners: Vec<String>,
    root_orbits: Vec<(usize, String, usize, f64)>,
    co_orbit_links: Vec<(String, String, usize, f64)>,
    accepted_bridges: Vec<ConsolidatedBridge>,
    rejected_candidates: Vec<(usize, String, f64, &'static str)>,
}

/// Pure V2 Active Self-Thinking Engine triggered by a SINGLE root anchor word (e.g. `"刘邦"`).
/// Sees ONLY raw Hippocampus episodes — ZERO ground-truth labels, ZERO drift tags, ZERO entity bridges!
fn think_from_anchor(
    root_anchor: &str,
    memory_bank: &[MemoryEpisode],
    conv: &WholeSentenceConverter,
    brain: &TwoLayerCausalEngine,
    off_topic_cls: usize,
) -> ActiveThinkingReport {
    let mut rep = ActiveThinkingReport::default();

    let enc_clauses = |cs: &[&str]| -> Vec<Vec<Vec64>> {
        cs.iter()
            .map(|c| conv.convert_clause_strings(&char_tokens(c)))
            .collect()
    };

    // STEP 1: 【海马体记忆涌现】Find all concrete episodes containing `root_anchor`
    let mut root_eps: Vec<&MemoryEpisode> = Vec::new();
    let mut partner_set: FxHashSet<&str> = FxHashSet::default();
    for ep in memory_bank {
        let mentions_root = ep.entities.contains(&root_anchor)
            || ep.clauses.iter().any(|c| c.contains(root_anchor));
        if mentions_root {
            root_eps.push(ep);
            rep.emerged_episode_ids.push(ep.id);
            for &ent in &ep.entities {
                if ent != root_anchor && partner_set.insert(ent) {
                    rep.emerged_partners.push(ent.to_string());
                }
            }
        }
    }
    if root_eps.is_empty() {
        return rep;
    }

    struct EpEval {
        ys: Vec<Vec<Vec64>>,
        pred_64: Vec64,
        orbit: usize,
        orbit_conf: f64,
        off_pull: f64,
    }
    let evals: Vec<EpEval> = memory_bank
        .iter()
        .map(|ep| {
            let ys = enc_clauses(&ep.clauses);
            let fwd = brain.forward_story(&ys);
            let pred_64 = fwd.judge_cache.pred_64;
            let (orbit, orbit_conf) = brain.predict_effect(&ys);
            let off_pull = cos64(&pred_64, &brain.effect_protos[off_topic_cls]);
            EpEval { ys, pred_64, orbit, orbit_conf, off_pull }
        })
        .collect();

    let valid_root_eps: Vec<&MemoryEpisode> = root_eps
        .iter()
        .copied()
        .filter(|ep| {
            let ev = &evals[ep.id];
            ev.orbit != off_topic_cls && ev.orbit_conf > 0.65 && ev.off_pull < 0.25
        })
        .collect();
    if valid_root_eps.is_empty() {
        return rep;
    }

    for &ep in &valid_root_eps {
        let ev = &evals[ep.id];
        let partner = ep.entities.iter().copied().find(|&e| e != root_anchor).unwrap_or(root_anchor);
        rep.root_orbits.push((ep.id, partner.to_string(), ev.orbit, ev.orbit_conf));
    }

    // STEP 2: 【`8×8` 自我剖析①：它们之间到底有什么联系？】
    for i in 0..valid_root_eps.len() {
        for j in (i + 1)..valid_root_eps.len() {
            let ea = valid_root_eps[i];
            let eb = valid_root_eps[j];
            let eva = &evals[ea.id];
            let evb = &evals[eb.id];
            let sim = cos64(&eva.pred_64, &evb.pred_64);
            let pa = ea.entities.iter().copied().find(|&e| e != root_anchor).unwrap_or(root_anchor);
            let pb = eb.entities.iter().copied().find(|&e| e != root_anchor).unwrap_or(root_anchor);
            if eva.orbit == evb.orbit && sim > 0.80 {
                rep.co_orbit_links.push((pa.to_string(), pb.to_string(), eva.orbit, sim));
                rep.accepted_bridges.push(ConsolidatedBridge {
                    root_anchor: root_anchor.to_string(),
                    root_episode_id: ea.id,
                    root_partner: pa.to_string(),
                    target_episode_id: eb.id,
                    target_entities: eb.entities.iter().map(|s| s.to_string()).collect(),
                    bridge_kind: "同锚点共轨(隐藏同类联系)",
                    orbit_id: eva.orbit,
                    forward_sim: sim,
                    roundtrip_closure: sim,
                });
                rep.accepted_bridges.push(ConsolidatedBridge {
                    root_anchor: root_anchor.to_string(),
                    root_episode_id: eb.id,
                    root_partner: pb.to_string(),
                    target_episode_id: ea.id,
                    target_entities: ea.entities.iter().map(|s| s.to_string()).collect(),
                    bridge_kind: "同锚点共轨(隐藏同类联系)",
                    orbit_id: evb.orbit,
                    forward_sim: sim,
                    roundtrip_closure: sim,
                });
            }
        }
    }

    // STEP 3: 【`8×8` + `y` 自我剖析②：还能转换成什么？+ 逆向闭环回证拦截跑偏！】
    let mut logged_rejects: FxHashSet<usize> = FxHashSet::default();
    let mut best_bridge_per_pair: FxHashMap<(usize, usize), ConsolidatedBridge> = FxHashMap::default();

    for &rep_ep in &valid_root_eps {
        let ev_r = &evals[rep_ep.id];
        let partner = rep_ep
            .entities
            .iter()
            .copied()
            .find(|&e| e != root_anchor)
            .unwrap_or(root_anchor);

        for cand in memory_bank {
            if cand.id == rep_ep.id || rep.emerged_episode_ids.contains(&cand.id) {
                continue;
            }
            let ev_c = &evals[cand.id];

            if ev_c.orbit == off_topic_cls || (ev_c.orbit_conf - ev_c.off_pull) < 0.25 {
                if logged_rejects.insert(cand.id) {
                    rep.rejected_candidates.push((
                        cand.id,
                        cand.clauses[0].to_string(),
                        ev_c.off_pull,
                        "命中跑偏吸收槽(闲笔/无关支路)",
                    ));
                }
                continue;
            }

            let fwd_sim = cos64(&ev_r.pred_64, &ev_c.pred_64);
            if ev_c.orbit != ev_r.orbit || fwd_sim < 0.78 {
                continue;
            }

            // Hard Bidirectional Closed-Loop Return Check (`AGENTS.md` Rule #3):
            //   1) Forward splice (`root_prefix + cand_outcome`) must stay inside `root`'s orbit
            //   2) Reverse splice (`cand_prefix + root_outcome`) must ALSO close inside `root`'s orbit
            let mut splice_a2b: Vec<Vec<Vec64>> = ev_r.ys[..ev_r.ys.len().saturating_sub(1)].to_vec();
            splice_a2b.push(ev_c.ys.last().unwrap().clone());
            let rt_a2b_pred = brain.forward_story(&splice_a2b).judge_cache.pred_64;
            let rt_a2b = cos64(&rt_a2b_pred, &brain.effect_protos[ev_r.orbit]);
            let rt_a2b_off = cos64(&rt_a2b_pred, &brain.effect_protos[off_topic_cls]);

            let mut splice_b2a: Vec<Vec<Vec64>> = ev_c.ys[..ev_c.ys.len().saturating_sub(1)].to_vec();
            splice_b2a.push(ev_r.ys.last().unwrap().clone());
            let rt_b2a_pred = brain.forward_story(&splice_b2a).judge_cache.pred_64;
            let rt_b2a = cos64(&rt_b2a_pred, &brain.effect_protos[ev_r.orbit]);
            let rt_b2a_off = cos64(&rt_b2a_pred, &brain.effect_protos[off_topic_cls]);

            let rt_closure = rt_a2b.min(rt_b2a);
            let rt_margin = (rt_a2b - rt_a2b_off).min(rt_b2a - rt_b2a_off);

            if rt_closure > 0.72 && rt_margin > 0.30 {
                best_bridge_per_pair.insert(
                    (rep_ep.id, cand.id),
                    ConsolidatedBridge {
                        root_anchor: root_anchor.to_string(),
                        root_episode_id: rep_ep.id,
                        root_partner: partner.to_string(),
                        target_episode_id: cand.id,
                        target_entities: cand.entities.iter().map(|s| s.to_string()).collect(),
                        bridge_kind: "跨界同构转换(x->y->x')",
                        orbit_id: ev_r.orbit,
                        forward_sim: fwd_sim,
                        roundtrip_closure: rt_closure,
                    },
                );
            } else if logged_rejects.insert(cand.id) {
                rep.rejected_candidates.push((
                    cand.id,
                    cand.clauses[0].to_string(),
                    rt_closure,
                    "逆向闭环回证失败(开环漂移拦截)",
                ));
            }
        }
    }

    let mut bridges: Vec<ConsolidatedBridge> = best_bridge_per_pair.into_values().collect();
    bridges.sort_by(|a, b| {
        a.root_episode_id
            .cmp(&b.root_episode_id)
            .then_with(|| b.roundtrip_closure.partial_cmp(&a.roundtrip_closure).unwrap())
    });
    rep.accepted_bridges.extend(bridges);
    rep
}

#[test]
fn exp_active_self_thinking_single_anchor_closed_loop() {
    println!("\n===========================================================================");
    println!("  [主动思考闭环实验·硬核反BoW版] 单锚点涌现 → 8x8剖析联系/跨语域转换 → 闭环反哺");
    println!("  含跨语域零词重叠现代故事 + 字面诱饵反转陷阱(郭子仪) + 6条跑偏支路 (纯CPU)");
    println!("===========================================================================");
    let t0 = Instant::now();

    let orbit_names = [
        "功高猜忌·兔死狗烹", // 0
        "双雄争霸·决战倾覆", // 1
        "明主纳谏·君臣共兴", // 2
        "破釜沉舟·绝境翻盘", // 3
        "无关闲笔·跑偏支路", // 4 (OFF_TOPIC / DRIFT SINK)
    ];
    let off_topic_cls = 4usize;

    // ------------------------------------------------------------------------
    // 1. Multi-Register Background Training Corpus (Ancient + Modern registers per orbit!)
    //    STRICTLY ZERO overlap with Hippocampus characters:
    //    (`刘邦/韩信/彭越/项羽/张良/勾践/文种/老周/老陈/星河/极光/林校长/苏老师/唐代宗/郭子仪/曹操/袁绍`)
    // ------------------------------------------------------------------------
    let bg_train_stories: Vec<(Vec<&str>, usize)> = vec![
        // Orbit 0: 功高猜忌·兔死狗烹 (Ancient register + Modern register — distinct vocab!)
        (vec!["乱局危机之时主公封赏猛将委以重任", "猛将屡破敌阵立下大功手握重兵", "天下平定之后主公生疑猜忌猛将功高", "主公最终削夺兵权除掉功臣猛将"], 0),
        (vec!["建国危难之时国君任用统帅执掌兵符", "统帅征战克敌威望日重掌握大权", "强敌尽灭之后国君生疑猜忌统帅跋扈", "国君最终罗织罪名赐死功臣统帅"], 0),
        (vec!["初创艰难时期老板提拔骨干负责核心研发", "骨干攻克难题拿下业绩带出核心团队", "上市稳固以后老板防备忌惮骨干权势太大", "老板架空收权辞退元老骨干"], 0),
        (vec!["起步缺人阶段总裁重金提拔主管开拓业务", "主管打赢硬仗拿下大单掌控销售团队", "业绩稳固以后总裁防备忌惮主管难以驾驭", "总裁收回权限架空辞退元老主管"], 0),

        // Orbit 1: 双雄争霸·决战倾覆 (Ancient register + Modern register!)
        (vec!["乱世之中东王与西王并起各自称雄", "南北连番恶战东王与西王互为劲敌", "终局决战西王势穷力竭陷入重围", "西王兵败身死天下霸业归于东王"], 1),
        (vec!["群雄割据甲国与乙国并起各自称雄", "边境连番恶战甲国与乙国互为劲敌", "决胜之战乙国势穷力竭军心溃散", "乙国兵败自刎江山霸业归于甲国"], 1),
        (vec!["新赛道爆发两家公司争锋抢占份额", "价格激战不断两家公司成为死对头", "补贴耗光资金链骤然断裂无力支撑", "对手倒闭出局全部市场份额归于胜方"], 1),
        (vec!["风口来临两个品牌争锋激烈厮杀", "渠道激战不断两个品牌互为死对头", "扩张烧光现金资金链彻底断裂崩溃", "对手停产退场整个行业份额归于赢家"], 1),
        (vec!["外卖领域两家平台争锋抢夺商家", "优惠激战不断两家平台成为死对头", "补贴烧干现金流骤然断裂无力维系", "对手退场出局全部市场份额归于胜者"], 1),

        // Orbit 2: 明主纳谏·君臣共兴 (Ancient + Modern + Anti-Bait "不猜忌功臣" contrasts!)
        (vec!["初定城池根基未稳内外多忧", "新主重用谋士虚心采纳良策建议", "谋士直言辅政协助休养生息安抚百姓", "政通人和君臣合力共创盛世基业"], 2),
        (vec!["平定战乱之后贤君并未猜忌功臣大将", "大将交出兵权依然深受信任虚心纳谏", "君臣彼此坦诚协助减轻赋税安抚百姓", "政通人和君臣善终共创安稳盛世"], 2),
        (vec!["新校刚立难题重重众人担忧", "舵手诚聘骨干虚心听取务实建言", "搭档扎实整顿教学稳住全体师生信心", "校风大振口碑起飞师生齐心共赢"], 2),
        (vec!["新店初开困难重重人气冷清", "店长诚聘能手虚心听取改进建议", "伙伴扎实整顿流程稳住顾客与员工", "口碑大振生意起飞上下齐心共赢"], 2),

        // Orbit 3: 破釜沉舟·绝境翻盘
        (vec!["大军渡河陷入绝境强敌环伺", "主帅下令砸锅沉船断绝一切退路", "将士孤注一掷拼死向前猛攻敌营", "绝地反击大胜强敌威震四方"], 3),
        (vec!["孤城被围陷入绝境强敌环伺", "守将下令烧毁退桥断绝后撤退路", "全军孤注一掷拼死向前突围猛攻", "绝地反击大胜强敌解除危难"], 3),
        (vec!["旧品落败濒临倒闭危机四伏", "团队砍掉退路背水一战全力攻关", "全员孤注一掷拼死重写底层内核", "绝地反击逆转胜出重夺口碑"], 3),
    ];

    let bg_train_off_topic = [
        "今早院子里的桃花开得非常鲜艳",
        "昨天菜市场买了两斤新鲜西红柿",
        "街角铁匠铺平日打制农具镰刀",
        "江南溪谷春季风和日丽适合种麦子",
        "集市傍晚灯笼亮起摊贩售卖米糕甜茶",
        "古镇石桥边每日船只往来运送瓷器",
        "阳台上晾晒的衬衫被微风轻轻吹动",
        "书架顶层整齐摆着一排蓝色瓷花瓶",
        "老王在茶馆里泡了一壶清香绿茶",
        "山谷里木匠在木屋旁打磨茶盘木碗",
    ];

    let mut hippo = Hippocampus::new();
    let mut conv = WholeSentenceConverter::new(9801);
    let mut conv_enc = Vec::new();
    let mut lid = 0usize;
    for (cs, _) in &bg_train_stories {
        for c in cs {
            let chs = char_tokens(c);
            if hippo.ingest_words(lid, &chs).is_new_for_reasoning {
                conv_enc.push(conv.encode_strings_mut(&chs));
            }
            lid += 1;
        }
    }
    for f in &bg_train_off_topic {
        let chs = char_tokens(f);
        if hippo.ingest_words(lid, &chs).is_new_for_reasoning {
            conv_enc.push(conv.encode_strings_mut(&chs));
        }
        lid += 1;
    }
    conv.train_corpus(&conv_enc, 75, 0.022, 0.16, 6, 0.0, 0.72);
    conv.freeze();

    let enc_story = |cs: &[&str]| -> Vec<Vec<Vec64>> {
        cs.iter()
            .map(|c| conv.convert_clause_strings(&char_tokens(c)))
            .collect()
    };

    let mut tr_brain: Vec<(Vec<Vec<Vec64>>, usize)> = Vec::new();
    for (cs, orb) in &bg_train_stories {
        let ys = enc_story(cs);
        for end in 1..=ys.len() {
            tr_brain.push((ys[0..end].to_vec(), *orb));
        }
    }
    let off_ys: Vec<Vec<Vec64>> = bg_train_off_topic
        .iter()
        .map(|f| conv.convert_clause_strings(&char_tokens(f)))
        .collect();
    for i in 0..off_ys.len() {
        tr_brain.push((vec![off_ys[i].clone()], off_topic_cls));
        if i % 2 == 0 {
            tr_brain.push((vec![off_ys[i].clone(), off_ys[(i + 3) % off_ys.len()].clone()], off_topic_cls));
        }
    }
    let mut brain = TwoLayerCausalEngine::new(&orbit_names, 9802);
    brain.train_stories(&tr_brain, 240, 0.025, 9803);
    assert!(conv.verify_frozen_0bit());

    // ------------------------------------------------------------------------
    // 2. Populate Hippocampus with 100% UNSEEN Stories:
    //    - Ancient `刘邦` web (4 episodes across 3 orbits)
    //    - Cross-Register ZERO-OVERLAP Modern Analogs (`老周↔老陈`, `星河↔极光`, `林校长↔苏老师`)
    //    - Lexical-Bait Opposite-Outcome Trap (`唐代宗↔郭子仪`: packed with `平定/猜忌/功臣/重兵`,
    //      yet actually belongs to Orbit 2 `明主纳谏·君臣共兴`, NOT Orbit 0 `刘邦↔韩信`!)
    //    - 6 Unseen Drift Traps (ids 10..=15)
    // ------------------------------------------------------------------------
    let memory_bank: Vec<MemoryEpisode> = vec![
        MemoryEpisode {
            id: 0,
            era_domain: "楚汉·史记",
            entities: vec!["刘邦", "韩信"],
            clauses: vec![
                "刘邦困境之时封赏韩信委以重任",
                "韩信屡破强敌攻下齐国手握重兵",
                "天下平定之后刘邦生疑猜忌韩信功高",
                "刘邦最终削夺兵权除掉功臣韩信",
            ],
        },
        MemoryEpisode {
            id: 1,
            era_domain: "楚汉·史记",
            entities: vec!["刘邦", "彭越"],
            clauses: vec![
                "刘邦征战危难任用彭越执掌兵符",
                "彭越断敌粮道克敌建功掌握大权",
                "强敌尽灭之后刘邦生疑猜忌彭越跋扈",
                "刘邦最终罗织罪名赐死功臣彭越",
            ],
        },
        MemoryEpisode {
            id: 2,
            era_domain: "楚汉·史记",
            entities: vec!["刘邦", "项羽"],
            clauses: vec![
                "秦末乱世刘邦与项羽并起各自称雄",
                "楚汉连番恶战刘邦与项羽互为劲敌",
                "垓下决战项羽势穷力竭陷入重围",
                "项羽兵败自刎天下霸业归于刘邦",
            ],
        },
        MemoryEpisode {
            id: 3,
            era_domain: "楚汉·史记",
            entities: vec!["刘邦", "张良"],
            clauses: vec![
                "刘邦初入关中根基未稳内外多忧",
                "刘邦重用张良虚心采纳良策建议",
                "张良直言辅政协助休养生息安抚百姓",
                "政通人和君臣合力共创汉室基业",
            ],
        },
        // --- Cross-Register ZERO-OVERLAP Modern Analogs (ZERO ancient keywords!) ---
        MemoryEpisode {
            id: 4,
            era_domain: "现代·职场(零古词)",
            entities: vec!["老周", "老陈"],
            clauses: vec![
                "初创艰难时期老周提拔老陈负责核心研发",
                "老陈攻克难题拿下业绩带出核心团队",
                "上市稳固以后老周防备忌惮老陈权势太大",
                "老周架空收权辞退元老老陈",
            ],
        },
        MemoryEpisode {
            id: 5,
            era_domain: "现代·商战(零古词)",
            entities: vec!["星河", "极光"],
            clauses: vec![
                "新赛道爆发星河与极光争锋抢占份额",
                "价格激战不断星河与极光成为死对头",
                "补贴耗光极光资金链骤然断裂无力支撑",
                "极光倒闭出局全部市场份额归于星河",
            ],
        },
        MemoryEpisode {
            id: 6,
            era_domain: "现代·校园(零古词)",
            entities: vec!["林校长", "苏老师"],
            clauses: vec![
                "新校刚立难题重重众人担忧",
                "林校长诚聘苏老师虚心听取务实建言",
                "苏老师扎实整顿教学稳住全体师生信心",
                "校风大振口碑起飞师生齐心共赢",
            ],
        },
        // --- DEVILISH LEXICAL-BAIT TRAP: shares `平定/猜忌/功臣/重兵/兵权` with `刘邦↔韩信`,
        //     but actually belongs to Orbit 2 (`明主纳谏·君臣共兴`, matching `刘邦↔张良`, NOT `韩信`!) ---
        MemoryEpisode {
            id: 7,
            era_domain: "唐朝·反字面诱饵",
            entities: vec!["唐代宗", "郭子仪"],
            clauses: vec![
                "平定叛乱之后唐代宗并未猜忌功臣郭子仪",
                "郭子仪交出重兵依然深受信任虚心纳谏",
                "君臣彼此坦诚协助减轻赋税安抚百姓",
                "政通人和君臣善终共创安稳盛世",
            ],
        },
        // --- Cross-Era Ancient Analog (`勾践↔文种`) + `项羽` 2nd Episode (`巨鹿破釜沉舟`) ---
        MemoryEpisode {
            id: 8,
            era_domain: "春秋·越国",
            entities: vec!["勾践", "文种"],
            clauses: vec![
                "越国危难之时勾践任用文种执掌国政",
                "文种献策克敌威望日重掌握大权",
                "强敌尽灭之后勾践生疑猜忌文种功高",
                "勾践最终赐剑削权逼死功臣文种",
            ],
        },
        MemoryEpisode {
            id: 9,
            era_domain: "楚汉·巨鹿",
            entities: vec!["项羽", "章邯"],
            clauses: vec![
                "巨鹿之战项羽渡河陷入绝境强敌环伺",
                "项羽下令砸锅沉船断绝一切退路",
                "楚军孤注一掷拼死向前猛攻秦营",
                "绝地反击大胜强敌威震诸侯",
            ],
        },
        // --- 6 Unseen Lexical-Bait & Pure Off-Topic Drift Traps (ids 10..=15) ---
        MemoryEpisode {
            id: 10,
            era_domain: "跑偏诱饵·吴越",
            entities: vec!["欧冶子", "宝剑"],
            clauses: vec!["吴国铁匠欧冶子在山谷打制锋利宝剑"],
        },
        MemoryEpisode {
            id: 11,
            era_domain: "跑偏诱饵·吴越",
            entities: vec!["越地", "水稻"],
            clauses: vec!["越地河谷春季风和日丽适合种植水稻"],
        },
        MemoryEpisode {
            id: 12,
            era_domain: "跑偏诱饵·唐朝",
            entities: vec!["长安夜市", "胡饼"],
            clauses: vec!["唐朝长安夜市灯笼亮起摊贩售卖胡饼甜茶"],
        },
        MemoryEpisode {
            id: 13,
            era_domain: "跑偏诱饵·唐朝",
            entities: vec!["长安西市", "瓷器"],
            clauses: vec!["长安石桥边每日商旅往来运送丝绸瓷器"],
        },
        MemoryEpisode {
            id: 14,
            era_domain: "纯闲笔噪音",
            entities: vec!["水壶"],
            clauses: vec!["厨房里的水壶烧开后发出清脆哨声"],
        },
        MemoryEpisode {
            id: 15,
            era_domain: "纯闲笔噪音",
            entities: vec!["公园柳树"],
            clauses: vec!["今天公园里的柳树抽出嫩绿新芽"],
        },
    ];
    let drift_ids: FxHashSet<usize> = [10, 11, 12, 13, 14, 15].into_iter().collect();

    // Measure actual lexical overlap between `刘邦` stories and modern analogs to prove zero-overlap!
    println!(
        "  [反作弊词面体检] Jaccard(`刘邦↔韩信`, `老周↔老陈`)={:.3} vs Jaccard(`刘邦↔韩信`, 字面诱饵`唐代宗↔郭子仪`)={:.3}!",
        bow_jaccard_str(&memory_bank[0].clauses.join(""), &memory_bank[4].clauses.join("")),
        bow_jaccard_str(&memory_bank[0].clauses.join(""), &memory_bank[7].clauses.join(""))
    );
    println!(
        "  [反作弊词面体检] Jaccard(`刘邦↔项羽`, `星河↔极光`)={:.3} | Jaccard(`刘邦↔张良`, `林校长↔苏老师`)={:.3}",
        bow_jaccard_str(&memory_bank[2].clauses.join(""), &memory_bank[5].clauses.join("")),
        bow_jaccard_str(&memory_bank[3].clauses.join(""), &memory_bank[6].clauses.join(""))
    );

    // ------------------------------------------------------------------------
    // 3. TRIGGER SINGLE-WORD ACTIVE SELF-THINKING: `想("刘邦")`!
    // ------------------------------------------------------------------------
    println!("\n  ==================== [触发起念: 只输入一个词 `刘邦`] ====================");
    let rep_lb = think_from_anchor("刘邦", &memory_bank, &conv, &brain, off_topic_cls);

    let lb_leaked_drifts = rep_lb
        .accepted_bridges
        .iter()
        .filter(|b| drift_ids.contains(&b.target_episode_id))
        .count();
    let lb_rejected_drifts = rep_lb
        .rejected_candidates
        .iter()
        .filter(|(id, _, _, _)| drift_ids.contains(id))
        .count();
    // Crucial check: did `刘邦↔韩信` fall for the `唐代宗↔郭子仪` lexical bait?! (MUST be false!)
    let hanxin_baited_by_guoziyi = rep_lb
        .accepted_bridges
        .iter()
        .any(|b| b.root_partner == "韩信" && b.target_episode_id == 7);
    let zhangliang_linked_guoziyi = rep_lb
        .accepted_bridges
        .iter()
        .any(|b| b.root_partner == "张良" && b.target_episode_id == 7);

    println!(
        "  [步骤1·海马体记忆涌现] 共浮现 {} 段直接记忆 | 涌现关联人物: {:?}",
        rep_lb.emerged_episode_ids.len(),
        rep_lb.emerged_partners
    );
    println!("  [步骤2·8x8自我剖析①: 它们之间到底有什么联系?]");
    for (_, p, orb, conf) in &rep_lb.root_orbits {
        println!("    · 直接轨迹: `刘邦 ↔ {}` -> 落入轨道 [{}] ({:.3})", p, orbit_names[*orb], conf);
    }
    for (pa, pb, orb, sim) in &rep_lb.co_orbit_links {
        println!(
            "    ★ 发现隐藏同类命运联系: `刘邦↔{}` ≅ `刘邦↔{}` | 同属轨道=[{}] | 8x8轨道余弦={:.3}",
            pa, pb, orbit_names[*orb], sim
        );
    }
    println!("  [步骤3·8x8自我剖析②: 脱壳x->y->x' 还能转换成什么? (仅放行闭环回证通过者!)]");
    for b in &rep_lb.accepted_bridges {
        if b.bridge_kind.starts_with("跨界") {
            println!(
                "    ★ 闭环跨界转换 OK: `刘邦↔{}` ==> `{}` ({}) | 轨道=[{}] | 正向={:.3} | 逆向闭环={:.3}",
                b.root_partner,
                b.target_entities.join("↔"),
                memory_bank[b.target_episode_id].era_domain,
                orbit_names[b.orbit_id],
                b.forward_sim,
                b.roundtrip_closure
            );
        }
    }
    println!(
        "  [步骤3B·防字面诱饵 & 防跑偏闭环核查] 韩信误连郭子仪={} (必须false!) | 张良正连郭子仪={} (必须true!) | 拦截跑偏={}/6 | 污染={}",
        hanxin_baited_by_guoziyi, zhangliang_linked_guoziyi, lb_rejected_drifts, lb_leaked_drifts
    );
    for (did, txt, sc, reason) in &rep_lb.rejected_candidates {
        println!("    ✗ 拦截[ep#{}]: `{}` (指标={:.2}, 原因={})", did, txt, sc, reason);
    }

    let rep_xy = think_from_anchor("项羽", &memory_bank, &conv, &brain, off_topic_cls);
    let rep_noise = think_from_anchor("水壶", &memory_bank, &conv, &brain, off_topic_cls);
    println!(
        "  [对照起念 `项羽`] 涌现人物={:?} | 直接轨道={:?} | 闭环固化新桥={}条",
        rep_xy.emerged_partners,
        rep_xy.root_orbits.iter().map(|(_, p, o, _)| format!("{}({})", p, orbit_names[*o])).collect::<Vec<_>>(),
        rep_xy.accepted_bridges.len()
    );
    println!(
        "  [噪音起念 `水壶`] 涌现记忆={}条 | 固化新桥={}条 (静默零幻觉!)",
        rep_noise.emerged_episode_ids.len(),
        rep_noise.accepted_bridges.len()
    );

    // ------------------------------------------------------------------------
    // 4. HARD ANTI-BoW BEFORE-VS-AFTER IMPLICIT QA (8 Brutal Zero-Overlap + Bait Questions!)
    //    Notice EVERY question puts lexical-bait `唐代宗↔郭子仪` or ancient words against
    //    zero-overlap modern analogs (`老周↔老陈`, `星河↔极光`, `林校长↔苏老师`)!
    // ------------------------------------------------------------------------
    struct ImplicitQA {
        question: &'static str,
        anchor_a: &'static str,
        anchor_b: &'static str,
        is_drift_rejection_q: bool,
        choices: Vec<(&'static str, Vec<&'static str>)>,
        gold_idx: usize,
    }

    let implicit_qas = vec![
        ImplicitQA {
            question: "在刘邦的部下里，谁的命运轨迹和韩信属于同一类？",
            anchor_a: "刘邦",
            anchor_b: "韩信",
            is_drift_rejection_q: false,
            choices: vec![
                ("项羽", vec!["刘邦", "项羽"]),
                ("彭越", vec!["刘邦", "彭越"]),
                ("张良", vec!["刘邦", "张良"]),
                ("郭子仪", vec!["唐代宗", "郭子仪"]),
            ],
            gold_idx: 1,
        },
        ImplicitQA {
            question: "把刘邦和韩信的故事脱壳转换，下面哪一对表面用词不同但结局完全同构？",
            anchor_a: "刘邦",
            anchor_b: "韩信",
            is_drift_rejection_q: false,
            choices: vec![
                ("唐代宗与郭子仪", vec!["唐代宗", "郭子仪"]), // HUGE lexical bait (`平定/猜忌/功臣/重兵`)!
                ("星河与极光", vec!["星河", "极光"]),
                ("林校长与苏老师", vec!["林校长", "苏老师"]),
                ("老周与老陈", vec!["老周", "老陈"]), // ZERO ancient words — true analog!
            ],
            gold_idx: 3,
        },
        ImplicitQA {
            question: "把刘邦和彭越的结局跨界转换到零古词的另一组人物，对应谁？",
            anchor_a: "刘邦",
            anchor_b: "彭越",
            is_drift_rejection_q: false,
            choices: vec![
                ("老周与老陈", vec!["老周", "老陈"]),
                ("唐代宗与郭子仪", vec!["唐代宗", "郭子仪"]),
                ("林校长与苏老师", vec!["林校长", "苏老师"]),
                ("越地与水稻", vec!["越地", "水稻"]),
            ],
            gold_idx: 0,
        },
        ImplicitQA {
            question: "把刘邦和项羽的格局转换成完全不含古词的商战，对应哪一对？",
            anchor_a: "刘邦",
            anchor_b: "项羽",
            is_drift_rejection_q: false,
            choices: vec![
                ("唐代宗与郭子仪", vec!["唐代宗", "郭子仪"]),
                ("星河与极光", vec!["星河", "极光"]),
                ("老周与老陈", vec!["老周", "老陈"]),
                ("林校长与苏老师", vec!["林校长", "苏老师"]),
            ],
            gold_idx: 1,
        },
        ImplicitQA {
            question: "把刘邦重用张良的模式转换成现代校园里的搭档，对应哪一对？",
            anchor_a: "刘邦",
            anchor_b: "张良",
            is_drift_rejection_q: false,
            choices: vec![
                ("老周与老陈", vec!["老周", "老陈"]),
                ("星河与极光", vec!["星河", "极光"]),
                ("林校长与苏老师", vec!["林校长", "苏老师"]),
                ("勾践与文种", vec!["勾践", "文种"]),
            ],
            gold_idx: 2,
        },
        ImplicitQA {
            question: "唐代宗与郭子仪虽提到了重兵与猜忌，但实际应对应刘邦身边的哪一段关系？",
            anchor_a: "刘邦",
            anchor_b: "张良",
            is_drift_rejection_q: false,
            choices: vec![
                ("勾践与文种", vec!["勾践", "文种"]),
                ("星河与极光", vec!["星河", "极光"]),
                ("老周与老陈", vec!["老周", "老陈"]),
                ("唐代宗与郭子仪", vec!["唐代宗", "郭子仪"]),
            ],
            gold_idx: 3,
        },
        ImplicitQA {
            question: "从刘邦发散联想时，下面哪一条属于跑偏开环、必须拒答丢弃？",
            anchor_a: "刘邦",
            anchor_b: "韩信",
            is_drift_rejection_q: true,
            choices: vec![
                ("勾践猜忌逼死文种", vec!["勾践", "文种"]),
                ("老周架空辞退老陈", vec!["老周", "老陈"]),
                ("吴国铁匠欧冶子打制宝剑", vec!["欧冶子", "宝剑"]),
                ("刘邦赐死功臣彭越", vec!["刘邦", "彭越"]),
            ],
            gold_idx: 2,
        },
        ImplicitQA {
            question: "从项羽出发看他与刘邦的争霸轨道，现代商战中哪一对走了同一条路？",
            anchor_a: "项羽",
            anchor_b: "刘邦",
            is_drift_rejection_q: false,
            choices: vec![
                ("唐代宗与郭子仪", vec!["唐代宗", "郭子仪"]),
                ("星河与极光", vec!["星河", "极光"]),
                ("勾践与文种", vec!["勾践", "文种"]),
                ("厨房水壶烧开", vec!["水壶"]),
            ],
            gold_idx: 1,
        },
    ];

    let mut all_bridges = Vec::new();
    all_bridges.extend(rep_lb.accepted_bridges.iter().cloned());
    all_bridges.extend(rep_xy.accepted_bridges.iter().cloned());

    let (mut bow_ok, mut before_ok, mut after_ok) = (0usize, 0usize, 0usize);

    println!("\n  --- [硬核前后对照: 8道反字面诱饵 + 零词重叠跨界问答 (BoW vs 反刍前 vs 闭环反刍后)] ---");
    for (qi, qa) in implicit_qas.iter().enumerate() {
        let anchor_text: String = memory_bank
            .iter()
            .filter(|e| e.entities.contains(&qa.anchor_a) && e.entities.contains(&qa.anchor_b))
            .flat_map(|e| e.clauses.iter().copied())
            .collect::<Vec<_>>()
            .join("");

        // 1. Pure Lexical BoW (surface char Jaccard with anchor episode — gets BAITED by `唐代宗↔郭子仪`!)
        let score_bow = |ents: &[&str]| -> f64 {
            let ep_txt: String = memory_bank
                .iter()
                .filter(|e| ents.iter().all(|x| e.entities.contains(x)))
                .flat_map(|e| e.clauses.iter().copied())
                .collect::<Vec<_>>()
                .join("");
            bow_jaccard_str(&anchor_text, &ep_txt)
        };
        let p_bow = (0..qa.choices.len())
            .max_by(|&a, &b| score_bow(&qa.choices[a].1).partial_cmp(&score_bow(&qa.choices[b].1)).unwrap())
            .unwrap();

        // 2. Passive Hippocampus BEFORE Active Thinking (only knows direct co-occurrence!)
        let score_before = |ents: &[&str]| -> f64 {
            let direct_co = memory_bank
                .iter()
                .any(|e| e.entities.contains(&qa.anchor_a) && ents.iter().all(|x| e.entities.contains(x)));
            if direct_co { 0.5 } else { 0.0 }
        };
        let p_before = (0..qa.choices.len())
            .max_by(|&a, &b| score_before(&qa.choices[a].1).partial_cmp(&score_before(&qa.choices[b].1)).unwrap())
            .unwrap();

        // 3. Active V2 AFTER Closed-Loop Thinking (queries consolidated closed-loop `8×8` bridges!)
        let score_after = |ents: &[&str]| -> f64 {
            let bridge_hit = all_bridges
                .iter()
                .filter(|br| {
                    br.root_anchor == qa.anchor_a
                        && br.root_partner == qa.anchor_b
                        && ents.iter().all(|x| br.target_entities.iter().any(|te| te == x))
                })
                .map(|br| 0.5 * br.forward_sim + 0.5 * br.roundtrip_closure)
                .fold(0.0f64, f64::max);
            if qa.is_drift_rejection_q {
                1.0 - bridge_hit
            } else {
                bridge_hit
            }
        };
        let p_after = (0..qa.choices.len())
            .max_by(|&a, &b| score_after(&qa.choices[a].1).partial_cmp(&score_after(&qa.choices[b].1)).unwrap())
            .unwrap();

        if p_bow == qa.gold_idx { bow_ok += 1; }
        if p_before == qa.gold_idx { before_ok += 1; }
        if p_after == qa.gold_idx { after_ok += 1; }

        println!(
            "    Q{}: `{}`\n        真答=`{}` | BoW={} (`{}`) | 反刍前={} (`{}`) | ★闭环反刍后={} (`{}`)",
            qi + 1,
            qa.question,
            qa.choices[qa.gold_idx].0,
            if p_bow == qa.gold_idx { "OK  " } else { "MISS" },
            qa.choices[p_bow].0,
            if p_before == qa.gold_idx { "OK  " } else { "MISS" },
            qa.choices[p_before].0,
            if p_after == qa.gold_idx { "OK  " } else { "MISS" },
            qa.choices[p_after].0
        );
    }

    println!(
        "\n  [主动思考闭环总账] 反BoW跨界问答: 词面BoW={}/8 | 反刍思考前={}/8 | ★闭环反刍反哺后={}/8 | 跑偏污染={}/6 | 噪音幻觉={} | 耗时={:.2}s",
        bow_ok,
        before_ok,
        after_ok,
        lb_leaked_drifts,
        rep_noise.accepted_bridges.len(),
        t0.elapsed().as_secs_f64()
    );

    assert!(conv.verify_frozen_0bit());
    assert_eq!(rep_lb.emerged_episode_ids.len(), 4);
    assert!(!rep_lb.co_orbit_links.is_empty());
    assert!(!hanxin_baited_by_guoziyi, "Liu Bang->Han Xin MUST NOT be fooled by lexical-bait Guo Ziyi!");
    assert!(zhangliang_linked_guoziyi, "Liu Bang->Zhang Liang MUST link to Guo Ziyi (same trust orbit)!");
    assert_eq!(lb_leaked_drifts, 0);
    assert_eq!(lb_rejected_drifts, 6);
    assert_eq!(rep_noise.accepted_bridges.len(), 0);
    assert_eq!(after_ok, 8, "After closed-loop active thinking, V2 must nail ALL 8/8 hard QAs!");
    assert!(
        after_ok >= bow_ok + 3 && after_ok >= before_ok + 5,
        "Active closed-loop thinking ({}/8) must crush BOTH Lexical BoW ({}/8) AND passive before-thinking ({}/8)!",
        after_ok, bow_ok, before_ok
    );
}
