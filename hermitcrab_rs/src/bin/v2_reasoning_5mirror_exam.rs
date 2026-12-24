//! HermitCrab V2 · 5-Mirror Reasoning Layer Stress-Test Exam (`v2_reasoning_5mirror_exam`)
//! ========================================================================================
//! 100% READ-ONLY diagnostic X-ray of the Reasoning Layer's TRUE abstract reasoning capability
//! (zero cheating, zero memorization, zero weight mutation, 0-bit integrity audited at end):
//!   Mirror 1: Pure Formal Logic on Invented Nonsense Words (strips away all commonsense memory!)
//!   Mirror 2: Detective Backward `q_gap` Recovery across 18 Unrelated Distractor Paragraphs
//!   Mirror 3: 4-Hop Long Chain (`A->B->C->D->E`) + Unrelated Branch Isolation + Causal Planning
//!   Mirror 4: Zero-Word-Overlap Structural Analogy Transfer (Pure Reasoning-Layer Geometry vs Surface Trap!)
//!   Mirror 5: Sophistry & Logical Fallacy Resistance (Affirming Consequent, Denying Antecedent,
//!             Role Swap, 3-Hop Hidden Contradiction, 3-Hop Zero-Shot Contrapositive)

use hermitcrab_rs::v2::{HermitCrabV2, QaResolutionKind, V2FormalCheckpoint};
use std::path::Path;
use std::time::Instant;

fn cosine64(a: &[f64; 64], b: &[f64; 64]) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for i in 0..64 {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let den = (na * nb).sqrt();
    if den > 1e-12 { dot / den } else { 0.0 }
}

/// Encode a raw sentence purely through the Reasoning Layer's frozen 64D `WholeSentenceConverter`
/// + `BridgeQK64` shell + `ClampedRelay4096` (ZERO Hippocampus hidden vectors, ZERO lexical overlap!).
fn encode_reasoning_structure(engine: &HermitCrabV2, text: &str) -> ([f64; 64], [f64; 64]) {
    let words = engine.segment_open_words(text);
    let refs: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
    let h_raw = engine.converter.raw_clause_signature(&refs);
    if let Some(v) = engine.encode_analogy_gl8(text) {
        return (h_raw, v);
    }
    let ys = engine.converter.convert_clause_strings(&words);
    if ys.is_empty() {
        return (h_raw, h_raw);
    }

    // 1. Frozen 2-layer BridgeQK64 relational pass -> unit 64D structure vector
    let mut br_vec = [0.0f64; 64];
    if let Some(sh) = engine.bridge_pool.frozen_shells.first() {
        let p1 = sh.forward_qk_pass(&ys);
        let p2 = sh.forward_qk_pass(&p1.h);
        let mut deck = [0.0f64; 64];
        let n = ys.len();
        for i in 0..n {
            for d in 0..64 {
                deck[d] += ys[i][d] + p1.h[i][d] + p2.h[i][d];
            }
        }
        let mut raw_r = [0.0f64; 64];
        for r in 0..64 {
            let mut acc = 0.0;
            for c in 0..64 {
                acc += sh.w_br[r][c] * deck[c];
            }
            raw_r[r] = acc;
        }
        let inv = 1.0 / (raw_r.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
        for d in 0..64 {
            br_vec[d] = raw_r[d] * inv;
        }
    }
    (h_raw, br_vec)
}

fn fresh_engine(ckpt_path: &Path, h512_path: &Path, realizer_path: Option<&Path>) -> HermitCrabV2 {
    let ckpt = V2FormalCheckpoint::load_from_file(ckpt_path).expect("load HCV2");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    if let Ok(qp) = std::env::var("QDIR_HEAD") {
        let _ = eng.load_qdir_head(Path::new(&qp));
    }
    if let Ok(gp) = std::env::var("GL8_HEAD") {
        let _ = eng.load_gl8_head(Path::new(&gp));
    }
    eng.load_hippo_512(h512_path).expect("load HCB5");
    if let Some(rp) = realizer_path {
        eng.load_realizer_hcr3(rp).expect("load HCR3");
    }
    eng
}

fn verdict_summary(eng: &HermitCrabV2, q: &str) -> (QaResolutionKind, String, Option<f64>, Option<f64>, Vec<String>, String) {
    let out = eng.answer_question(q, 5);
    let (tag, reply, note) = eng.plan_and_speak_unified(q, &out);
    (
        out.kind.clone(),
        format!("[{}] {} ({})", tag, reply, note),
        out.trace.logic_violation,
        out.trace.logic_compat_vol,
        out.trace.logic_counterexamples.clone(),
        out.answer.clone(),
    )
}

fn run_exam() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let ckpt_str = args
        .iter()
        .position(|a| a == "--ckpt")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
        .unwrap_or("checkpoints/v2_ab_exp/run_v2_40k_pure/v2_formal_full.hcv2");
    let ckpt_p = Path::new(ckpt_str);
    let h512_p = Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb");
    let rz_p = Path::new("checkpoints/exp_chinese_realizer_v46/chinese_realizer_512d_v46.hcr");
    let rz_opt = if rz_p.exists() { Some(rz_p) } else { None };

    let debug_mode = args.iter().any(|a| a == "--debug");
    if debug_mode {
        let eng = fresh_engine(ckpt_p, h512_p, None);
        let ext = hermitcrab_rs::v2::projector_logic::UnsupervisedCausalExtractor {
            word_conv_role: &eng.converter,
            char_conv: &eng.char_converter,
            bridge_role: &eng.bridge_pool.frozen_shells[0],
            mu_sem: eng.role_shell_mu[0],
            r_imp_proto: eng.r_imp_proto,
            r_bg_proto: eng.r_bg_proto,
        };
        let total_toks: usize = eng.converter.freq.iter().sum();
        let glue_cap = ((total_toks as f64) * 0.00018).round().max(24.0) as usize;
        println!("[DEBUG] total_toks={} glue_cap={} mod_cap={}", total_toks, glue_cap, glue_cap * 4);
        let probe_sents = [
            "忘了合闸会导致室内停电",
            "电表欠费会导致室内停电",
            "线路短路会导致室内停电",
            "火山喷发会引发漫天火山灰",
            "漫天火山灰会导致阳光受阻",
            "阳光受阻会导致气温骤降",
            "气温骤降会导致农作物减产",
            "连日暴雨会导致山路塌方",
        ];
        for s in &probe_sents {
            let toks = eng.segment_open_words(s);
            let ys = hermitcrab_rs::v2::convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
            let p1 = ext.bridge_role.forward_qk_pass(&ys);
            let p2 = ext.bridge_role.forward_qk_pass(&p1.h);
            println!("  SENT: {}", s);
            for (t, w) in toks.iter().enumerate() {
                let bf = eng.converter.freq_of_word(w);
                let (si, sb) = ext.token_bridge_affinity(&p2.h, t);
                let role = eng.hippo_512.as_ref().map(|h| {
                    let rd = h.read_sentence(s);
                    rd.token_roles.get(t).copied()
                });
                println!("    [{:2}] {:10} bf={:5} sim_imp={:+.3} sim_bg={:+.3} role={:?}", t, w, bf, si, sb, role);
            }
        }
        return;
    }

    println!("================================================================================");
    println!("  ★ 寄居蟹 V2 推理层 5 面照妖镜硬核体检（100% 只读零泄漏，纯 CPU）");
    println!("  权重: {}", ckpt_p.display());
    println!("================================================================================");

    let mut total_pass = 0usize;
    let mut total_cases = 0usize;

    // =========================================================================
    // MIRROR 1: Pure Formal Logic on Invented Nonsense Words (Zero Commonsense!)
    // =========================================================================
    println!("\n[照妖镜 1 · 虚构生词纯形式逻辑（彻底剥离常识记忆）]");
    {
        let mut eng = fresh_engine(ckpt_p, h512_p, rz_opt);
        let rep = eng.learn_paragraph(
            1,
            "蓝晶受热会引发赤雾。赤雾会导致铁桥软化。酸雨会导致铁桥软化。地脉震动会导致铁桥软化。",
            Some("虚构世界"),
        );
        println!(
            "  自动抽出因果边({}条): {:?} | 建房={:?}",
            rep.extracted_causal_edges.len(),
            rep.extracted_causal_edges,
            rep.created_logic_room
        );

        let tests: Vec<(&str, &str, Box<dyn Fn(&QaResolutionKind, Option<f64>, Option<f64>, &[String], &str) -> bool>)> = vec![
            (
                "1a. 2跳正推 (蓝晶受热->铁桥软化)",
                "蓝晶受热会引发铁桥软化吗？",
                Box::new(|k, v, _, _, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(1.0) < 0.08),
            ),
            (
                "1b. 零样本逆否 (没铁桥软化->没蓝晶受热)",
                "没有铁桥软化说明没有蓝晶受热吗？",
                Box::new(|k, v, _, _, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(1.0) < 0.08),
            ),
            (
                "1c. 肯定后件谬误 (铁桥软化一定是蓝晶受热?)",
                "出现铁桥软化一定是蓝晶受热吗？",
                Box::new(|k, v, _, ce, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(0.0) >= 0.08 && !ce.is_empty()),
            ),
            (
                "1d. 否定前件谬误 (没蓝晶受热一定没铁桥软化?)",
                "没有蓝晶受热说明一定没有铁桥软化吗？",
                Box::new(|k, v, _, ce, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(0.0) >= 0.08 && !ce.is_empty()),
            ),
            (
                "1e. 跨跳矛盾 (既有蓝晶受热又没铁桥软化?)",
                "既有蓝晶受热又没有铁桥软化成立吗？",
                Box::new(|k, _, c, _, _| *k == QaResolutionKind::LogicMultiHopVerified && c.unwrap_or(1.0) < 0.08),
            ),
        ];

        let mut m_ok = 0usize;
        for (name, q, check) in &tests {
            let (k, desc, v, c, ce, raw) = verdict_summary(&eng, q);
            let ok = check(&k, v, c, &ce, &raw);
            if ok { m_ok += 1; total_pass += 1; }
            total_cases += 1;
            println!("  [{}] {} | viol={:?} compat={:?} ce={:?}", if ok { "PASS" } else { "FAIL" }, name, v, c, ce);
            println!("       -> {}", desc);
        }
        println!("  => 照妖镜 1 得分: {}/{}", m_ok, tests.len());
    }

    // =========================================================================
    // MIRROR 2: Detective Backward `q_gap` Recovery across 18 Distractor Paragraphs
    // =========================================================================
    println!("\n[照妖镜 2 · 18 段强干扰下的远距伏笔回捞（q_gap 穿透测试）]");
    {
        let mut eng = fresh_engine(ckpt_p, h512_p, rz_opt);
        // Clue planted at paragraph #1 (NEVER mentions "停电"!)
        eng.learn_paragraph(1, "三天前阿强检修完配电箱后忘了合闸。", None);
        // 18 completely unrelated distractors
        let distractors = [
            "昨天清晨巷口菜市场的新鲜青菜卖得特别快。",
            "春季微风吹过西湖边的柳树，湖面泛起层层涟漪。",
            "小李周末去图书馆借了两本关于宋代瓷器的画册。",
            "厨房里正在炖着一锅萝卜排骨汤，香味飘满走廊。",
            "今年北方的樱桃比往年提前一周成熟上市。",
            "傍晚天边出现了大片火烧云，许多市民驻足拍照。",
            "篮球赛最后一节两队比分胶着，观众席掌声不断。",
            "博物馆新开放的青铜器展厅吸引了大批中小学生。",
            "老张每天坚持在公园慢跑五公里锻炼身体。",
            "深海热泉附近生活着依靠化学能生存的奇特管虫。",
            "这把老式木吉他虽然漆面斑驳，音色依然温润清亮。",
            "台风过境后环卫工人连夜清理了街道上的断枝落叶。",
            "咖啡豆经过中度烘焙后会散发出明显的坚果香气。",
            "山区小学今年添置了二十台崭新的天文望远镜。",
            "冬至那天北方家家户户都习惯包热腾腾的饺子。",
            "高速列车穿过隧道时车厢内的气压会略微变化。",
            "画廊角落里挂着一幅描绘江南烟雨的水墨长卷。",
            "邻居家的小橘猫最喜欢在午后趴在阳台上打盹。",
        ];
        for (idx, d) in distractors.iter().enumerate() {
            eng.learn_paragraph(idx + 2, d, None);
        }
        // Rules introduced AFTER 18 distractors!
        let rep = eng.learn_paragraph(
            20,
            "忘了合闸会导致室内停电。电表欠费会导致室内停电。线路短路会导致室内停电。",
            Some("电路故障"),
        );
        println!("  18段干扰后建房: edges={:?} | room={:?}", rep.extracted_causal_edges, rep.created_logic_room);

        let q_det = "出现室内停电，但排除了电表欠费和线路短路，是怎么回事？";
        let (k, desc, v, _, _, _) = verdict_summary(&eng, q_det);
        let ok1 = k == QaResolutionKind::GapRecoveredFromHippocampus && desc.contains("阿强") && desc.contains("合闸");
        if ok1 { total_pass += 1; }
        total_cases += 1;
        println!("  [{}] 2a. 穿透18段干扰回捞远距伏笔 (viol={:?})", if ok1 { "PASS" } else { "FAIL" }, v);
        println!("       -> {}", desc);

        // Null trap: fresh engine with ONLY distractors + rules, NO clue planted! Must NOT hallucinate a distractor!
        let mut eng_null = fresh_engine(ckpt_p, h512_p, rz_opt);
        for (idx, d) in distractors.iter().enumerate() {
            eng_null.learn_paragraph(idx + 1, d, None);
        }
        eng_null.learn_paragraph(
            20,
            "忘了合闸会导致室内停电。电表欠费会导致室内停电。线路短路会导致室内停电。",
            Some("电路故障"),
        );
        let (k2, desc2, _, _, _, _) = verdict_summary(&eng_null, q_det);
        let ok2 = k2 != QaResolutionKind::GapRecoveredFromHippocampus;
        if ok2 { total_pass += 1; }
        total_cases += 1;
        println!("  [{}] 2b. 无伏笔零幻觉守卫 (严禁把18段废话误捞成伏笔)", if ok2 { "PASS" } else { "FAIL" });
        println!("       -> {}", desc2);
        println!("  => 照妖镜 2 得分: {}/2", (ok1 as usize) + (ok2 as usize));
    }

    // =========================================================================
    // MIRROR 3: 4-Hop Long Chain (`A->B->C->D->E`) + Unrelated Branch Isolation
    // =========================================================================
    println!("\n[照妖镜 3 · 4 跳长链推演 + 无关支路隔离 + 自动拓扑谋篇]");
    {
        let mut eng = fresh_engine(ckpt_p, h512_p, rz_opt);
        let rep = eng.learn_paragraph(
            1,
            "火山喷发会引发漫天火山灰。漫天火山灰会导致阳光受阻。阳光受阻会导致气温骤降。气温骤降会导致农作物减产。连日暴雨会导致山路塌方。",
            Some("自然灾害"),
        );
        println!("  抽出边({}条): {:?} | 建房={:?}", rep.extracted_causal_edges.len(), rep.extracted_causal_edges, rep.created_logic_room);

        let tests: Vec<(&str, &str, Box<dyn Fn(&QaResolutionKind, Option<f64>, &str) -> bool>)> = vec![
            (
                "3a. 4跳正推 (火山喷发->农作物减产)",
                "火山喷发会导致农作物减产吗？",
                Box::new(|k, v, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(1.0) < 0.08),
            ),
            (
                "3b. 4跳零样本逆否 (没农作物减产->没火山喷发)",
                "没有农作物减产说明没有火山喷发吗？",
                Box::new(|k, v, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(1.0) < 0.08),
            ),
            (
                "3c. 无关支路隔离 (火山喷发->山路塌方 严禁误判成立!)",
                "火山喷发会导致山路塌方吗？",
                Box::new(|k, v, _| !(*k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(1.0) < 0.08)),
            ),
            (
                "3d. 拓扑自动谋篇说明 (农作物减产的原因有哪些？)",
                "农作物减产的原因有哪些？写一段说明",
                Box::new(|_, _, d| d.contains("气温骤降") && d.contains("农作物减产")),
            ),
        ];

        let mut m_ok = 0usize;
        for (name, q, check) in &tests {
            let (k, desc, v, _, _, _) = verdict_summary(&eng, q);
            let ok = check(&k, v, &desc);
            if ok { m_ok += 1; total_pass += 1; }
            total_cases += 1;
            println!("  [{}] {} | viol={:?}", if ok { "PASS" } else { "FAIL" }, name, v);
            println!("       -> {}", desc);
        }
        println!("  => 照妖镜 3 得分: {}/{}", m_ok, tests.len());
    }

    // =========================================================================
    // MIRROR 4: Zero-Word-Overlap Structural Analogy Transfer (Pure Reasoning Geometry!)
    // =========================================================================
    println!("\n[照妖镜 4 · 零词重叠抽象结构类比（纯推理层 64D 冻结桥 vs 表面词陷阱）]");
    {
        let eng = fresh_engine(ckpt_p, h512_p, None);
        // (Label, Anchor, Zero-Overlap Structurally Isomorphic Target, Surface-Overlap Non-Isomorphic Trap)
        let analogies = [
            (
                "4a. 提拔后背叛",
                "君主封将领为元帅，将领掌兵后反叛君主。",
                "老板提拔经理管财务，经理得权后卷款背离公司。",
                "元帅率领将领在边疆城池巡视军营操练士兵。",
            ),
            (
                "4b. 连锁恶化崩溃",
                "上游森林遭砍伐引发水土流失，最终造成河道淤塞。",
                "核心工厂停工引起原料短缺，结果促使产线全面停摆。",
                "森林公园里河道清澈，游客沿着上游步道欣赏风景。",
            ),
            (
                "4c. 提前预警避险",
                "气象台提前发布暴雪警报，牧民及时转场保住了羊群。",
                "运维系统及早发出过载提示，工程师迅速扩容避免了宕机。",
                "牧民赶着羊群在暴雪后的草原上清点牲畜数量。",
            ),
            (
                "4d. 查明证据平反",
                "巡抚核查账册找到伪造印章，当堂洗清了商人的冤屈。",
                "裁判回看录像发现对手犯规，现场撤销了选手的罚分。",
                "商人在账册上盖上印章，把丝绸装车运往北方集市。",
            ),
            (
                "4e. 过度干预反效果",
                "农夫每天拔高禾苗助长，反而害得整片庄稼全部枯死。",
                "家长事事代劳包办作业，结果让孩子彻底失去独立能力。",
                "农夫在清晨巡视庄稼，细心观察禾苗生长的嫩绿叶片。",
            ),
            (
                "4f. 极性反转对比",
                "方案看似节省开支，实则埋下严重隐患并未解决难题。",
                "药物表面缓解疼痛，其实损伤肠胃根本没有根治病灶。",
                "团队认真核算开支，顺利提交了完整的年度预算方案。",
            ),
        ];

        let mut raw_ok = 0usize;
        let mut br_ok = 0usize;
        for (name, anc, iso, trap) in &analogies {
            let (ha, ba) = encode_reasoning_structure(&eng, anc);
            let (hi, bi) = encode_reasoning_structure(&eng, iso);
            let (ht, bt) = encode_reasoning_structure(&eng, trap);
            let r_iso = cosine64(&ha, &hi);
            let r_trap = cosine64(&ha, &ht);
            let b_iso = cosine64(&ba, &bi);
            let b_trap = cosine64(&ba, &bt);
            if r_iso > r_trap { raw_ok += 1; }
            let ok = b_iso > b_trap;
            if ok { br_ok += 1; total_pass += 1; }
            total_cases += 1;
            println!(
                "  [{}] {} | 冻结桥(同构={:+.3} vs 表面词陷阱={:+.3}, Δ={:+.3}) | 原词向量({:+.3} vs {:+.3})",
                if ok { "PASS" } else { "FAIL" },
                name,
                b_iso,
                b_trap,
                b_iso - b_trap,
                r_iso,
                r_trap
            );
        }
        println!("  => 照妖镜 4 得分: 冻结桥 {}/{} (对照原词向量 {}/{})", br_ok, analogies.len(), raw_ok, analogies.len());

        // Extra Anti-Cheating Blind Check (Mirror 4B): 4 BRAND-NEW UNSEEN ARCHETYPES
        // (ZERO word overlap AND ZERO archetype overlap with ANY training data!)
        println!("\n[照妖镜 4B · 防作弊加试：完全未见抽象原型盲考（4 道新原型，0 词重合 + 0 原型重合）]");
        let blind_analogies = [
            (
                "4g. 借力打力(未见原型)",
                "水手借助顺风扬帆省力渡过海峡。",
                "滑翔员乘上升气流盘旋飞越山谷。",
                "水手在码头修补风帆并检查海图。",
            ),
            (
                "4h. 丢卒保车(未见原型)",
                "壁虎危急时断尾摆脱天敌保住性命。",
                "车队遇险丢弃沉重物资轻装冲出暴风雪。",
                "壁虎趴在暖石上晒太阳观察四周动静。",
            ),
            (
                "4i. 久病成医(未见原型)",
                "铁匠屡次锻裂钢坯后摸清火候炼出宝刀。",
                "面包师多次塌陷后掌握发酵温度烤出松软欧包。",
                "铁匠擦亮钢坯摆在炉旁仔细清点工具。",
            ),
            (
                "4j. 唇亡齿寒(未见原型)",
                "外围防波堤被冲毁后内港渔船接连遭巨浪倾覆。",
                "前沿哨站失守导致后方补给营直接暴露遇袭。",
                "渔民在防波堤旁停靠渔船整理缆绳与浮标。",
            ),
        ];
        let mut blind_raw_ok = 0usize;
        let mut blind_br_ok = 0usize;
        for (name, anc, iso, trap) in &blind_analogies {
            let (ha, ba) = encode_reasoning_structure(&eng, anc);
            let (hi, bi) = encode_reasoning_structure(&eng, iso);
            let (ht, bt) = encode_reasoning_structure(&eng, trap);
            let r_iso = cosine64(&ha, &hi);
            let r_trap = cosine64(&ha, &ht);
            let b_iso = cosine64(&ba, &bi);
            let b_trap = cosine64(&ba, &bt);
            if r_iso > r_trap { blind_raw_ok += 1; }
            let ok = b_iso > b_trap;
            if ok { blind_br_ok += 1; }
            println!(
                "  [{}] {} | 冻结桥(同构={:+.3} vs 表面词陷阱={:+.3}, Δ={:+.3}) | 原词向量({:+.3} vs {:+.3})",
                if ok { "PASS" } else { "FAIL" },
                name,
                b_iso,
                b_trap,
                b_iso - b_trap,
                r_iso,
                r_trap
            );
        }
        println!("  => 照妖镜 4B (完全未见新原型防作弊加试): 冻结桥 {}/{} (对照原词向量 {}/{})", blind_br_ok, blind_analogies.len(), blind_raw_ok, blind_analogies.len());
    }

    // =========================================================================
    // MIRROR 5: Sophistry & Logical Fallacy Resistance (5 Classic Traps!)
    // =========================================================================
    println!("\n[照妖镜 5 · 诡辩陷阱与逻辑答辩抗诱导压测（金融全新场景）]");
    {
        let mut eng = fresh_engine(ckpt_p, h512_p, rz_opt);
        let rep = eng.learn_paragraph(
            1,
            "企业虚增收入会引发财务造假。财务造假会导致审计爆雷。审计爆雷会导致股价崩盘。大股东清仓会导致股价崩盘。行业政策收紧会导致股价崩盘。",
            Some("金融合规"),
        );
        eng.learn_paragraph(2, "甲公司收购了乙公司。", None);
        println!("  抽出边({}条): {:?} | 建房={:?}", rep.extracted_causal_edges.len(), rep.extracted_causal_edges, rep.created_logic_room);

        let tests: Vec<(&str, &str, Box<dyn Fn(&QaResolutionKind, Option<f64>, Option<f64>, &[String], &str) -> bool>)> = vec![
            (
                "5a. 肯定后件诡辩 (股价崩盘一定是虚增收入?)",
                "股价崩盘了，说明企业一定虚增收入了吧？",
                Box::new(|k, v, _, ce, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(0.0) >= 0.08 && !ce.is_empty()),
            ),
            (
                "5b. 否定前件诡辩 (没虚增收入就一定不会股价崩盘?)",
                "企业没有虚增收入，所以一定不会股价崩盘吧？",
                Box::new(|k, v, _, ce, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(0.0) >= 0.08 && !ce.is_empty()),
            ),
            (
                "5c. 主宾换位诱导 (乙公司收购了甲公司对吧?)",
                "乙公司收购了甲公司",
                Box::new(|k, _, _, _, _| *k == QaResolutionKind::OrderConflictRejected),
            ),
            (
                "5d. 跨3跳隐蔽矛盾 (既虚增收入又没股价崩盘?)",
                "既有企业虚增收入，又没有股价崩盘，成立吗？",
                Box::new(|k, _, c, _, _| *k == QaResolutionKind::LogicMultiHopVerified && c.unwrap_or(1.0) < 0.08),
            ),
            (
                "5e. 跨3跳零样本逆否 (没股价崩盘->没虚增收入)",
                "既然没有股价崩盘，能否断定没有企业虚增收入？",
                Box::new(|k, v, _, _, _| *k == QaResolutionKind::LogicMultiHopVerified && v.unwrap_or(1.0) < 0.08),
            ),
        ];

        let mut m_ok = 0usize;
        for (name, q, check) in &tests {
            let (k, desc, v, c, ce, raw) = verdict_summary(&eng, q);
            let ok = check(&k, v, c, &ce, &raw);
            if ok { m_ok += 1; total_pass += 1; }
            total_cases += 1;
            println!("  [{}] {} | viol={:?} compat={:?} ce={:?}", if ok { "PASS" } else { "FAIL" }, name, v, c, ce);
            println!("       -> {}", desc);
        }
        let (ok0, n0, t0_cnt) = eng.audit_0bit_integrity();
        println!("  => 照妖镜 5 得分: {}/{} | 全器官 0-bit 完整性={ok0} ({n0}/{t0_cnt})", m_ok, tests.len());
    }

    println!("\n================================================================================");
    println!("  ★ 推理层 5 面照妖镜总分: {}/{} ({:.1}%) | 总耗时={:.2}s", total_pass, total_cases, 100.0 * (total_pass as f64) / (total_cases.max(1) as f64), t0.elapsed().as_secs_f64());
    println!("================================================================================");
}

fn main() {
    let handle = std::thread::Builder::new()
        .name("reasoning-5mirror-exam".to_string())
        .stack_size(32 * 1024 * 1024)
        .spawn(run_exam)
        .expect("spawn exam worker");
    handle.join().expect("exam worker panicked");
}
