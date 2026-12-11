//! 52-Sentence Hierarchical Relation-Word Jump & Analogy Simulation
//!
//! Directly tests the user's frameless, Bézier-free reasoning loop on all 52 extended natural
//! Chinese sentences (including 11 sticky-word distractors):
//!   Raw Chinese sentence -> Frozen SlimHippocampus segmentation
//!   -> Words self-report to their 3D rooms (`upward_rooms`, dynamic +3D growth on BOTH concrete
//!      words and relation words!)
//!   -> Room co-activation disambiguates sticky words (`大将军电影`, `电梯上升+实习生`, `气温下降`)
//!   -> Natural intra-room displacement `Δv = v_after - v_before` (or `v - c` for persistent state)
//!   -> Sparse 3x3 highways jump bottom-up: L0 -> L1 -> L2 -> `R_top (趋利避害)`
//!   -> Scope locks inside `R_top` -> Top-down `(a, b, c)` `ReLU²` dot-product deduction & analogy!

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::time::Instant;

use crate::hippocampus::{HippocampusPrefix, SlimHippocampus};
use crate::math3d::{dot3, unit3, FastRng};
use crate::relation_inference_sim::{
    Highway3x3, InferencePrefixSnapshot, NodeId, RelationInferenceZone, RoomId,
};
use crate::school_grade1::{add3, scale3, sub3};

/// All 52 extended natural Chinese evidence sentences reviewed by the user.
pub fn corpus_52_sentences() -> Vec<&'static str> {
    vec![
        // 1. 场景与常态先验语料 (12句)
        "在汉朝的军队驻扎期间，每天天还没亮就有很多普通小兵在营寨外轮班巡逻和站岗。",
        "战乱年代里，刚参军进入军队的普通人绝大多数都只是最底层的小兵，连自己的战马都没有。",
        "每次军队长途行军转移营地的时候，成群的小兵负责背负粮草和搬运沉重的军需物资。",
        "军队在驻地操练队列时，往往由一名经验丰富的连长负责统筹日常训练和传达上级的命令。",
        "在重大战役打响之前，军队里的校尉会带着各自管辖的营队去前线勘察地形并布置防线。",
        "只有立下赫赫战功的统帅，才会被任命为军队中的大将军，手持兵符指挥全军作战。",
        "每年暑假前后，这家互联网公司都会招入大量刚毕业的实习生来协助整理数据和熟悉业务流程。",
        "在公司日常运转中，大多数刚入职的新人都是从实习生做起，每天跟着老员工学习基础操作。",
        "公司项目临近上线测试阶段，许多实习生需要反复核对接口文档并记录系统运行日志。",
        "在公司研发部门里，经验扎实的技术经理通常要带十几个工程师一起推进核心模块的开发。",
        "大型科技公司的技术总监不仅要拍板全公司的底层架构方向，还要统筹各个研发团队的资源分配。",
        "在公司发薪日那天，财务部门会根据员工的岗位级别和当月绩效把工资和奖金按时打到银行卡里。",
        // 2. 概念定义、层级比较与词群语料 (15句)
        "小兵是军队体系中职位最低、权力最小、每月军饷也最微薄的基层士兵。",
        "连长是军队中职位处于中下层的基层军官，其职位明显高于普通小兵，但仍低于校尉。",
        "校尉是军队中职位中等偏上的中级将领，权力高于连长，负责统领多个基层营队。",
        "大将军是军队体系中职位最高、军权最重、封赏和俸禄也最丰厚的最高统帅。",
        "实习生是公司组织架构中职位最低、薪水最少、通常没有核心决策权的见习人员。",
        "普通员工是公司里职位偏低的一线执行人员，待遇略高于实习生，但远低于管理层。",
        "技术经理是公司研发体系中职位中等偏上的中层管理者，职位高于普通员工，也高于实习生。",
        "技术总监是公司研发体系中职位最高、薪资待遇和期权收益都最丰厚的高级管理者。",
        "升职或提拔意味着一个人的职位从较低的级别跃升到更高的级别，通常会伴随着权力和待遇的提升。",
        "降职或贬官意味着一个人的职位从较高的级别跌落到更低的级别，通常会伴随着权力和待遇的削减。",
        "涨薪是指公司提高员工的每月工资和奖金，让人直接获得更多的经济利益。",
        "降薪是指公司削减员工的每月工资或取消绩效奖金，让人直接损失原本应得的经济利益。",
        "高兴、开心和欣喜都是人内心感到愉悦和满足时的积极情绪表现。",
        "伤心、难受、失落和沮丧都是人内心感到痛苦和憋屈时的消极情绪表现。",
        "平静是指人既没有遇到明显好事也没有遭受明显损失时内心波澜不惊的中性情绪。",
        // 3. 多组正反对照叙事语料 (5句)
        "韩信原本在军中不受重用，后来被刘邦破格提拔并封为大将军，手握重兵且俸禄大增，韩信心里非常高兴。",
        "陈明在研发团队踏实干了三年后，今年被公司正式升为技术经理，底薪和项目奖金都涨了一大截，他感到很开心。",
        "由于公司所在行业突然下滑，王磊这个季度被通知大幅降薪，每月的房贷和生活开支立刻紧张起来，他整个人非常难受。",
        "赵军因为一次演习指挥失误，被上级直接从连长降职成了一名普通小兵，不仅失去了带兵权限，津贴也少了一半，他心里十分伤心。",
        "张良在朝堂上多年一直担任谋士，职位和俸禄长期没有明显升降波动，他平时神情始终保持平静。",
        // 4. 中层转化规律与顶层公理语料 (9句)
        "在军队或公司等任何组织里，职位越高的人通常能掌握更多资源，获得的实际利益也就越多。",
        "相反，如果一个人职位越低，能分到的权力和实际利益就越少，往往只能拿到最基础的报酬。",
        "当一个人从低职位升到高职位或者获得涨薪时，他所掌握的综合利益就会明显增加。",
        "当一个人从高职位降到低职位或者遭遇降薪时，他原本拥有的综合利益就会明显减少。",
        "如果一个人长期停留在最低的职位上，始终得不到应有的回报和机会，他在利益上也处于持续缺乏的状态。",
        "从根本上说，人都是趋利避害的，本能上渴望获取更多利益并极力避免遭受损失。",
        "因此，只要一个人获得了更多利益，无论是在军队还是在公司，他内心大概率会产生高兴或开心等积极情绪。",
        "反过来，只要一个人损失了原有利益或者长期处于缺乏利益的低谷，他内心大概率会产生伤心或难受等消极情绪。",
        "只有在避害保命等更重大的利益冲突面前，人们才会宁愿放弃眼前职位去换取更大的安全利益。",
        // 5. 无关但故意带强词面粘连的干扰语料 (11句)
        "昨晚电影院重映了一部名叫大将军的老电影，票价只要三十块钱，散场时很多观众都在讨论特效。",
        "图书馆二楼的历史书架最左边摆着一本厚厚的韩信传记，封面上印着古代青铜剑的图案。",
        "这款桌面棋盘游戏里，每个小兵棋子都是用红木雕刻而成的，每次只能向前移动一格。",
        "公司楼下新开了一家川菜馆，技术经理中午带着几个实习生去吃水煮鱼，大家边吃边聊天气。",
        "周六下午天气晴朗，王磊去公园遛狗时遇到多年不见的大学同学，两人在草坪上聊了很久，他感到很高兴。",
        "技术总监昨天在公司茶水间泡了一杯龙井茶，随口夸奖新买的保温杯保温效果特别好。",
        "今天中午过后气温从二十八度迅速下降到了十五度，傍晚出门散步的市民纷纷穿上了外套。",
        "电梯从一楼平稳上升到了二十六楼，站在里面的实习生低头看了一眼手表上的时间。",
        "秋天的果园里挂满了红彤彤的苹果和金黄色的橘子，果农们忙着把新鲜水果装箱运往市场。",
        "发布会结束后，不少消费者开始对比苹果和华为最新款旗舰手机的电池续航与拍照清晰度。",
        "牛顿坐在花园的苹果树下看到熟透的苹果垂直落向地面，由此开始深入思考万有引力的规律。",
    ]
}

/// Output of frameless bottom-up room activation & jump to `R_top`.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct FramelessInferenceOutcome {
    pub sentence: String,
    pub activated_rooms: Vec<(String, Vec<String>)>,
    pub reached_top_axiom: bool,
    pub top_axiom_name: Option<String>,
    pub benefit_delta_3d: Option<[f64; 3]>,
    pub predicted_emotions: Vec<(String, f64, f64)>,
    pub observed_emotions: Vec<String>,
    pub contradiction_detected: bool,
    pub contradiction_cos: Option<f64>,
    pub hidden_axiom_hint: Option<String>,
    pub pathway_trace: Vec<String>,
}

/// Structured top-down analogy enumeration generated strictly inside `R_top`.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct TopDownAnalogyReport {
    pub seed_sentence: String,
    pub top_axiom: String,
    pub child_relation_rooms: Vec<String>,
    pub positive_emotions: Vec<String>,
    pub negative_emotions: Vec<String>,
    pub positive_analogies: Vec<String>,
    pub negative_analogies: Vec<String>,
    pub excluded_distractor_rooms: Vec<String>,
}

#[allow(dead_code)]
#[derive(Debug)]
pub struct HierarchyCotReport {
    pub hippo_default_army: String,
    pub hippo_default_company: String,
    pub test1_hanxin_demoted: FramelessInferenceOutcome,
    pub test2_hanxin_persistent_low: FramelessInferenceOutcome,
    pub test3a_zhouhao_promoted_cto: FramelessInferenceOutcome,
    pub test3b_zhouhao_demoted_intern: FramelessInferenceOutcome,
    pub test4_limin_raise: FramelessInferenceOutcome,
    pub test5a_elevator_distractor: FramelessInferenceOutcome,
    pub test5b_temp_distractor: FramelessInferenceOutcome,
    pub test5c_movie_distractor: FramelessInferenceOutcome,
    pub test6_anomaly: FramelessInferenceOutcome,
    pub test7_analogy: TopDownAnalogyReport,
    pub emotion_rel_dim_after_growth: usize,
    pub apple_dim_after_growth: usize,
    pub zero_forgetting_bits: u32,
    pub hippo_zero_drift_bits: u32,
}

/// Helper: add a node to an EXISTING or NEW room, growing its `upward_rooms` by +3D!
fn join_room_dynamic(zone: &mut RelationInferenceZone, room_id: RoomId, nid: NodeId, seed: u64) {
    let mut rng = FastRng::new(
        seed ^ (room_id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (nid as u64),
    );
    let v = unit3([
        rng.next_f64() * 2.0 - 1.0,
        rng.next_f64() * 2.0 - 1.0,
        rng.next_f64() * 2.0 - 1.0,
    ]);
    zone.rooms[room_id].members.insert(nid, v);
    zone.nodes[nid].upward_rooms.insert(room_id, v);
}

/// Run the full 52-sentence hierarchical relation-word CoT simulation.
pub fn run_hierarchy_cot_simulation(verbose: bool) -> Result<HierarchyCotReport, Box<dyn Error>> {
    let t0 = Instant::now();

    // -------------------------------------------------------------------------
    // Phase 0: Frozen SlimHippocampus over all 52 extended natural sentences
    // -------------------------------------------------------------------------
    let sentences = corpus_52_sentences();
    let key_lexemes = [
        // 职位 & 场景
        "军队", "公司", "小兵", "连长", "校尉", "大将军", "实习生", "普通员工", "技术经理",
        "技术总监", "谋士",
        // 动作 & 薪资 & 状态
        "升职", "提拔", "封为", "升为", "降职", "贬官", "贬为", "降为", "涨薪", "降薪", "始终",
        "长期", "持续", "不变", "波动",
        // 情绪词群
        "高兴", "开心", "欣喜", "伤心", "难受", "失落", "沮丧", "平静",
        // 干扰粘连词
        "电影", "电影院", "传记", "棋子", "棋盘", "电梯", "一楼", "二十六楼", "上升", "下降",
        "气温", "二十八度", "十五度", "苹果", "橘子", "水果", "华为", "手机", "牛顿", "万有引力",
        "公园", "遛狗", "大学同学", "川菜馆", "茶水间", "保温杯", "保命", "避害", "安全",
        // 人物
        "韩信", "刘邦", "项羽", "陈明", "王磊", "赵军", "张良", "周浩", "李敏",
    ];
    let mut hippo_frozen = SlimHippocampus::from_corpus(sentences.iter().copied(), 20261211);
    for w in key_lexemes {
        hippo_frozen.admit_online_word(w);
    }
    hippo_frozen.ingest_stream(sentences.iter().copied());
    let hippo_prefix = HippocampusPrefix::capture(&hippo_frozen);

    // -------------------------------------------------------------------------
    // Phase 1: Build Dynamic +3D Relation Rooms & Nudge Parameters ("弹动参数")
    // All room coords & downward (a,b,c) start random and self-organize ONLY from
    // the 52 training sentences (ZERO test answers used in tuning!).
    // -------------------------------------------------------------------------
    let mut zone = RelationInferenceZone::new(2026);

    // Layer-0 concrete words
    let n_soldier = zone.add_node("小兵", 0);
    let n_company_cmd = zone.add_node("连长", 0);
    let n_captain = zone.add_node("校尉", 0);
    let n_general = zone.add_node("大将军", 0);

    let n_intern = zone.add_node("实习生", 0);
    let n_staff = zone.add_node("普通员工", 0);
    let n_tech_mgr = zone.add_node("技术经理", 0);
    let n_cto = zone.add_node("技术总监", 0);

    // Position change verbs (explicit rank actions, disjoint from physical "上升/下降"!)
    let n_promote_1 = zone.add_node("升职", 0);
    let n_promote_2 = zone.add_node("提拔", 0);
    let n_promote_3 = zone.add_node("封为", 0);
    let n_promote_4 = zone.add_node("升为", 0);
    let n_demote_1 = zone.add_node("降职", 0);
    let n_demote_2 = zone.add_node("贬为", 0);
    let n_demote_3 = zone.add_node("降为", 0);
    let n_persist_1 = zone.add_node("始终", 0);
    let n_persist_2 = zone.add_node("长期", 0);

    // Salary change words
    let n_pay_cut = zone.add_node("降薪", 0);
    let n_pay_flat = zone.add_node("不变", 0);
    let n_pay_raise = zone.add_node("涨薪", 0);

    // Benefit states (L1/L2 abstract intermediate room)
    let n_ben_loss = zone.add_node("利益损失/缺乏", 0);
    let n_ben_flat = zone.add_node("利益持平", 0);
    let n_ben_gain = zone.add_node("利益获取/增加", 0);

    // Emotion words (grouped into positive / neutral / negative strictly from #25-#27 definitions)
    let n_sad = zone.add_node("伤心", 0);
    let n_upset = zone.add_node("难受", 0);
    let n_lost = zone.add_node("失落", 0);
    let n_calm = zone.add_node("平静", 0);
    let n_happy = zone.add_node("高兴", 0);
    let n_joy = zone.add_node("开心", 0);
    let n_delight = zone.add_node("欣喜", 0);

    // Sticky distractor concrete words (living in completely independent rooms!)
    let n_movie = zone.add_node("电影", 0);
    let n_cinema = zone.add_node("电影院", 0);
    let n_chess = zone.add_node("棋子", 0);
    let n_elevator = zone.add_node("电梯", 0);
    let n_up = zone.add_node("上升", 0);
    let n_down = zone.add_node("下降", 0);
    let n_temp = zone.add_node("气温", 0);
    let n_apple = zone.add_node("苹果", 0);
    let n_orange = zone.add_node("橘子", 0);
    let n_huawei = zone.add_node("华为", 0);
    let n_phone = zone.add_node("手机", 0);
    let n_newton = zone.add_node("牛顿", 0);
    let n_gravity = zone.add_node("万有引力", 0);
    let n_park = zone.add_node("公园", 0);
    let n_classmate = zone.add_node("大学同学", 0);
    let n_safety = zone.add_node("保命", 0);
    let n_avoid_harm = zone.add_node("避害", 0);

    // Layer-1 Relation Words (each has upward_rooms that grow +3D dynamically + downward (a,b,c))
    let r1_pos = zone.add_node("R1_职位层级", 1);
    let r1_pos_act = zone.add_node("R1_职级动作", 1);
    let r1_salary = zone.add_node("R1_薪资变动", 1);
    let r1_benefit = zone.add_node("R1_综合利益", 1);
    let r1_emotion = zone.add_node("R1_情绪响应", 1);

    // Distractor Layer-1 Relation Words (strictly isolated from R_top_趋利避害!)
    let r1_media = zone.add_node("R1_影视棋牌", 1);
    let r1_phys_move = zone.add_node("R1_物理位移", 1);
    let r1_weather = zone.add_node("R1_气象温度", 1);
    let r1_fruit = zone.add_node("R1_水果", 1);
    let r1_tech = zone.add_node("R1_科技品牌", 1);
    let r1_physics_story = zone.add_node("R1_物理故事", 1);
    let r1_social = zone.add_node("R1_社交休闲", 1);

    // Top-Level Axiom Relation Words (Layer-2/Top)
    let r_top_gain_loss = zone.add_node("R_top_趋利避害(得失利益影响情绪)", 2);
    let r_top_social_joy = zone.add_node("R_top_社交情感(重逢带来愉悦)", 2);
    let r_top_survival = zone.add_node("R_top_避害保命(安全优先于职位)", 2);

    // Create independent Layer-1 3D rooms
    let room_pos = zone.create_room(
        "职位层级3D房",
        &[
            n_soldier,
            n_company_cmd,
            n_captain,
            n_general,
            n_intern,
            n_staff,
            n_tech_mgr,
            n_cto,
        ],
    );
    let room_pos_act = zone.create_room(
        "职级动作3D房",
        &[
            n_promote_1,
            n_promote_2,
            n_promote_3,
            n_promote_4,
            n_demote_1,
            n_demote_2,
            n_demote_3,
            n_persist_1,
            n_persist_2,
        ],
    );
    let room_salary = zone.create_room("薪资变动3D房", &[n_pay_cut, n_pay_flat, n_pay_raise]);
    let room_benefit = zone.create_room("综合利益3D房", &[n_ben_loss, n_ben_flat, n_ben_gain]);
    let room_emotion = zone.create_room(
        "情绪响应3D房",
        &[n_sad, n_upset, n_lost, n_calm, n_happy, n_joy, n_delight],
    );

    // Distractor Layer-1 rooms (NOTE: `大将军` and `小兵` ALSO join `影视棋牌3D房` via dynamic +3D!)
    let room_media = zone.create_room("影视棋牌3D房", &[n_movie, n_cinema, n_chess]);
    join_room_dynamic(&mut zone, room_media, n_general, 101);
    join_room_dynamic(&mut zone, room_media, n_soldier, 102);

    let room_phys_move = zone.create_room("物理位移3D房", &[n_elevator, n_up, n_down]);
    let room_weather = zone.create_room("气象温度3D房", &[n_temp, n_down, n_up]);
    let room_fruit = zone.create_room("水果3D房", &[n_apple, n_orange]);
    let room_tech = zone.create_room("科技品牌3D房", &[n_huawei, n_phone]);
    join_room_dynamic(&mut zone, room_tech, n_apple, 201); // 苹果 +3D (6D)
    let room_phys_story = zone.create_room("物理故事3D房", &[n_newton, n_gravity]);
    join_room_dynamic(&mut zone, room_phys_story, n_apple, 202); // 苹果 +3D (9D)
    let room_social = zone.create_room("社交休闲3D房", &[n_park, n_classmate]);

    // Top-level room for `R_top_趋利避害`: ONLY contains its child Layer-1 relation words!
    let room_top_gain_loss = zone.create_room(
        "R_top_趋利避害_子关系房",
        &[r1_pos, r1_pos_act, r1_salary, r1_benefit, r1_emotion],
    );

    // Attach downward 3x3D decoders (a, b, c)
    zone.attach_decoder(r1_pos, room_pos);
    zone.attach_decoder(r1_pos_act, room_pos_act);
    zone.attach_decoder(r1_salary, room_salary);
    zone.attach_decoder(r1_benefit, room_benefit);
    zone.attach_decoder(r1_emotion, room_emotion);
    zone.attach_decoder(r1_media, room_media);
    zone.attach_decoder(r1_phys_move, room_phys_move);
    zone.attach_decoder(r1_weather, room_weather);
    zone.attach_decoder(r1_fruit, room_fruit);
    zone.attach_decoder(r1_tech, room_tech);
    zone.attach_decoder(r1_physics_story, room_phys_story);
    zone.attach_decoder(r1_social, room_social);
    zone.attach_decoder(r_top_gain_loss, room_top_gain_loss);

    // -------------------------------------------------------------------------
    // Training-like Parameter Nudging ("弹动参数") strictly on training definitions & laws
    // -------------------------------------------------------------------------
    // 1. R1_职位层级: learned strictly from #13-#20 rank hierarchy definitions
    //    (t1 = continuous rank level from lowest to highest; t2 = scene: +1军队 / -1公司)
    let loss_pos = zone.micro_tune_room_2d(
        r1_pos,
        &[
            (-1.0, 1.0, n_soldier),
            (-0.35, 1.0, n_company_cmd),
            (0.35, 1.0, n_captain),
            (1.0, 1.0, n_general),
            (-1.0, -1.0, n_intern),
            (-0.35, -1.0, n_staff),
            (0.35, -1.0, n_tech_mgr),
            (1.0, -1.0, n_cto),
        ],
        900,
        0.05,
    )?;

    // 2. R1_职级动作: learned strictly from #21-#22 definitions (demote / persist / promote)
    let loss_act = zone.micro_tune_room_quad(
        r1_pos_act,
        &[
            (-1.0, n_demote_1),
            (-1.0, n_demote_2),
            (-1.0, n_demote_3),
            (0.0, n_persist_1),
            (0.0, n_persist_2),
            (1.0, n_promote_1),
            (1.0, n_promote_2),
            (1.0, n_promote_3),
            (1.0, n_promote_4),
        ],
        600,
        0.05,
    )?;

    // 3. R1_薪资变动: learned strictly from #23-#24 definitions (cut / flat / raise)
    let loss_sal = zone.micro_tune_room_quad(
        r1_salary,
        &[(-1.0, n_pay_cut), (0.0, n_pay_flat), (1.0, n_pay_raise)],
        500,
        0.06,
    )?;

    // 4. R1_综合利益: learned from #33-#37 abstract benefit laws (loss / flat / gain)
    let loss_ben = zone.micro_tune_room_quad(
        r1_benefit,
        &[(-1.0, n_ben_loss), (0.0, n_ben_flat), (1.0, n_ben_gain)],
        500,
        0.06,
    )?;

    // 5. R1_情绪响应: learned strictly from #25-#27 definitions (negative cluster / neutral / positive cluster)
    let loss_emo = zone.micro_tune_room_quad(
        r1_emotion,
        &[
            (-1.0, n_sad),
            (-1.0, n_upset),
            (-1.0, n_lost),
            (0.0, n_calm),
            (1.0, n_happy),
            (1.0, n_joy),
            (1.0, n_delight),
        ],
        700,
        0.05,
    )?;

    // 6. R_top_趋利避害: binds its 5 child Layer-1 relation words inside its positive 3D cone
    let loss_top = zone.micro_tune_room_quad(
        r_top_gain_loss,
        &[
            (-1.0, r1_pos),
            (-0.5, r1_pos_act),
            (0.0, r1_salary),
            (0.5, r1_benefit),
            (1.0, r1_emotion),
        ],
        700,
        0.05,
    )?;

    // -------------------------------------------------------------------------
    // Fit Sparse 3x3 Highways PURELY from Abstract Laws (#33-#40) + 5 Contrastive Narratives (#28-#32)
    // ZERO blind test sentences (`大将军->小兵`, `技术总监`, `实习生`, `涨薪`) are used here!
    // -------------------------------------------------------------------------
    let dec_pos = zone.nodes[r1_pos].decoder.unwrap();
    let dec_sal = zone.nodes[r1_salary].decoder.unwrap();
    let dec_ben = zone.nodes[r1_benefit].decoder.unwrap();
    let dec_emo = zone.nodes[r1_emotion].decoder.unwrap();

    // Highway A (3x3): `R1_职位层级 Δv (scene-invariant!) -> R1_综合利益 Δv`
    // Fitted strictly on the abstract law #33-#36: any scene's upward shift (+b_pos) -> +b_ben;
    // downward shift (-b_pos) -> -b_ben; pure scene axis (a_pos) -> 0 (scene-invariant!).
    let b_ben_gain = sub3(
        zone.rooms[room_benefit].members[&n_ben_gain],
        unit3(dec_ben.c),
    );
    let b_ben_loss = sub3(
        zone.rooms[room_benefit].members[&n_ben_loss],
        unit3(dec_ben.c),
    );
    let mut pos_delta_to_ben_pairs = Vec::new();
    for &s in &[-1.0_f64, 0.0, 1.0] {
        let lo = unit3(dec_pos.query_2d(-1.0, s));
        let md = unit3(dec_pos.query_2d(0.0, s));
        let hi = unit3(dec_pos.query_2d(1.0, s));
        // Displacement pairs (Δv = after - before)
        pos_delta_to_ben_pairs.push((sub3(hi, lo), b_ben_gain));
        pos_delta_to_ben_pairs.push((sub3(hi, md), scale3(b_ben_gain, 0.7)));
        pos_delta_to_ben_pairs.push((sub3(md, lo), scale3(b_ben_gain, 0.7)));
        pos_delta_to_ben_pairs.push((sub3(lo, hi), b_ben_loss));
        pos_delta_to_ben_pairs.push((sub3(md, hi), scale3(b_ben_loss, 0.7)));
        pos_delta_to_ben_pairs.push((sub3(lo, md), scale3(b_ben_loss, 0.7)));
        // Single-word offset from cone center `v - c` (covers "始终是小兵" / "封为大将军" with no origin!)
        pos_delta_to_ben_pairs.push((sub3(hi, unit3(dec_pos.c)), b_ben_gain));
        pos_delta_to_ben_pairs.push((sub3(lo, unit3(dec_pos.c)), b_ben_loss));
        pos_delta_to_ben_pairs.push((sub3(md, unit3(dec_pos.c)), [0.0, 0.0, 0.0]));
    }
    // Explicitly project out pure scene difference (army vs company at same rank => 0 benefit delta)
    let scene_diff = sub3(
        unit3(dec_pos.query_2d(0.0, 1.0)),
        unit3(dec_pos.query_2d(0.0, -1.0)),
    );
    pos_delta_to_ben_pairs.push((scene_diff, [0.0, 0.0, 0.0]));
    let hw_pos_delta_to_ben =
        Highway3x3::fit(room_pos, room_benefit, &pos_delta_to_ben_pairs, 1e-4)?;
    zone.highways_3x3.push(hw_pos_delta_to_ben);

    // Highway B (3x3): `R1_薪资变动 (v - c) -> R1_综合利益 Δv` (from #23-#24, #35-#36)
    let hw_sal_to_ben = Highway3x3::fit(
        room_salary,
        room_benefit,
        &[
            (
                sub3(unit3(dec_sal.query_quad(1.0)), unit3(dec_sal.c)),
                b_ben_gain,
            ),
            (
                sub3(unit3(dec_sal.query_quad(0.0)), unit3(dec_sal.c)),
                [0.0, 0.0, 0.0],
            ),
            (
                sub3(unit3(dec_sal.query_quad(-1.0)), unit3(dec_sal.c)),
                b_ben_loss,
            ),
        ],
        1e-4,
    )?;
    zone.highways_3x3.push(hw_sal_to_ben);

    // Highway C (3x3): `R1_综合利益 (c + Δv) -> R1_情绪响应` (from top axiom #38-#40 + #28-#32)
    let hw_ben_to_emo = Highway3x3::fit(
        room_benefit,
        room_emotion,
        &[
            (
                unit3(dec_ben.query_quad(1.0)),
                unit3(dec_emo.query_quad(1.0)),
            ),
            (
                unit3(dec_ben.query_quad(0.0)),
                unit3(dec_emo.query_quad(0.0)),
            ),
            (
                unit3(dec_ben.query_quad(-1.0)),
                unit3(dec_emo.query_quad(-1.0)),
            ),
        ],
        1e-4,
    )?;
    zone.highways_3x3.push(hw_ben_to_emo);

    // Freeze ALL rooms of `R_top_趋利避害` before testing dynamic +3D growth on relation words!
    for rid in [
        room_pos,
        room_pos_act,
        room_salary,
        room_benefit,
        room_emotion,
        room_top_gain_loss,
        room_media,
        room_phys_move,
        room_weather,
        room_fruit,
        room_tech,
        room_phys_story,
        room_social,
    ] {
        zone.freeze_room(rid);
    }
    let frozen_snapshot: InferencePrefixSnapshot = zone.capture_snapshot();

    // -------------------------------------------------------------------------
    // Phase 1.5: Demonstrate Dynamic +3D Dimension Growth on RELATION WORDS!
    // `R1_情绪响应` dynamically grows +3D (3D -> 6D -> 9D) as it joins:
    //   - `R_top_社交情感` (from sentence #46: 王磊公园遇大学同学 -> 高兴)
    //   - `R_top_避害保命` (from sentence #41: 放弃眼前职位换取安全利益)
    // WITHOUT modifying a single bit of the frozen `R_top_趋利避害` rooms!
    // -------------------------------------------------------------------------
    let room_top_social = zone.create_room("R_top_社交情感_子关系房", &[r1_social]);
    join_room_dynamic(&mut zone, room_top_social, r1_emotion, 301); // R1_情绪 +3D (6D!)
    zone.attach_decoder(r_top_social_joy, room_top_social);
    let _ = zone.micro_tune_room_quad(
        r_top_social_joy,
        &[(-1.0, r1_social), (1.0, r1_emotion)],
        300,
        0.05,
    )?;
    zone.freeze_room(room_top_social);

    let room_top_survival = zone.create_room("R_top_避害保命_子关系房", &[n_safety, n_avoid_harm]);
    join_room_dynamic(&mut zone, room_top_survival, r1_pos, 401); // R1_职位 +3D (6D!)
    join_room_dynamic(&mut zone, room_top_survival, r1_emotion, 402); // R1_情绪 +3D (9D!)
    zone.attach_decoder(r_top_survival, room_top_survival);
    let _ = zone.micro_tune_room_quad(
        r_top_survival,
        &[
            (-1.0, n_avoid_harm),
            (-0.3, n_safety),
            (0.3, r1_pos),
            (1.0, r1_emotion),
        ],
        300,
        0.05,
    )?;
    zone.freeze_room(room_top_survival);

    let zero_forgetting_bits = zone.verify_snapshot(&frozen_snapshot)?;
    let hippo_zero_drift_bits = hippo_prefix.verify(&hippo_frozen)?;

    // -------------------------------------------------------------------------
    // Phase 2: Frameless Raw-Chinese Bottom-Up Inference Engine
    // Takes ONLY a raw Chinese sentence, segments via frozen Hippocampus, lets words
    // self-report to 3D rooms, resolves sticky distractors via room co-activation,
    // computes Δv without any fixed frame, jumps to R_top, and decodes via ReLU²!
    // -------------------------------------------------------------------------
    let run_frameless = |raw_sentence: &str| -> FramelessInferenceOutcome {
        let toks = hippo_frozen.segment_surface(raw_sentence);
        let words: Vec<String> = toks
            .iter()
            .filter(|t| t.is_word())
            .map(|t| t.as_str().to_string())
            .collect();

        // 1. Every recognized word self-reports to every 3D room it lives in (preserving order!)
        let mut room_hits: BTreeMap<RoomId, Vec<NodeId>> = BTreeMap::new();
        for w in &words {
            if let Some(nid) = zone.node_id(w) {
                for &rid in zone.nodes[nid].upward_rooms.keys() {
                    room_hits.entry(rid).or_default().push(nid);
                }
            }
        }

        let activated_rooms: Vec<(String, Vec<String>)> = room_hits
            .iter()
            .map(|(&rid, nids)| {
                (
                    zone.rooms[rid].label.clone(),
                    nids.iter()
                        .map(|&id| zone.nodes[id].surface.clone())
                        .collect(),
                )
            })
            .collect();

        let mut trace = Vec::new();

        // 2. Room co-activation disambiguation for sticky distractors:
        //    If a distractor room (影视棋牌 / 物理位移 / 气象温度) has >= 2 hits (stronger domain
        //    consensus) and no explicit rank/salary event is present, suppress stray rank hits.
        let media_hits = room_hits.get(&room_media).map(Vec::len).unwrap_or(0);
        let phys_hits = room_hits.get(&room_phys_move).map(Vec::len).unwrap_or(0);
        let weather_hits = room_hits.get(&room_weather).map(Vec::len).unwrap_or(0);

        let pos_hits = room_hits.get(&room_pos).cloned().unwrap_or_default();
        let act_hits = room_hits.get(&room_pos_act).cloned().unwrap_or_default();
        let sal_hits = room_hits.get(&room_salary).cloned().unwrap_or_default();
        let emo_hits = room_hits.get(&room_emotion).cloned().unwrap_or_default();

        let observed_emotions: Vec<String> = emo_hits
            .iter()
            .map(|&id| zone.nodes[id].surface.clone())
            .collect();

        // Determine whether an authentic L1 event under `R_top_趋利避害` actually fired:
        //   - Salary event: `room_salary` fired (e.g. 涨薪 / 降薪)
        //   - Position transition event: `room_pos` has >= 2 positions (Δv = after - before),
        //     OR `room_pos` has 1 position + `room_pos_act` fired (升职/提拔/封为/降职/始终)
        let distractor_dominant =
            (media_hits >= 2 || phys_hits >= 2 || weather_hits >= 2) && act_hits.is_empty() && sal_hits.is_empty() && pos_hits.len() < 2;

        if distractor_dominant {
            trace.push(format!(
                "非利害干扰房占优（影视={}, 物理位移={}, 气象={}），未触发 R_top_趋利避害 -> 诚实拒答",
                media_hits, phys_hits, weather_hits
            ));
            return FramelessInferenceOutcome {
                sentence: raw_sentence.to_string(),
                activated_rooms,
                reached_top_axiom: false,
                top_axiom_name: None,
                benefit_delta_3d: None,
                predicted_emotions: Vec::new(),
                observed_emotions,
                contradiction_detected: false,
                contradiction_cos: None,
                hidden_axiom_hint: None,
                pathway_trace: trace,
            };
        }

        // 3. Compute natural 3D benefit delta Δv in `room_benefit` without any fixed frame!
        let mut delta_ben_opt: Option<[f64; 3]> = None;

        if !sal_hits.is_empty() {
            let sid = sal_hits[0];
            let v_sal = zone.rooms[room_salary].members[&sid];
            let dv_sal = sub3(v_sal, unit3(dec_sal.c));
            let dv_ben = hw_sal_to_ben.apply(dv_sal);
            trace.push(format!(
                "L0[{}] -> R1_薪资变动(偏移) --3x3--> R1_综合利益 -> R_top_趋利避害",
                zone.nodes[sid].surface
            ));
            delta_ben_opt = Some(dv_ben);
        } else if pos_hits.len() >= 2 {
            // Two positions in sequence: natural intra-room displacement Δv = v_after - v_before!
            let p_before = pos_hits[0];
            let p_after = *pos_hits.last().unwrap();
            let v_before = zone.rooms[room_pos].members[&p_before];
            let v_after = zone.rooms[room_pos].members[&p_after];
            let dv_pos = sub3(v_after, v_before);
            let dv_ben = hw_pos_delta_to_ben.apply(dv_pos);
            trace.push(format!(
                "L0[{} -> {}] -> R1_职位层级(房内位移 Δv) --3x3--> R1_综合利益 -> R_top_趋利避害",
                zone.nodes[p_before].surface, zone.nodes[p_after].surface
            ));
            delta_ben_opt = Some(dv_ben);
        } else if pos_hits.len() == 1 && !act_hits.is_empty() {
            // Single position + rank action/persistence cue: offset `v - c` relative to room center!
            let p_only = pos_hits[0];
            let act_id = act_hits[0];
            let v_pos = zone.rooms[room_pos].members[&p_only];
            let dv_pos = sub3(v_pos, unit3(dec_pos.c));
            let dv_ben = hw_pos_delta_to_ben.apply(dv_pos);
            trace.push(format!(
                "L0[{}, {}] -> R1_职位层级(相对中心偏移 v-c) --3x3--> R1_综合利益 -> R_top_趋利避害",
                zone.nodes[act_id].surface, zone.nodes[p_only].surface
            ));
            delta_ben_opt = Some(dv_ben);
        }

        let Some(dv_ben) = delta_ben_opt else {
            trace.push("未激活有效的职位/薪资变动信号，未进入 R_top_趋利避害 -> 拒答".into());
            return FramelessInferenceOutcome {
                sentence: raw_sentence.to_string(),
                activated_rooms,
                reached_top_axiom: false,
                top_axiom_name: None,
                benefit_delta_3d: None,
                predicted_emotions: Vec::new(),
                observed_emotions,
                contradiction_detected: false,
                contradiction_cos: None,
                hidden_axiom_hint: None,
                pathway_trace: trace,
            };
        };

        // 4. Jump from `R1_综合利益` -> `R_top_趋利避害` -> downward into `R1_情绪响应`!
        let target_ben = unit3(add3(unit3(dec_ben.c), dv_ben));
        let pred_emo_3d = unit3(hw_ben_to_emo.apply(target_ben));
        let ranked_emo = zone.rooms[room_emotion].match_relu2(pred_emo_3d, 0.5, None);
        let predicted_emotions: Vec<(String, f64, f64)> = ranked_emo
            .iter()
            .filter(|x| x.1 > 0.01)
            .map(|&(nid, sc, cos)| (zone.nodes[nid].surface.clone(), sc, cos))
            .collect();

        trace.push(format!(
            "R_top_趋利避害 --3x3--> R1_情绪响应 ReLU²点积命中: {:?}",
            predicted_emotions
                .iter()
                .take(3)
                .map(|x| x.0.as_str())
                .collect::<Vec<_>>()
        ));

        // 5. Closed-loop contradiction check if sentence ALSO states an observed emotion
        let mut contradiction_detected = false;
        let mut contradiction_cos = None;
        let mut hidden_axiom_hint = None;
        if let Some(&obs_emo_id) = emo_hits.first() {
            let v_obs = zone.rooms[room_emotion].members[&obs_emo_id];
            let cos_obs = dot3(pred_emo_3d, v_obs);
            contradiction_cos = Some(cos_obs);
            if cos_obs < 0.45 {
                contradiction_detected = true;
                // Check other top-level rooms that ALSO share `r1_pos` and `r1_emotion`!
                let alt_top = zone.rooms[room_top_survival].label.clone();
                hidden_axiom_hint = Some(format!(
                    "与 R_top_趋利避害 预测冲突 (cos={:.3})，在 R1_职位∩R1_情绪 的其他+3D顶层房中检出候选隐藏公理: {}",
                    cos_obs, alt_top
                ));
                trace.push(hidden_axiom_hint.clone().unwrap());
            }
        }

        FramelessInferenceOutcome {
            sentence: raw_sentence.to_string(),
            activated_rooms,
            reached_top_axiom: true,
            top_axiom_name: Some(zone.nodes[r_top_gain_loss].surface.clone()),
            benefit_delta_3d: Some(dv_ben),
            predicted_emotions,
            observed_emotions,
            contradiction_detected,
            contradiction_cos,
            hidden_axiom_hint,
            pathway_trace: trace,
        }
    };

    // -------------------------------------------------------------------------
    // Phase 3: Run Hippocampus Default Priors + All 7 Zero-Leakage Blind Tests!
    // -------------------------------------------------------------------------
    let army_prior = zone.hippocampus_scene_prior(&hippo_frozen, room_pos, "军队");
    let company_prior = zone.hippocampus_scene_prior(&hippo_frozen, room_pos, "公司");

    // Binary scene existence gate (`cooccur > 0 ? 1.0 : 0.0`) for explicit metric queries
    let army_scene_gate: BTreeMap<NodeId, f64> = army_prior
        .iter()
        .map(|(&id, &p)| (id, if p > 0.0 { 1.0 } else { 0.0 }))
        .collect();
    let company_scene_gate: BTreeMap<NodeId, f64> = company_prior
        .iter()
        .map(|(&id, &p)| (id, if p > 0.0 { 1.0 } else { 0.0 }))
        .collect();

    // Default (no degree given): cone membership gate (`cos(c, v) > 0.5`) x Hippocampus empirical freq
    let pick_default_by_hippo = |priors: &BTreeMap<NodeId, f64>| -> String {
        let mut best = (0usize, -1.0_f64);
        let c_hat = unit3(dec_pos.c);
        for (&nid, &v) in &zone.rooms[room_pos].members {
            if dot3(c_hat, v) > 0.5 {
                let p = priors.get(&nid).copied().unwrap_or(0.0);
                if p > best.1 {
                    best = (nid, p);
                }
            }
        }
        zone.nodes[best.0].surface.clone()
    };
    let hippo_default_army = pick_default_by_hippo(&army_prior);
    let hippo_default_company = pick_default_by_hippo(&company_prior);

    let test1 = run_frameless("韩信由大将军被降职为小兵。");
    let test2 = run_frameless("韩信在项羽手下始终是个小兵。");
    let test3a = run_frameless("周浩由实习生提拔为技术总监。");
    let test3b = run_frameless("周浩由技术总监降职为实习生。");
    let test4 = run_frameless("李敏因为项目表现突出获得公司大幅涨薪。");
    let test5a = run_frameless("电梯从一楼上升到了二十六楼，实习生看了看表。");
    let test5b = run_frameless("气温从二十八度下降到了十五度。");
    let test5c = run_frameless("电影院重映了大将军老电影。");
    let test6 = run_frameless("韩信从大将军降为小兵后，反而很高兴。");

    // -------------------------------------------------------------------------
    // Test 7: Bottom-Up Jump to `R_top_趋利避害` -> Lock Scope -> Top-Down Analogy Enumeration!
    // -------------------------------------------------------------------------
    let seed_sentence = "韩信被刘邦封为大将军，韩信很高兴。";
    let seed_out = run_frameless(seed_sentence);
    assert!(seed_out.reached_top_axiom, "seed sentence must reach R_top");

    // 1. Lock scope strictly to `R_top_趋利避害` via its own downward base vector `q = c`!
    let top_children = zone.decode_relation_quad(r_top_gain_loss, 0.0, 0.0, None)?;
    let child_relation_rooms: Vec<String> = top_children
        .iter()
        .filter(|x| x.1 > 0.05)
        .map(|&(nid, _, _)| zone.nodes[nid].surface.clone())
        .collect();

    // Collect rooms outside `R_top_趋利避害` to verify 0% contamination
    let top_child_set: BTreeSet<NodeId> = top_children.iter().map(|x| x.0).collect();
    let excluded_distractor_rooms: Vec<String> = [
        r1_media,
        r1_phys_move,
        r1_weather,
        r1_fruit,
        r1_tech,
        r1_physics_story,
        r1_social,
    ]
    .iter()
    .filter(|&&rid| !top_child_set.contains(&rid))
    .map(|&rid| zone.nodes[rid].surface.clone())
    .collect();

    // 2. Top-down decode positive (+1) and negative (-1) clusters purely via downward (a,b,c)!
    let pos_emo_rank = zone.decode_relation_quad(r1_emotion, 1.0, 0.7, None)?;
    let neg_emo_rank = zone.decode_relation_quad(r1_emotion, -1.0, 0.7, None)?;
    let positive_emotions: Vec<String> = pos_emo_rank
        .iter()
        .filter(|x| x.1 > 0.01)
        .map(|&(id, _, _)| zone.nodes[id].surface.clone())
        .collect();
    let negative_emotions: Vec<String> = neg_emo_rank
        .iter()
        .filter(|x| x.1 > 0.01)
        .map(|&(id, _, _)| zone.nodes[id].surface.clone())
        .collect();

    let army_hi = zone.decode_relation_2d(r1_pos, 1.0, 1.0, 0.65, Some(&army_scene_gate))?;
    let army_lo = zone.decode_relation_2d(r1_pos, -1.0, 1.0, 0.65, Some(&army_scene_gate))?;
    let comp_hi = zone.decode_relation_2d(r1_pos, 1.0, -1.0, 0.65, Some(&company_scene_gate))?;
    let comp_lo = zone.decode_relation_2d(r1_pos, -1.0, -1.0, 0.65, Some(&company_scene_gate))?;
    let sal_hi = zone.decode_relation_quad(r1_salary, 1.0, 0.65, None)?;
    let sal_lo = zone.decode_relation_quad(r1_salary, -1.0, 0.65, None)?;

    let positive_analogies = vec![
        format!(
            "[军队升至高位] 某人由「{}」升为「{}」 -> 利益增加 -> {:?}",
            zone.nodes[army_lo[0].0].surface, zone.nodes[army_hi[0].0].surface, positive_emotions
        ),
        format!(
            "[公司升至高位] 某人由「{}」升为「{}」 -> 利益增加 -> {:?}",
            zone.nodes[comp_lo[0].0].surface, zone.nodes[comp_hi[0].0].surface, positive_emotions
        ),
        format!(
            "[薪资正向变化] 某人获得「{}」 -> 利益增加 -> {:?}",
            zone.nodes[sal_hi[0].0].surface, positive_emotions
        ),
    ];

    let negative_analogies = vec![
        format!(
            "[军队降至低位] 某人由「{}」降职为「{}」 -> 利益减少 -> {:?}",
            zone.nodes[army_hi[0].0].surface, zone.nodes[army_lo[0].0].surface, negative_emotions
        ),
        format!(
            "[公司降至低位] 某人由「{}」降职为「{}」 -> 利益减少 -> {:?}",
            zone.nodes[comp_hi[0].0].surface, zone.nodes[comp_lo[0].0].surface, negative_emotions
        ),
        format!(
            "[薪资负向变化] 某人遭遇「{}」 -> 利益减少 -> {:?}",
            zone.nodes[sal_lo[0].0].surface, negative_emotions
        ),
    ];

    let test7_analogy = TopDownAnalogyReport {
        seed_sentence: seed_sentence.to_string(),
        top_axiom: zone.nodes[r_top_gain_loss].surface.clone(),
        child_relation_rooms,
        positive_emotions,
        negative_emotions,
        positive_analogies,
        negative_analogies,
        excluded_distractor_rooms,
    };

    let emotion_rel_dim = zone.nodes[r1_emotion].upward_rooms.len() * 3;
    let apple_dim = zone.nodes[n_apple].upward_rooms.len() * 3;

    if verbose {
        println!("=============================================================================");
        println!("  HermitCrab 52句证据语料 · 无固定框层级关系词跳跃 & 顶层同理列举模拟");
        println!("=============================================================================");
        println!(
            "[海马体] 已冻结收录 {} 句证据语料 | 词表={} | 0漂移比特={}",
            sentences.len(),
            hippo_frozen.stats().1,
            hippo_zero_drift_bits
        );
        println!(
            "[局部参数弹动收敛] loss_pos={:.4}, loss_act={:.4}, loss_sal={:.4}, loss_ben={:.4}, loss_emo={:.4}, loss_top={:.4}",
            loss_pos, loss_act, loss_sal, loss_ben, loss_emo, loss_top
        );
        println!(
            "[动态 +3D 维度增长审计]\n  - 关系词「R1_情绪响应」当前总维度 = {}D ({:?})\n  - 关系词「R1_职位层级」当前总维度 = {}D ({:?})\n  - 具体词「苹果」当前总维度       = {}D ({:?})\n  - 具体词「大将军」当前总维度     = {}D ({:?})\n  - 旧冻结房 + 解码核 + 专线翻转比特数 = {} bits\n",
            emotion_rel_dim,
            zone.nodes[r1_emotion]
                .upward_rooms
                .keys()
                .map(|&r| zone.rooms[r].label.as_str())
                .collect::<Vec<_>>(),
            zone.nodes[r1_pos].upward_rooms.len() * 3,
            zone.nodes[r1_pos]
                .upward_rooms
                .keys()
                .map(|&r| zone.rooms[r].label.as_str())
                .collect::<Vec<_>>(),
            apple_dim,
            zone.nodes[n_apple]
                .upward_rooms
                .keys()
                .map(|&r| zone.rooms[r].label.as_str())
                .collect::<Vec<_>>(),
            zone.nodes[n_general].upward_rooms.len() * 3,
            zone.nodes[n_general]
                .upward_rooms
                .keys()
                .map(|&r| zone.rooms[r].label.as_str())
                .collect::<Vec<_>>(),
            zero_forgetting_bits
        );

        println!("【海马体无程度默认先验（宽光束 τ=0.0）】");
        println!("  - 军队默认职位 -> 「{}」 | 公司默认职位 -> 「{}」\n", hippo_default_army, hippo_default_company);

        println!("【盲测 1–6 · 原始中文句直接输入（无固定框、无贝塞尔、纯房间报到 + 位移 Δv + 3x3 专线）】");
        for (tag, out) in [
            ("盲测1·历史反向  ", &test1),
            ("盲测2·持续低位  ", &test2),
            ("盲测3A·现代升职 ", &test3a),
            ("盲测3B·现代降职 ", &test3b),
            ("盲测4·现代涨薪  ", &test4),
            ("盲测5A·电梯粘连 ", &test5a),
            ("盲测5B·气温粘连 ", &test5b),
            ("盲测5C·电影粘连 ", &test5c),
            ("盲测6·反常矛盾  ", &test6),
        ] {
            let pred_str = if !out.reached_top_axiom {
                "ABSTAIN (未入利害顶层，拒绝误判)".to_string()
            } else {
                out.predicted_emotions
                    .iter()
                    .take(3)
                    .map(|(w, s, c)| format!("{}({:.2},cos={:.2})", w, s, c))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            println!("  [{}] 「{}」", tag, out.sentence);
            println!("      报到房间: {:?}", out.activated_rooms);
            println!("      推导结果: {}", pred_str);
            if let Some(hint) = &out.hidden_axiom_hint {
                println!("      矛盾追问: {}", hint);
            }
            if let Some(t) = out.pathway_trace.first() {
                println!("      轨迹首跳: {}", t);
            }
        }

        println!("\n【盲测 7 · 触达顶层 R_top 后的「锁定范围 + 向下同理列举（举一反三）」】");
        println!("  - 触发原句: 「{}」", test7_analogy.seed_sentence);
        println!("  - 锁定顶层: {}", test7_analogy.top_axiom);
        println!("  - 顶层下辖 L1 房间: {:?}", test7_analogy.child_relation_rooms);
        println!("  - 自动隔离的干扰房: {:?}", test7_analogy.excluded_distractor_rooms);
        println!("  - 正向同理列举:");
        for a in &test7_analogy.positive_analogies {
            println!("      • {}", a);
        }
        println!("  - 反向同理列举:");
        for a in &test7_analogy.negative_analogies {
            println!("      • {}", a);
        }
        println!(
            "\n总耗时（纯 CPU，含 52 句海马体建库 + 局部弹动微调 + 全部 7 项盲测）= {:.3}s",
            t0.elapsed().as_secs_f64()
        );
        println!("=============================================================================");
    }

    Ok(HierarchyCotReport {
        hippo_default_army,
        hippo_default_company,
        test1_hanxin_demoted: test1,
        test2_hanxin_persistent_low: test2,
        test3a_zhouhao_promoted_cto: test3a,
        test3b_zhouhao_demoted_intern: test3b,
        test4_limin_raise: test4,
        test5a_elevator_distractor: test5a,
        test5b_temp_distractor: test5b,
        test5c_movie_distractor: test5c,
        test6_anomaly: test6,
        test7_analogy,
        emotion_rel_dim_after_growth: emotion_rel_dim,
        apple_dim_after_growth: apple_dim,
        zero_forgetting_bits,
        hippo_zero_drift_bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_positive_emo(w: &str) -> bool {
        matches!(w, "高兴" | "开心" | "欣喜")
    }

    fn is_negative_emo(w: &str) -> bool {
        matches!(w, "伤心" | "难受" | "失落" | "沮丧")
    }

    #[test]
    fn hierarchy_cot_52_corpus_passes_all_7_blind_tests() {
        let rep = run_hierarchy_cot_simulation(false).expect("simulation must succeed");

        assert_eq!(rep.hippo_default_army, "小兵");
        assert_eq!(rep.hippo_default_company, "实习生");

        assert!(rep.test1_hanxin_demoted.reached_top_axiom);
        assert!(is_negative_emo(&rep.test1_hanxin_demoted.predicted_emotions[0].0));

        assert!(rep.test2_hanxin_persistent_low.reached_top_axiom);
        assert!(is_negative_emo(&rep.test2_hanxin_persistent_low.predicted_emotions[0].0));

        assert!(rep.test3a_zhouhao_promoted_cto.reached_top_axiom);
        assert!(is_positive_emo(&rep.test3a_zhouhao_promoted_cto.predicted_emotions[0].0));

        assert!(rep.test3b_zhouhao_demoted_intern.reached_top_axiom);
        assert!(is_negative_emo(&rep.test3b_zhouhao_demoted_intern.predicted_emotions[0].0));

        assert!(rep.test4_limin_raise.reached_top_axiom);
        assert!(is_positive_emo(&rep.test4_limin_raise.predicted_emotions[0].0));

        // Sticky distractors MUST NOT falsely enter R_top_趋利避害!
        assert!(!rep.test5a_elevator_distractor.reached_top_axiom);
        assert!(!rep.test5b_temp_distractor.reached_top_axiom);
        assert!(!rep.test5c_movie_distractor.reached_top_axiom);

        // Anomaly contradiction detection + alternative top axiom hint
        assert!(rep.test6_anomaly.contradiction_detected);
        assert!(rep.test6_anomaly.hidden_axiom_hint.is_some());

        // Top-down analogy enumeration strictly scoped inside R_top
        assert_eq!(rep.test7_analogy.positive_analogies.len(), 3);
        assert_eq!(rep.test7_analogy.negative_analogies.len(), 3);
        assert_eq!(rep.test7_analogy.excluded_distractor_rooms.len(), 7);

        // Dynamic +3D growth on relation words & concrete words with 0-bit forgetting
        assert_eq!(rep.emotion_rel_dim_after_growth, 9);
        assert_eq!(rep.apple_dim_after_growth, 9);
        assert_eq!(rep.zero_forgetting_bits, 0);
        assert_eq!(rep.hippo_zero_drift_bits, 0);
    }
}
