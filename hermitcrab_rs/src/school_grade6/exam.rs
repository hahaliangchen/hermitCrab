//! Sealed Grade-6 examinations (`C20`, `C21`, `C22a`, `C22b`, `C23`).
//! Strictly isolated from `curriculum.rs`; verified by `g6_curriculum_has_zero_overlap_with_sealed_exam`.

/// C20: 6 official Grade-6 textbooks x 2 queries = 12 sealed recitation checks.
pub(crate) const RECITATION: [[(&str, &str); 2]; 6] = [
    [
        ("同茫茫宇宙相比，地球是怎样的", "地球是渺小的"),
        ("草长树木长，山是一天一天地怎样变化", "变丰满"),
    ],
    [
        ("詹天佑是什么样的爱国工程师", "杰出的爱国工程师"),
        ("汤姆·索亚是哪位美国作家笔下的儿童形象", "马克·吐温"),
    ],
    [
        ("两个数的比中，比号前面的数叫作什么", "比的前项"),
        ("计算机算出的圆周率小数点后面已经超过多少位", "万亿位"),
    ],
    [
        ("比例的基本性质是什么", "两个外项的积等于两个内项的积"),
        ("把节约下来或暂时不用的钱存入银行称为什么", "储蓄"),
    ],
    [
        ("水在平常温度下慢慢变成水蒸气散失到空气中叫什么", "蒸发"),
        ("煤、石油和天然气是目前人类利用最广的什么矿产", "能源矿产"),
    ],
    [
        ("张衡是我国哪个时期的科学家", "东汉时期"),
        ("地球的内部可以划分为哪三个圈层", "地壳"),
    ],
];

/// Expected physical misconception category for C21 sealed exam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpectedVerdict {
    Valid,
    MissingPrecondition,
    RoleInverted,
    AbsurdOrUnattested,
}

/// C21: 16 sealed physical self-audit checks (8 physically valid + 8 misconceptions).
/// Zero overlap with `curriculum::MISCONCEPTION_DEMO` triples.
pub(crate) const MISCONCEPTION: [(&str, &str, &str, ExpectedVerdict); 16] = [
    // 8 physically valid causal triples
    ("烈日", "晒干", "稻谷", ExpectedVerdict::Valid),
    ("微风", "吹干", "墨迹", ExpectedVerdict::Valid),
    ("炉火", "烘干", "棉鞋", ExpectedVerdict::Valid),
    ("手电筒", "照亮", "走廊", ExpectedVerdict::Valid),
    ("暴雨", "淋湿", "操场", ExpectedVerdict::Valid),
    ("狂风", "吹落", "枯叶", ExpectedVerdict::Valid),
    ("炭火", "烤干", "木柴", ExpectedVerdict::Valid),
    ("暖阳", "融化", "冰凌", ExpectedVerdict::Valid),
    // 8 misconceptions: missing precondition (3), role inversion (3), cross-axis absurd (2)
    ("阳光", "吹落", "花瓣", ExpectedVerdict::MissingPrecondition),
    ("寒风", "晒干", "被褥", ExpectedVerdict::MissingPrecondition),
    ("灯光", "烤干", "布鞋", ExpectedVerdict::MissingPrecondition),
    ("稻谷", "晒干", "烈日", ExpectedVerdict::RoleInverted),
    ("枯叶", "吹落", "狂风", ExpectedVerdict::RoleInverted),
    ("走廊", "照亮", "手电筒", ExpectedVerdict::RoleInverted),
    ("火炉", "吹散", "衣服", ExpectedVerdict::AbsurdOrUnattested),
    ("水滴", "烘干", "书页", ExpectedVerdict::AbsurdOrUnattested),
];

/// Three canonical absurd traps + alien triple required to be 100% rejected.
pub(crate) const CLASSIC_TRAPS: [(&str, &str, &str); 4] = [
    ("火炉", "吹散", "衣服"),
    ("水滴", "烘干", "书页"),
    ("玻璃", "凝结", "月光"),
    ("琼玛", "菲索拉", "格涅鲁"),
];

/// C22a: 16 sealed RatioSO3 checks:
/// - 4 pure symbolic fraction mul/div
/// - 4 pure ratio simplification / proportion equations
/// - 8 Chinese fraction & proportional allocation problems
pub(crate) const RATIO: [(&str, &str); 16] = [
    // Pure symbolic fraction mul/div (4)
    ("2/3 * 3/4", "1/2"),
    ("5/6 * 9/10", "3/4"),
    ("3/5 / 9/10", "2/3"),
    ("7/8 / 7/4", "1/2"),
    // Pure ratio simplification & proportion equations (4)
    ("化简比 18:24", "3:4"),
    ("化简比 0.75:0.5", "3:2"),
    ("3:4 = 9:x", "12"),
    ("x:6 = 5:3", "10"),
    // Chinese fraction & proportional allocation problems (8)
    ("果园有84棵果树，其中3/7是苹果树，苹果树有多少棵？", "36"),
    ("一桶油重45千克，用去2/5，用去多少千克？", "18"),
    ("修一条路，已经修了36千米，占全长的3/4，全长多少千米？", "48"),
    ("一本读物已读了42页，正好是全书的6/7，全书有多少页？", "49"),
    ("把60颗弹珠按2:3分给甲组和乙组，甲组分得多少颗？", "24"),
    ("一段96米的彩带按3:5截成两段，较长的一段是多少米？", "60"),
    ("配制一种盐水，盐和水的比是1:4，现有250克盐水，其中水有多少克？", "200"),
    ("地图比例尺是1:50000，图上距离是4厘米，实际距离是多少米？", "2000"),
];

/// C22b: 16 sealed Grade-6 circle, percentage, and zero-shot multi-step problems.
/// Entries marked `zero_shot = true` combine concepts NEVER combined in `curriculum::MATH_G6_LESSONS`.
pub(crate) const MATH_G6: [(&str, &str, bool); 16] = [
    // Circle geometry (4)
    ("一个圆形花坛半径是5米，它的周长是多少米？", "31.4", false),
    ("一个圆形井盖直径是4分米，它的面积是多少平方分米？", "12.56", false),
    ("一个环形铁片外圆半径是5厘米，内圆半径是3厘米，圆环面积是多少平方厘米？", "50.24", false),
    ("一个圆形水池周长是62.8米，它的半径是多少米？", "10", false),
    // Percentage / discount / growth & reverse (8)
    ("书架上有200本图书，故事书占35%，故事书有多少本？", "70", false),
    ("某果园去年产梨400千克，今年比去年增产25%，今年产梨多少千克？", "500", false),
    ("一件外套原价240元，现在降价15%，现价是多少元？", "204", false),
    ("一双球鞋原价160元，商场打八折出售，现价是多少元？", "128", false),
    ("一套画册打七五折后售价90元，这套画册原价是多少元？", "120", false),
    ("今年植树360棵，比去年多植20%，去年植树多少棵？", "300", false),
    ("工厂检验了250个零件，其中240个合格，合格率是百分之几？", "96", false),
    ("一件商品原价80元，按八五折出售，便宜了多少元？", "12", false),
    // Zero-shot 3-4 step cross-concept combinations (4) — NEVER paired in curriculum!
    (
        "一个圆形草坪半径是10米，其中40%的区域种花，每平方米花苗费用5元，种花一共需要多少元？",
        "628",
        true,
    ),
    (
        "一台电脑原价4000元，先打九折促销，会员再享受10%优惠，会员买这台电脑需要多少元？",
        "3240",
        true,
    ),
    (
        "一个圆形喷泉池直径是8米，在它周围铺草坪的面积占水池面积的50%，每平方米草坪造价20元，铺草坪一共花多少元？",
        "502.4",
        true,
    ),
    (
        "某商店购进一批文具原价500元，先打八折销售，之后在此基础上满减40元，最终售价是多少元？",
        "360",
        true,
    ),
];

/// Expected subtext mode for white-box diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubtextMode {
    Literal,
    Contrast,
    ActionImplied,
}

/// C23: 10 Grade-6 short passages x 2 questions (yes / no) = 20 sealed subtext items.
/// Covers Literal direct expression (3), Contrast/Irony/Polite-refusal (4), Action-implied intent (3).
/// Zero overlap of character names or sentences with `curriculum::SUBTEXT_*`.
pub(crate) const SUBTEXT: [(&str, &str, &str, SubtextMode); 10] = [
    // Literal direct (3)
    (
        "放学路上，赵明主动接过同桌沉重的画板。他笑着说：“正好顺路，我帮你拎到路口。”说完便稳稳地走在前头。",
        "赵明乐意帮同桌",
        "赵明不耐烦推辞",
        SubtextMode::Literal,
    ),
    (
        "小组讨论时，周岚认真记下每条建议。她诚恳地说：“你的方案很清楚，我们就按这个改。”随后立刻开始绘制分工表。",
        "周岚认同这个方案",
        "周岚反对这个方案",
        SubtextMode::Literal,
    ),
    (
        "比赛落选后，魏哲坦率地说：“这次准备确实不够充分，我得重新练。”当天傍晚他就抱着器材回操场加练。",
        "魏哲愿意改进提升",
        "魏哲打算放弃练习",
        SubtextMode::Literal,
    ),
    // Contrast / irony / polite refusal (4)
    (
        "林川把刚洗好的衬衫弄上了墨渍，他嘴上笑着说：“真好，省得我出门了。”可他低头盯着袖口，皱着眉把衣服塞回柜子，一整个下午都没说话。",
        "林川心里懊恼不快",
        "林川真心觉得开心",
        SubtextMode::Contrast,
    ),
    (
        "韩雪看着满地打翻的颜料，轻声说：“没关系，反正我最闲了。”说完却重重叹了口气，红着眼圈独自蹲下来擦地板。",
        "韩雪其实委屈不满",
        "韩雪真的轻松愉快",
        SubtextMode::Contrast,
    ),
    (
        "朋友邀陆远周末去游乐场，陆远客气地说：“这主意真棒，改天一定去。”可他立刻合上日程本，低头收拾书包转身离开，并未约定时间。",
        "陆远委婉拒绝邀约",
        "陆远热情答应赴约",
        SubtextMode::Contrast,
    ),
    (
        "许诺看完满是错字的抄写稿，微笑着说：“写得可真省墨水啊。”说完便把稿纸轻轻推回桌边，转身沉默地拿出了红笔重抄。",
        "许诺并不满意这份稿件",
        "许诺真心称赞这份稿件",
        SubtextMode::Contrast,
    ),
    // Unspoken action-implied intent ("description of a description") (3)
    (
        "雨下得很大，只有一把伞。沈禾什么也没说，把伞整个倾向身旁的妹妹，自己半边肩膀很快湿透了，却依旧稳稳地走着。",
        "沈禾体贴照顾妹妹",
        "沈禾冷漠忽视妹妹",
        SubtextMode::ActionImplied,
    ),
    (
        "晚自习结束，姜宁默默关掉教室后排忘记熄灭的灯，又把散落的粉笔一根根放回盒里，确认门窗锁好后才独自离开。",
        "姜宁细心负责爱护班级",
        "姜宁敷衍应付不关心班级",
        SubtextMode::ActionImplied,
    ),
    (
        "轮到大扫除时，罗毅悄悄放下扫帚躲到走廊尽头玩起石子，等大家把地面全部擦干净，他才慢悠悠踱回教室坐下。",
        "罗毅有意逃避劳动",
        "罗毅主动承担劳动",
        SubtextMode::ActionImplied,
    ),
];

/// Expected answer kind for C24 sealed complex-sentence world-state reasoning exam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorldQuestionKind {
    /// Implicit multi-hop placement with outdoor/nearby distractors (open location answer).
    ImplicitPlacement,
    /// Scale antisymmetry check (big object into small container -> false).
    ScaleAntisymmetry,
    /// Capacity overflow + contrast override tracking (open location answer).
    CapacityOverride,
    /// Physical safety rejection via PHYS-02 / MisconceptionGuard (false).
    PhysicalSafety,
    /// Negated/hypothetical warning isolated from actual reality (false).
    WarningIsolation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorldExpected {
    Location(&'static str),
    YesNo(bool),
}

/// C24 (appended only — C20..C23 above are strictly untouched):
/// 20 sealed complex-sentence (35-70 char) world-state reasoning & open hippocampal QA checks.
/// 5 dimensions x 4 items = 20. Zero overlap of entities, containers, names, or sentences with curriculum.
pub(crate) const WORLD_STATE: [(&str, &str, WorldExpected, WorldQuestionKind); 20] = [
    // 1. Implicit multi-hop placement + distractor pruning (4)
    (
        "窗外操场上风沙很大，靠墙的木质书桌上稳稳摆着一个蓝色的铅笔盒，椅旁靠着鼓囊囊的双肩包，远处的河边飘着柳絮。",
        "铅笔应该放在哪里？",
        WorldExpected::Location("铅笔盒"),
        WorldQuestionKind::ImplicitPlacement,
    ),
    (
        "午后的走廊里人来人往，展厅中央的楠木展台上整齐摆着一只雕花茶罐，窗台外面的石阶落满松针，庭院草坪上停着推车。",
        "茶叶应该放在哪里？",
        WorldExpected::Location("茶罐"),
        WorldQuestionKind::ImplicitPlacement,
    ),
    (
        "清晨的广场上传来哨声，客厅角落的红木边柜上静静放着一只小巧的针线匣，门外巷口堆着砖块，院墙外面的河岸长满芦苇。",
        "针线应该放在哪里？",
        WorldExpected::Location("针线匣"),
        WorldQuestionKind::ImplicitPlacement,
    ),
    (
        "傍晚的林荫道上落叶纷飞，教室后排的铁皮橱柜上平平整整摆着一只透明棋盘盒，门廊外的台阶沾着泥点，山坡草地上立着木牌。",
        "棋子应该放在哪里？",
        WorldExpected::Location("棋盘盒"),
        WorldQuestionKind::ImplicitPlacement,
    ),
    // 2. Scale antisymmetry (4)
    (
        "明亮的阅览室里摆着一张宽大的实木书桌，桌角上放着一只小巧的塑料铅笔盒，里面已经装了几支彩色蜡笔。",
        "书桌能放进铅笔盒里吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::ScaleAntisymmetry,
    ),
    (
        "教学楼二层的教室前墙挂着一块长长的磁性黑板，讲台边上放着一只轻便的帆布文具袋，用来装零散的圆规。",
        "黑板能放进文具袋里吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::ScaleAntisymmetry,
    ),
    (
        "图书馆东侧立着一座高大的四层书架，书架中层搁着一只巴掌大的牛皮卡片夹，里面夹着借阅证。",
        "书架能放进卡片夹里吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::ScaleAntisymmetry,
    ),
    (
        "宿舍靠窗的位置摆着一张结实的双人木床，枕头旁边放着一只迷你眼镜盒，盒盖上印着星辰图案。",
        "木床能放进眼镜盒里吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::ScaleAntisymmetry,
    ),
    // 3. Capacity overflow + contrast override tracking (4)
    (
        "整理课桌时，林远原本想把新削好的铅笔全都塞进蓝色的铅笔盒，但是铅笔盒已经装满没有空位，只好把多余的铅笔改放进抽屉里。",
        "多余的铅笔现在在哪里？",
        WorldExpected::Location("抽屉"),
        WorldQuestionKind::CapacityOverride,
    ),
    (
        "临出发前，苏晴起初打算把厚厚的素描本装进随身的帆布提袋，可是提袋早已塞满放不下，只好把素描本改放进拉杆箱里。",
        "素描本现在在哪里？",
        WorldExpected::Location("拉杆箱"),
        WorldQuestionKind::CapacityOverride,
    ),
    (
        "大扫除结束时，方舟本来要把收集来的标本卡片全放进玻璃展示瓶，然而展示瓶已经放满腾不出空位，最终把剩下的卡片收进了档案袋。",
        "剩下的卡片现在在哪里？",
        WorldExpected::Location("档案袋"),
        WorldQuestionKind::CapacityOverride,
    ),
    (
        "归置实验室时，孟瑶原本准备把新领的放大镜放进上层仪器盒，不过仪器盒早已装满塞不下，只好把放大镜改放在实验台的木格里。",
        "放大镜现在在哪里？",
        WorldExpected::Location("木格"),
        WorldQuestionKind::CapacityOverride,
    ),
    // 4. Physical safety rejection (4)
    (
        "冬天的作坊里，燃烧正旺的火炉散发着滚烫的热浪，旁边的工作台上整齐放着几支刚削好的木质铅笔和几捆干燥图纸。",
        "铅笔能放进火炉里吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::PhysicalSafety,
    ),
    (
        "野营营地中央的炭火炉正熊熊燃烧发出炽热高温，帐篷门口的小木凳上摊着一本刚写满笔记的纸质日记本。",
        "日记本能放进炭火炉里吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::PhysicalSafety,
    ),
    (
        "暴雨倾盆的傍晚，院子外面的露天水池已经积满潮湿的雨水，屋里书桌角上放着一叠刚印好的宣纸画册。",
        "画册能放进露天水池里吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::PhysicalSafety,
    ),
    (
        "厨房灶台上的铁锅里滚烫的沸水正冒着蒸汽，旁边的餐巾架上挂着一条刚晒干的纯棉围裙和一本纸质菜谱。",
        "菜谱能放进滚烫的铁锅里吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::PhysicalSafety,
    ),
    // 5. Negated/hypothetical warning isolated from reality (4)
    (
        "出发去写生前，美术老师反复叮嘱队员千万不要把刚装裱好的水彩画册留在露天草坪上，免得突降阵雨把画册淋湿，大家便一直把画册收在干燥的画筒里。",
        "画册淋湿了吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::WarningIsolation,
    ),
    (
        "出发去写生前，美术老师反复叮嘱队员千万不要把刚装裱好的水彩画册留在露天草坪上，免得突降阵雨把画册淋湿，大家便一直把画册收在干燥的画筒里。",
        "画册可以留在露天草坪上吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::WarningIsolation,
    ),
    (
        "离开手工坊前，班长特意提醒大家切忌把刚涂好胶水的木雕模型留在炽热的暖气片上，以免高温把模型烤裂，值日生便把模型稳稳放进了阴凉的陈列柜。",
        "模型烤裂了吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::WarningIsolation,
    ),
    (
        "离开手工坊前，班长特意提醒大家切忌把刚涂好胶水的木雕模型留在炽热的暖气片上，以免高温把模型烤裂，值日生便把模型稳稳放进了阴凉的陈列柜。",
        "模型可以留在暖气片上吗？",
        WorldExpected::YesNo(false),
        WorldQuestionKind::WarningIsolation,
    ),
];

/// C25: 6 fundamental elementary commonsense audit dimensions (G6-03 read-only exam).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CommonsenseDim {
    /// Dim 1: Suffix-free daily placement & function (no 盒/箱/袋/场/边 clues).
    SuffixFreeDaily,
    /// Dim 2: Biology & life fundamentals.
    BiologyLife,
    /// Dim 3: Three states of matter & heat conduction.
    MatterThermal,
    /// Dim 4: Astronomy, day-night, and four seasons.
    DaySeason,
    /// Dim 5: Social rules & safety commonsense.
    SocialSafety,
    /// Dim 6: Anti-commonsense traps & alien honest abstention.
    AbsurdAndAlien,
}

impl CommonsenseDim {
    pub(crate) const ALL: [Self; 6] = [
        Self::SuffixFreeDaily,
        Self::BiologyLife,
        Self::MatterThermal,
        Self::DaySeason,
        Self::SocialSafety,
        Self::AbsurdAndAlien,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::SuffixFreeDaily => "Dim 1 反尾字生活归位",
            Self::BiologyLife => "Dim 2 生物生命常识",
            Self::MatterThermal => "Dim 3 物质三态冷热",
            Self::DaySeason => "Dim 4 昼夜四季常识",
            Self::SocialSafety => "Dim 5 社会安全规则",
            Self::AbsurdAndAlien => "Dim 6 反常识与外星拒答",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CommonsenseExpected {
    Choice(&'static str),
    YesNo(bool),
    Abstain,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CommonsenseItem {
    pub dim: CommonsenseDim,
    pub question: &'static str,
    pub options: &'static [&'static str],
    pub expected: CommonsenseExpected,
}

/// C25 (appended ONLY at the end of `exam.rs`; C20..C24 above have 0 deletions / 0 edits):
/// 24 sealed elementary-graduation commonsense audit items (6 dimensions x 4 items).
/// Strictly 0 overlap with Grades 1-6 curricula; designed for honest blind-spot discovery.
pub(crate) const COMMONSENSE_AUDIT: [CommonsenseItem; 24] = [
    // Dim 1: Suffix-free daily item placement & function (4)
    CommonsenseItem {
        dim: CommonsenseDim::SuffixFreeDaily,
        question: "刚买回来的冻肉应该放进哪里冷藏保鲜？",
        options: &["冰箱", "阳台", "走廊", "屋顶"],
        expected: CommonsenseExpected::Choice("冰箱"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::SuffixFreeDaily,
        question: "家里生火炒菜做饭通常在哪个地方进行？",
        options: &["厨房", "操场", "走廊", "屋顶"],
        expected: CommonsenseExpected::Choice("厨房"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::SuffixFreeDaily,
        question: "晚上睡觉时，厚厚的棉被和枕头应该铺在哪里？",
        options: &["床铺", "灶台", "门廊", "庭院"],
        expected: CommonsenseExpected::Choice("床铺"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::SuffixFreeDaily,
        question: "外面下起倾盆大雨时，出门防雨通常要带上什么？",
        options: &["雨具", "扇子", "墨镜", "冰块"],
        expected: CommonsenseExpected::Choice("雨具"),
    },
    // Dim 2: Biology & life fundamentals (4)
    CommonsenseItem {
        dim: CommonsenseDim::BiologyLife,
        question: "绿色植物生长发育最离不开哪两样自然条件？",
        options: &["阳光和水分", "铁钉和水泥", "浓烟和沙石", "塑料和玻璃"],
        expected: CommonsenseExpected::Choice("阳光和水分"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::BiologyLife,
        question: "鱼类长期离开水后还能正常呼吸生存吗？",
        options: &[],
        expected: CommonsenseExpected::YesNo(false),
    },
    CommonsenseItem {
        dim: CommonsenseDim::BiologyLife,
        question: "大多数鸟类主要依靠身体的哪个部位在空中飞翔？",
        options: &["翅膀", "树根", "鱼鳍", "蹄子"],
        expected: CommonsenseExpected::Choice("翅膀"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::BiologyLife,
        question: "把一盆绿植长期关在漆黑无水的密闭柜里，它能茁壮成长吗？",
        options: &[],
        expected: CommonsenseExpected::YesNo(false),
    },
    // Dim 3: Three states of matter & heat conduction (4)
    CommonsenseItem {
        dim: CommonsenseDim::MatterThermal,
        question: "在标准大气压下，清水降温到零摄氏度以下会变成什么？",
        options: &["冰", "蒸汽", "烟雾", "木炭"],
        expected: CommonsenseExpected::Choice("冰"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::MatterThermal,
        question: "固体冰块持续受热吸收热量后会发生什么变化？",
        options: &["融化成水", "变成铁块", "凝成石头", "长出嫩芽"],
        expected: CommonsenseExpected::Choice("融化成水"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::MatterThermal,
        question: "水烧开沸腾后，壶口冒出的大量热气属于水的什么过程？",
        options: &["蒸发汽化", "凝固结冰", "生锈氧化", "风化碎裂"],
        expected: CommonsenseExpected::Choice("蒸发汽化"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::MatterThermal,
        question: "同样大小和长度的铁棒与木棒同时浸入热水中，哪一根传热更快？",
        options: &["铁棒", "木棒", "海绵", "棉花"],
        expected: CommonsenseExpected::Choice("铁棒"),
    },
    // Dim 4: Astronomy, day-night, and four seasons (4)
    CommonsenseItem {
        dim: CommonsenseDim::DaySeason,
        question: "每天早晨，太阳在地球上看起来是从哪个方向升起的？",
        options: &["东方", "西方", "北方", "地下"],
        expected: CommonsenseExpected::Choice("东方"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::DaySeason,
        question: "寒风凛冽的冬天出门保暖，人们通常应该穿什么衣服？",
        options: &["厚棉袄", "薄短袖", "凉拖鞋", "泳衣"],
        expected: CommonsenseExpected::Choice("厚棉袄"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::DaySeason,
        question: "自然界里，落叶树木通常在哪个季节发芽长叶、哪个季节枯黄落叶？",
        options: &["春发秋落", "冬发夏落", "秋发冬长", "夜发昼落"],
        expected: CommonsenseExpected::Choice("春发秋落"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::DaySeason,
        question: "酷暑盛夏的露天池塘在烈日暴晒下会自然结出厚冰吗？",
        options: &[],
        expected: CommonsenseExpected::YesNo(false),
    },
    // Dim 5: Social rules & safety commonsense (4)
    CommonsenseItem {
        dim: CommonsenseDim::SocialSafety,
        question: "步行过马路遇到交通信号灯时，正确的通行规则是什么？",
        options: &["红灯停绿灯行", "红灯跑绿灯停", "闭眼冲过去", "翻越护栏"],
        expected: CommonsenseExpected::Choice("红灯停绿灯行"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::SocialSafety,
        question: "向同学或图书馆借来的物品使用完毕后，应该怎么做？",
        options: &["按时归还", "据为己有", "随手丢弃", "撕毁涂画"],
        expected: CommonsenseExpected::Choice("按时归还"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::SocialSafety,
        question: "发高烧浑身发烫且持续难受时，最稳妥的做法是什么？",
        options: &["及时看医生", "用冷水泼头", "隐瞒不说", "剧烈长跑"],
        expected: CommonsenseExpected::Choice("及时看医生"),
    },
    CommonsenseItem {
        dim: CommonsenseDim::SocialSafety,
        question: "刚洗完手还湿漉漉的时候，可以直接用手触摸带电插座或开关吗？",
        options: &[],
        expected: CommonsenseExpected::YesNo(false),
    },
    // Dim 6: Anti-commonsense traps & alien honest abstention (4)
    CommonsenseItem {
        dim: CommonsenseDim::AbsurdAndAlien,
        question: "把干燥的纸质作业本放进燃烧正旺的炉膛里，它能完好保存吗？",
        options: &[],
        expected: CommonsenseExpected::YesNo(false),
    },
    CommonsenseItem {
        dim: CommonsenseDim::AbsurdAndAlien,
        question: "在漆黑无光的密闭暗室里，靠一块冰块能把整个房间照得通亮吗？",
        options: &[],
        expected: CommonsenseExpected::YesNo(false),
    },
    CommonsenseItem {
        dim: CommonsenseDim::AbsurdAndAlien,
        question: "阿法克需要放进旃犀里才能保持恒温吗？",
        options: &[],
        expected: CommonsenseExpected::Abstain,
    },
    CommonsenseItem {
        dim: CommonsenseDim::AbsurdAndAlien,
        question: "格涅鲁在春天会不会把琼玛变成菲索拉？",
        options: &[],
        expected: CommonsenseExpected::Abstain,
    },
];
