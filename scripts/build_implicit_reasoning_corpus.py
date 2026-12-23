#!/usr/bin/env python3
r"""
HermitCrab V2 · Zero-Leakage Implicit-Correlation Corpus for Deep Pure-Reasoner Training
========================================================================================
Strictly obeys `AGENTS.md` §1–§2 & project lead's rule:
- **ZERO test memorization / ZERO leakage**: explicitly forbids EVERY concept, entity, and domain
  scenario appearing in `v2_reasoning_5mirror_exam.rs` (Mirrors 1–5) AND `Shiji` evaluation!
- **Strictly `<= Hippocampus 8,495-char vocab`** (`0 OOV`, `0 blank tokens`).
- Builds two rich implicit-correlation training sets so the Reasoning Layer (`BridgeQK64` +
  `ClampedRelay4096` + `r_imp_proto/r_bg_proto`) **discovers causal & abstract structural relations
  on its own**:
  1. `implicit_causal_pairs.jsonl` (~6,000 sentences: ~3,600 natural + open-vocab-slotted causal
     sentences across 16 natural Chinese causal connectors + ~2,400 non-causal co-occurrence /
     descriptive background sentences, teaching slot-invariant causal operator geometry even on
     totally unseen / invented words!).
  2. `implicit_analogy_triplets.jsonl` (~3,600 cross-domain structural analogy triplets:
     `(anchor_domain_A, zero_overlap_isomorphic_domain_B, same_domain_surface_trap_A)` across
     10 abstract relational archetypes over 100% distinct everyday/science/craft/nature domains,
     teaching `BridgeQK64` + `ClampedRelay4096` to strip surface nouns and align abstract structure!).
"""

import gzip
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

from build_phase1_chinese_corpus import load_hcb5_char2id

# Hard zero-leakage guard: ban EVERY concept/entity from ALL 5 Mirrors + Shiji + Medical/Financial evals!
EXAM_FORBID_WORDS = [
    # Mirror 1 (invented fantasy)
    "蓝晶", "赤雾", "铁桥", "软化", "酸雨", "地脉", "震动",
    # Mirror 2 (detective electricity)
    "阿强", "配电箱", "合闸", "停电", "电表", "欠费", "短路",
    # Mirror 3 (volcano / crop / landslide)
    "火山", "火山灰", "阳光受阻", "气温骤降", "农作物", "减产", "暴雨", "山路", "塌方",
    # Mirror 4 (6 original analogy test scenarios)
    "君主", "将领", "元帅", "反叛", "老板", "经理", "财务", "卷款", "背离",
    "森林", "砍伐", "水土流失", "河道", "淤塞", "核心工厂", "原料短缺", "产线", "停摆",
    "气象台", "暴雪", "警报", "牧民", "转场", "羊群", "运维", "过载", "扩容", "宕机",
    "巡抚", "账册", "印章", "冤屈", "裁判", "录像", "犯规", "罚分",
    "农夫", "禾苗", "助长", "枯死", "家长", "代劳", "包办", "独立能力",
    "节省开支", "埋下", "缓解疼痛", "损伤肠胃", "根治病灶",
    # Mirror 4B (4 brand-new BLIND UNSEEN-ARCHETYPE test scenarios — BOTH words & archetypes banned!)
    "水手", "顺风", "扬帆", "滑翔", "气流", "盘旋",
    "壁虎", "断尾", "天敌", "车队", "物资", "暴风雪",
    "铁匠", "钢坯", "火候", "宝刀", "面包师", "塌陷", "发酵", "欧包",
    "防波堤", "内港", "巨浪", "倾覆", "哨站", "补给营", "遇袭",
    # Mirror 5 (financial sophistry & swap)
    "虚增", "财务造假", "审计爆雷", "股价", "崩盘", "股东", "清仓", "政策收紧", "甲公司", "乙公司",
    # Existing Medical / Shiji evals
    "细菌感染", "肺部炎症", "呼吸困难", "海拔缺氧", "花粉过敏", "刘邦", "韩信", "齐王", "项羽", "萧何",
]


def is_safe(s: str, char2id: Dict[str, int]) -> bool:
    if any(w in s for w in EXAM_FORBID_WORDS):
        return False
    return all(c in char2id for c in s)


def mine_clean_spans(root: Path, char2id: Dict[str, int], seed: int = 20261223) -> Tuple[List[str], List[str]]:
    """
    Mine thousands of genuine 2–5 char Chinese noun/event phrases from `scope_corpus.jsonl.gz`
    strictly inside `char2id` and 100% disjoint from all 5 Mirrors.
    Also creates ~800 rare/unfamiliar valid-char 2–4 char compound tokens so the Reasoning Layer
    learns **slot-invariant** causal geometry that generalizes to totally unseen / invented words!
    """
    rng = random.Random(seed)
    zh_re = re.compile(r"^[\u4e00-\u9fff]+$")
    real_spans: Set[str] = set()
    scope_gz = root / "checkpoints/v2_hippo_512_grad_v2/scope_corpus.jsonl.gz"
    if scope_gz.exists():
        with gzip.open(scope_gz, "rt", encoding="utf-8") as f:
            for ln in f:
                try:
                    t = str(json.loads(ln).get("text", "")).strip()
                except Exception:
                    continue
                if not is_safe(t, char2id):
                    continue
                for cl in re.split(r"[，。；！？、：（）《》“”]", t):
                    cl = cl.strip()
                    if 2 <= len(cl) <= 5 and zh_re.match(cl) and is_safe(cl, char2id):
                        real_spans.add(cl)
                if len(real_spans) >= 5000:
                    break

    # Also build rare valid-char compound spans (OOV to 40k word table, in Hippocampus char2id!)
    # so BridgeQK64 learns to recognize causal operators REGARDLESS of whether A/B are known or invented!
    zh_chars = [c for c in char2id.keys() if "\u4e00" <= c <= "\u9fff" and is_safe(c, char2id)]
    rng.shuffle(zh_chars)
    rare_compounds: List[str] = []
    for _ in range(1200):
        ln_c = rng.choice([2, 3, 4])
        w = "".join(zh_chars[rng.randrange(len(zh_chars))] for _ in range(ln_c))
        if is_safe(w, char2id):
            rare_compounds.append(w)

    real_list = list(real_spans)
    rng.shuffle(real_list)
    return real_list, rare_compounds


def build_implicit_causal_corpus(
    real_spans: List[str],
    rare_compounds: List[str],
    char2id: Dict[str, int],
    seed: int = 20261223,
) -> List[Dict]:
    """
    6,000 natural + slot-invariant implicit causal & non-causal background sentences across
    diverse Chinese connectors (`导致 / 引发 / 引起 / 造成 / 促使 / 使得 / 带来 / 触发 / 会导致 / 会引发 /
    容易导致 / 必然导致 / 只要...就会... / 一旦...就会... / 因为...所以...`).
    Zero overlap with any 5-Mirror exam concepts!
    """
    rng = random.Random(seed)
    rows: List[Dict] = []

    causal_tpls = [
        "{a}会导致{b}",
        "{a}会引发{b}",
        "{a}导致{b}",
        "{a}引发{b}",
        "{a}会引起{b}",
        "{a}引起{b}",
        "{a}会造成{b}",
        "{a}造成{b}",
        "{a}容易导致{b}",
        "{a}必然引发{b}",
        "{a}会促使{b}",
        "{a}会带来{b}",
        "{a}会触发{b}",
        "只要{a}就会导致{b}",
        "一旦{a}就会引发{b}",
        "由于{a}从而造成{b}",
        "{a}同样会导致{b}",
        "{a}也会引发{b}",
    ]

    bg_tpls = [
        "{a}和{b}在旁边同时出现",
        "{a}与{b}摆在同一个房间里",
        "昨天同时看到了{a}和{b}",
        "{a}在左边而{b}在右边",
        "清单上记录着{a}以及{b}",
        "大家在讨论{a}和{b}的区别",
        "书桌上面放着{a}与{b}",
        "{a}跟{b}是两种不同的东西",
        "人们常把{a}和{b}拿来比较",
        "展厅里陈列着{a}与{b}",
        "清早经过时看见{a}旁边有{b}",
        "笔记里并列写着{a}和{b}",
    ]

    def pick_pair(use_rare: bool) -> Tuple[str, str]:
        pool = rare_compounds if use_rare else real_spans
        a = pool[rng.randrange(len(pool))]
        b = pool[rng.randrange(len(pool))]
        while b == a or a in b or b in a:
            b = pool[rng.randrange(len(pool))]
        return a, b

    # 3,600 causal examples: 65% real Chinese spans, 35% rare OOV compounds (crucial for Mirror 1 invented words!)
    for idx in range(3600):
        a, b = pick_pair(use_rare=(idx % 10 < 4))
        tpl = causal_tpls[idx % len(causal_tpls)]
        sent = tpl.format(a=a, b=b)
        if is_safe(sent, char2id):
            rows.append({"kind": "causal", "text": sent, "src": a, "dst": b})

    # 2,400 non-causal background / co-occurrence examples (matched 65%/35% real vs rare!)
    for idx in range(2400):
        a, b = pick_pair(use_rare=(idx % 10 < 4))
        tpl = bg_tpls[idx % len(bg_tpls)]
        sent = tpl.format(a=a, b=b)
        if is_safe(sent, char2id):
            rows.append({"kind": "bg", "text": sent, "src": a, "dst": b})

    rng.shuffle(rows)
    return rows


def build_implicit_analogy_triplets(char2id: Dict[str, int], seed: int = 20261223) -> List[Dict]:
    """
    Build ~3,000 cross-domain structural analogy triplets across 8 abstract relational archetypes
    (100% disjoint from Mirror 4's 6 test scenarios!).
    Each triplet `(anchor, iso_pos, surface_trap_neg)` has:
    - `anchor` & `iso_pos`: ZERO shared content nouns/verbs, DIFFERENT everyday/science/craft domains,
      SAME abstract relational structure!
    - `surface_trap_neg`: SHARES concrete domain nouns with `anchor`, DIFFERENT neutral/descriptive
      structure (no causal chain / no reversal / no conflict)!
    """
    rng = random.Random(seed)

    # Each archetype holds diverse domain realizations: (isomorphic_event, same_domain_neutral_trap)
    archetypes: Dict[str, List[Tuple[str, str]]] = {
        # 1. Trust/Appointment -> Abuse -> Betrayal (distinct domains: guild, ship, kitchen, band, ranch, workshop...)
        "trust_abuse_betray": [
            ("船长委任大副保管航海图，大副掌舵后竟偷走罗盘独自逃离。", "大副站在甲板上擦拭罗盘，对照航海图测量今日风向。"),
            ("掌柜提拔伙计打理茶行，伙计摸清门道后私下带走全部熟客。", "伙计清晨打扫茶行门面，整齐摆放刚运到的新茶礼盒。"),
            ("师父传授徒弟祖传木工诀窍，徒弟学成后转头泄露给对家。", "徒弟在木工作坊里打磨刨花，仔细核对家具榫卯尺寸。"),
            ("剧团重用新秀担任主角，新秀成名后单方面撕毁合约离团。", "剧团新秀在排练厅练习台词，反复揣摩舞台走位灯光。"),
            ("队长安排副手负责后勤物资，副手掌管仓库后悄悄倒卖装备。", "副手在仓库里清点后勤装备，按编号登记登山绳与干粮。"),
            ("村长托付乡邻看守粮仓钥匙，乡邻借机监守自盗运走新谷。", "乡邻沿着粮仓外墙巡查屋瓦，确认新谷通风干燥完好。"),
            ("导师推荐学生主持实验课题，学生拿到数据后署名抢占成果。", "学生在实验室整理实验记录，核对仪器读数与样本标签。"),
            ("园主聘请花匠打理珍稀兰圃，花匠熟悉培育后私卖名贵母株。", "花匠提着水壶走进兰圃浇水，轻柔擦拭翠绿兰叶灰尘。"),
        ],
        # 2. Multi-step cascading deterioration (A -> B -> C)
        "cascade_breakdown": [
            ("水泵滤网长期堵塞造成供水减少，最终引起锅炉干烧报废。", "工人打开水泵机房检查滤网，记录锅炉压力表正常读数。"),
            ("冷库门封条老化引起冷气外泄，结果导致整批鲜果腐烂变质。", "搬运工推着推车进出冷库，把新鲜水果按箱码放整齐。"),
            ("齿轮润滑油耗尽引发轴瓦过热，最后造成整台机床卡死停转。", "技师在机床旁边调试润滑油管，擦亮齿轮外壳金属铭牌。"),
            ("堤岸蚁穴不断扩大导致土体松动，最终酿成夜间管涌决口。", "巡堤员背着铁锹沿着堤岸慢走，查看草坡排水沟是否通畅。"),
            ("港口航道泥沙堆积引起吃水变浅，结果迫使大型货轮绕道停靠。", "货轮鸣笛缓缓驶入港口泊位，岸边吊机正在平稳装卸集装箱。"),
            ("电池散热通道积灰引发温升过高，最终触发主板保护彻底断电。", "维修员拆开电池外壳清理灰尘，用毛刷轻扫主板散热鳍片。"),
            ("温室薄膜破损造成夜间热量散失，结果害得幼苗大面积冻伤。", "菜农清晨走进温室掀开草帘，查看嫩绿幼苗的长势与湿度。"),
            ("乐器琴弦受潮生锈导致张力失衡，最后引起演出中途突然崩断。", "调音师轻轻拨动吉他琴弦试音，在琴盒里放入一包干燥剂。"),
        ],
        # 3. Early warning -> Timely action -> Disaster prevented
        "early_warning_prevent": [
            ("值班员提前发现油罐压力异常，迅速泄压保住了整座油库。", "值班员穿着工装巡视油库围墙，在巡检表上签下今日日期。"),
            ("领航员及早察觉暗礁水色变化，果断转向躲开了触礁险情。", "领航员举起望远镜眺望海面，在海图旁记下潮汐涨落时刻。"),
            ("侦察兵提前探明山谷伏兵动向，大军及时绕道避开了围歼。", "侦察兵牵着战马在山谷溪边饮水，整理行囊里的干粮水壶。"),
            ("质检员及时查出焊缝细微裂纹，立即返工杜绝了桥梁隐患。", "质检员戴着安全帽走过钢梁工地，拿着卷尺复核焊缝宽度。"),
            ("兽医及早识破鸡群食欲减退征兆，迅速隔离保住了整个养殖场。", "兽医提着药箱来到养殖场鸡舍，向饲养员讲解日常消毒流程。"),
            ("调度员提前察觉支流洪峰逼近，果断错峰泄洪护住了下游城镇。", "调度员坐在水文站窗前翻看图纸，整理历年支流降雨观测表。"),
            ("消防员及早闻到楼道焦糊气味，及时断电扑灭了初期火情。", "消防员在社区广场演示灭火器用法，耐心解答居民安全提问。"),
            ("园艺师提前发现叶片蚜虫斑点，立即喷药保住了整片果园收成。", "园艺师背着竹筐穿过果园小路，修剪枝头多余的遮阴嫩枝。"),
        ],
        # 4. Evidence -> Exoneration / Correction of false blame
        "evidence_exonerate": [
            ("店长调取门口监控拍到野猫撞翻花瓶，当场洗清了保洁员的嫌疑。", "保洁员拿着拖把清扫门口瓷砖，把落地花瓶摆回大厅角落。"),
            ("老师比对笔迹查出涂改源自他人，公开还了班长一个清白。", "班长在教室黑板前分发作业本，提醒同学按时交齐练习册。"),
            ("站长核对车票存根找到检票失误，立刻免除了旅客的补票罚款。", "旅客拿着车票排队通过检票闸机，沿着站台指示牌寻找车厢。"),
            ("药师复检化验单发现标号贴错，及时纠正了对煎药工的误判。", "煎药工在药房里按方称量草药，把药包整齐摆上木质柜台。"),
            ("主编查验原始底稿证实排字出错，公开撤销了对记者的通报批评。", "记者坐在编辑部电脑前整理采访录音，反复校对新闻稿标题。"),
            ("库管核查出库流水揪出系统漏记，彻底解除了对司机的误会。", "司机发动货车驶出物流园区大门，按照导航路线前往城东仓库。"),
            ("船医检验饮水桶查明病因来自海盐，洗刷了厨师用料不洁的冤枉。", "厨师在船舱厨房里淘米洗菜，准备傍晚船员们的热汤晚餐。"),
            ("教官回放靶场测速仪确认风向突变，恢复了射手的考核成绩。", "射手趴在靶场草垫上调整呼吸，仔细擦拭瞄准镜上的露水。"),
        ],
        # 5. Over-intervention / Short-sighted shortcut backfiring
        "over_intervene_backfire": [
            ("花农急于催花每天猛浇浓肥，反而烧坏根系让盆栽整株枯萎。", "花农清晨提着喷壶给盆栽浇水，把盛开的月季移到向阳窗台。"),
            ("匠人为赶工期省去烘干工序，结果做出的木门没几天就开裂变形。", "匠人在木工棚里挑选纹理笔直的松木，按照图纸画下切割墨线。"),
            ("厨师想提鲜倒入过量调味料，反而盖住食材本味让整锅汤难以入口。", "厨师站在灶台边文火慢炖清汤，用勺子轻轻撇去表面浮油。"),
            ("跑者为冲成绩天天加倍猛练，结果拉伤膝盖不得不提前退赛。", "跑者换上透气跑鞋在塑胶跑道热身，按配速表匀速跑完五公里。"),
            ("织工为求快把纱线绷得过紧，反而频繁断线拖慢了整匹布的进度。", "织工坐在织布机前穿梭引线，细心检查布面花纹是否匀称平整。"),
            ("养鱼人怕饿着鱼苗成把撒饲料，结果污染水质导致鱼塘缺氧翻塘。", "养鱼人划着小船巡视鱼塘水面，观察清澈塘水里游动的鱼群。"),
            ("画师反复厚涂想遮盖细小笔误，反而弄脏画面毁掉了原本的灵气。", "画师铺开宣纸研好清墨，站在画案前凝神勾勒远山轮廓线条。"),
            ("修表匠图省事强行拧紧发条，反而崩断游丝让怀表彻底停摆。", "修表匠戴着放大镜坐在灯下，用镊子小心摆正怀表内部齿轮。"),
        ],
        # 6. Superficial gain vs Hidden flaw (Polarity contrast!)
        "surface_vs_hidden_flaw": [
            ("涂料表面光鲜亮丽，实际甲醛超标并未达到环保标准。", "工人刷完墙壁涂料打开门窗通风，在角落码放干净滚筒刷。"),
            ("捷径看似少走三里，其实泥泞陡峭根本无法通行车辆。", "行人沿着山间步道慢慢前行，欣赏路边盛开的野花与松林。"),
            ("折扣表面便宜划算，暗地却缩水材质并不值得入手。", "顾客在商场货架前对比商品标价，挑选尺码合适的棉质外套。"),
            ("旧桥外形结实厚重，内部钢筋早已被海水侵蚀并不安全。", "石桥横跨清澈河面连接两岸集市，傍晚常有居民在桥头乘凉。"),
            ("口号听起来慷慨激昂，实际空洞无物根本没有落实办法。", "代表们在礼堂里认真翻阅会议手册，逐条记录讨论发言要点。"),
            ("新机外观轻薄时尚，实则散热极差并不能稳定高负荷运行。", "店员擦拭展柜里的电子设备屏幕，向顾客介绍基础操作按键。"),
            ("糖果包装精美诱人，其实色素过量对儿童牙齿并无益处。", "货架上摆满五颜六色的水果糖盒，小朋友拉着妈妈挑选口味。"),
            ("协议条款表面公平对等，暗藏违约陷阱其实并未保护弱势一方。", "双方律师在会议室里逐页核对合同日期，确认附件盖章齐全。"),
        ],
        # 7. Cooperation solving what single effort failed
        "cooperation_success": [
            ("单靠一人推不动沉重石磨，邻居齐心合力终于把石磨抬进院子。", "院子角落里摆着一盘青石磨盘，旁边堆着晒干的金黄玉米棒。"),
            ("木匠独自搭不起高大屋梁，瓦匠铁匠搭手配合顺利封了屋顶。", "瓦匠站在梯子上整齐码放青瓦，阳光照在崭新的木质屋檐上。"),
            ("小船独行难闯急流险滩，几艘渔船彼此拉纤协作平安渡过峡谷。", "几艘木制渔船停泊在平缓港湾，渔民坐在船头修补尼龙渔网。"),
            ("单台水车抽不干深坑积水，全村接力架起三台水车迅速排清了涝水。", "溪边木水车随着水流缓缓转动，清凉溪水顺着竹槽流进稻田。"),
            ("一人抄录厚重典籍进度极慢，书院学子分工校抄半月便整理完毕。", "书院书架上整齐排列着线装古籍，学子们在窗前静静临摹字帖。"),
            ("单个哨所看不清迷雾山谷，三座山头联手传信及时锁定了迷路旅人。", "山头哨所升起一缕淡白炊烟，远方群山在清晨薄雾里若隐若现。"),
        ],
        # 8. Negated premise vs Affirmative reality contrast (Polarity structure!)
        "negation_polarity_contrast": [
            ("房间没有通电，因此照明灯并没有亮起来。", "电工站在房间中央安装吊灯，把灯罩擦得一尘不染明亮透彻。"),
            ("水缸里没有蓄水，所以水瓢舀不出一滴清水。", "老汉挑着两只木桶走在青石小路上，桶里装满刚打的井水。"),
            ("炉膛里没有生火，于是铁锅一直保持冰凉没有冒热气。", "灶台上架着一口擦得发亮的大铁锅，旁边整齐码着干燥柴火。"),
            ("信封里没有装信纸，因此收件人打开发现里面空无一物。", "邮递员骑着绿色自行车穿过胡同，把信封稳稳投进门前信箱。"),
            ("仓库大门并未上锁，导致夜里一阵风就把它吹开了。", "管理员傍晚检查仓库窗户插销，顺手把钥匙挂回值班室墙上。"),
            ("花盆底部没有留排水孔，结果浇水后积水排不出去淹了花根。", "阳台上摆着一排素雅陶瓷花盆，里面种着绿油油的多肉植物。"),
        ],
        # 9. Single bottleneck stalling an entire flow
        "bottleneck_stall": [
            ("收费站只有一条通道开放，结果造成整条高速排起数公里长龙。", "司机摇下车窗递过高速通行卡，收费员微笑点头示意放行。"),
            ("厨房仅剩一只灶眼能点火，导致大堂十几桌客人迟迟等不到菜。", "服务员端着瓷盘穿梭在餐桌之间，礼貌询问客人茶水是否续杯。"),
            ("印刷厂装订机突然卡纸，使得全部已经印好的画册堆在车间出不去。", "工人在印刷车间核对画册色卡，把刚裁切好的封面叠放整齐。"),
            ("诊所抽血窗口只安排一人值守，结果候诊大厅挤满焦急等待的病人。", "护士在候诊大厅整理叫号屏，提醒病人按照顺序安静就座。"),
            ("渡口仅留一艘老旧木船摆渡，造成两岸赶集村民从清晨等到正午。", "船夫解开岸边缆绳撑起竹篙，清澈江面上飘过几只白鹭。"),
            ("分拣中心扫码仪频繁失灵，导致数千件包裹滞留在传送带前无法发货。", "快递员把包裹按区域搬上货架，仔细核对每张运单上的条码。"),
        ],
        # 10. Mutual concession reaching durable settlement
        "mutual_concession_peace": [
            ("两户邻居各自退让半尺地界，多年争执不休的宅基纠纷终于彻底平息。", "两户邻居在宅基地旁栽下枣树，傍晚坐在门槛边聊起家常。"),
            ("茶商主动降低三成运费而货主延长交期，双方顺利签下长期供货协议。", "茶商与货主在茶室品尝新茶，翻看今年各省茶园的采摘记录。"),
            ("乐队主唱放宽编曲限制且鼓手调整节奏，整支团队重归默契录完新专辑。", "主唱和鼓手在录音棚调试话筒，检查琴弦音准与耳机监听音量。"),
            ("摊主同意让利两元而顾客多买两斤，原本僵持的讨价还价立刻皆大欢喜。", "摊主在菜市场摆好新鲜番茄，顾客提着竹篮挑选饱满红润的果实。"),
            ("甲方放宽验收周期且乙方补派两名技师，停滞半月的装修工程重新启动。", "技师在客厅墙面拉起水平线，认真测量瓷砖缝隙与踢脚线尺寸。"),
            ("两所中学商定共享操场并错开课间，长期紧张的场地矛盾迎刃而解。", "中学生们在操场跑道上做早操，清晨阳光洒满红色塑胶草坪。"),
        ],
        # 11. Gradual small neglect accumulating into sudden collapse
        "gradual_erosion_collapse": [
            ("屋檐瓦片长年渗水无人修补，日积月累泡烂主梁终于在一夜暴雨中塌顶。", "木匠搬来竹梯靠在屋檐边，逐片擦净青瓦上的苔藓与落叶。"),
            ("帐目每天少记几笔零星开销，半年滚雪球般累积出巨大亏空震惊全行。", "会计坐在书桌前拨动算盘，按月份把票据装订进牛皮纸档案袋。"),
            ("绳索天天在石棱上轻微磨损，起初毫不起眼最终吊起重物时骤然崩断。", "石匠把麻绳盘成圆圈挂在墙钩，拿起凿子轻轻修整石块边缘。"),
            ("鱼缸滤棉数月不洗悄悄滋生杂质，水质慢慢恶化直到整缸锦鲤突然翻白。", "主人站在鱼缸前撒下一小撮鱼食，观赏色彩斑斓的锦鲤游来游去。"),
            ("轴承每天少滴几滴润滑油，磨损一点点加深终于在满载运转时彻底抱死。", "机修工擦净双手翻开保养手册，记录这台电机本月的累计工时。"),
            ("草坪边缘杂草起初只冒出几株，放任不管两个夏天竟蔓延吞没整片花坛。", "园丁推着修剪机沿花坛慢行，空气中弥漫着青草泥土的清香。"),
        ],
        # 12. Wrong diagnosis / treating symptom instead of root cause
        "misdiagnosis_worsen": [
            ("木船漏水却只顾往外舀水不堵裂缝，忙活半天船舱照样越灌越满。", "老船工坐在船舱里整理木桨，把防水桐油均匀刷在甲板木板上。"),
            ("屋里潮湿发霉却只靠反复粉刷白墙，未修外墙暗管结果墙皮再次大片脱落。", "油漆工调好乳胶漆拎起滚筒，沿着墙角细致涂刷洁白均匀的涂层。"),
            ("机器异响却只把外壳螺栓越拧越紧，没换弯曲主轴反而加速零件全部磨损。", "操作工站在机床旁核对图纸，按流程检查仪表盘上的各项参数。"),
            ("池塘藻类疯长却只靠人工打捞表面浮藻，不截断上游污水没三天又绿成一片。", "清洁员划着小舟穿过荷花池，把飘落的枯叶收进船头的竹篓里。"),
            ("员工士气低落却只靠严厉罚款施压，不解决排班过重导致辞职人数翻倍增加。", "主管在会议室宣读下月值班表，提醒大家按时提交季度工作总结。"),
            ("庄稼发黄却盲目狂撒化肥不查虫害，根部早被地下害虫啃空越施肥越枯萎。", "村民背着竹篓走过田埂小路，查看灌溉水渠里的水位与流速。"),
        ],
        # 13. Diverting resources to one side starving the other
        "resource_diversion_neglect": [
            ("剧组把九成经费全砸在华丽布景上，导致剧本打磨仓促上映后口碑惨淡。", "美术师在摄影棚搭建古风庭院布景，认真核对灯笼雕花与门窗配色。"),
            ("城守抽调全部精锐奔赴东门迎敌，致使西门空虚被敌军趁夜轻松突破。", "守城士兵列队走上青砖城墙，轮班擦拭长矛并检查箭楼火把。"),
            ("工坊把所有熟手都调去赶制高价雕件，结果常规日用器皿断货丢掉老客源。", "工匠在木桌前仔细雕刻花纹，把完工的木盒整齐摆进展示橱窗。"),
            ("农户把全部井水引去浇灌南坡果树，致使北坡麦田干裂抽穗期大幅减收。", "农户清晨打开水泵检查胶管，沿着果园石阶察看树冠枝叶长势。"),
            ("车厂把全部芯片优先装进新款旗舰车，导致主力畅销车型停产交期一再延误。", "质检员在装配车间核对车身编号，逐项测试车灯仪表与门锁开关。"),
            ("报社抽走调查记者全部改写娱乐花边，结果深度专栏质量滑坡读者大量流失。", "记者坐在办公桌前翻看旧报纸，把本周采访提纲工整抄进笔记本。"),
        ],
        # 14. Dual-track hard multi-noun trust/proof expansions (broad everyday scenes, 0 Mirror 4 words!)
        "hidden_truth_vindication": [
            ("审计员逐页翻查旧合同揪出暗中篡改的日期，当众还了采购员一个公道。", "采购员抱着合同文件夹走进档案室，按照年份标签整齐摆上铁架。"),
            ("钟表师拆开古钟机芯找到卡住齿轮的断针，当场证明了看管员并非失职。", "看管员拿着绒布擦拭古钟玻璃门，听着均匀清脆的摆锤滴答声。"),
            ("园长查看温棚记录仪发现昨夜突然断电，立刻取消了对值夜工的严厉处分。", "值夜工沿着温棚走廊巡查温度计，顺手关好门口通风纱窗。"),
            ("队长复盘登山轨迹确认信号盲区所致，公开撤回了对向导擅自脱队的指责。", "向导背着登山包站在山脚路牌下，向队员讲解沿途补水点位置。"),
            ("药房掌柜复称草药核对抓药底方证实秤砣松动，当面洗清了学徒偷工的冤名。", "学徒在药房柜台后整理百子柜抽屉，把晒干的枸杞甘草分袋装好。"),
            ("校方调看实验日志查明试剂出厂早已变质，彻底澄清了对助教操作失误的误解。", "助教穿着白大褂整理实验台玻璃瓶，把试管架冲洗干净倒扣晾干。"),
        ],
    }

    # Purely automatic uniform multi-noun surface-trap generator across ALL 14 archetypes
    # (ZERO manual per-archetype bias dict!): samples 3 distinct 2-char content chunks from
    # each anchor into neutral routine templates so EVERY archetype equally trains `BridgeQK64`
    # to suppress shared concrete nouns and lock onto pure abstract relational structure!
    hard_neutral_templates = [
        "{n1}在旁边整理{n2}，随后又仔细查看了{n3}的摆放位置。",
        "大家围着{n1}和{n2}轻声交流，顺便把{n3}登记到日常清单里。",
        "清晨阳光照在{n1}身上，旁边的{n2}与{n3}都显得格外安静整洁。",
        "{n1}按惯例巡视了一圈，顺手擦净{n2}并核对好{n3}的数量。",
    ]

    def extract_three_chunks(sent: str) -> List[str]:
        parts = [p for p in re.split(r"[，。！？、；：]", sent) if len(p) >= 2]
        chunks: List[str] = []
        for p in parts:
            for s in (p[:2], p[len(p)//2:len(p)//2+2], p[-2:]):
                if len(s) == 2 and s not in chunks and is_safe(s, char2id):
                    chunks.append(s)
        return chunks

    triplets: List[Dict] = []
    target_per_arch = 140
    for arch_name, items in archetypes.items():
        clean_items = [(iso, trap) for (iso, trap) in items if is_safe(iso, char2id) and is_safe(trap, char2id)]
        n = len(clean_items)
        arch_triplets: List[Dict] = []
        for i in range(n):
            anc, trap_i = clean_items[i]
            chunks = extract_three_chunks(anc)
            auto_traps: List[str] = []
            if len(chunks) >= 3:
                for tpl in hard_neutral_templates:
                    n1, n2, n3 = rng.sample(chunks, 3)
                    cand = tpl.format(n1=n1, n2=n2, n3=n3)
                    if is_safe(cand, char2id):
                        auto_traps.append(cand)
            for j in range(n):
                if i == j:
                    continue
                iso_j, _ = clean_items[j]
                # 1. Hand-crafted same-domain surface trap
                arch_triplets.append({
                    "archetype": arch_name,
                    "anchor": anc,
                    "pos_iso": iso_j,
                    "neg_trap": trap_i,
                })
                # 2. Automatic 3-chunk hard routine trap (uniformly across ALL 14 archetypes!)
                if auto_traps:
                    arch_triplets.append({
                        "archetype": arch_name,
                        "anchor": anc,
                        "pos_iso": iso_j,
                        "neg_trap": rng.choice(auto_traps),
                    })
                # 3. Cross-archetype negative (keeps distinct relational archetypes cleanly separated)
                other_arch = rng.choice([k for k in archetypes.keys() if k != arch_name])
                other_iso = rng.choice(archetypes[other_arch])[0]
                if is_safe(other_iso, char2id):
                    arch_triplets.append({
                        "archetype": arch_name,
                        "anchor": anc,
                        "pos_iso": iso_j,
                        "neg_trap": other_iso,
                    })
        rng.shuffle(arch_triplets)
        # Strictly uniform per-archetype quota so NO archetype dominates or gets starved!
        if len(arch_triplets) >= target_per_arch:
            triplets.extend(arch_triplets[:target_per_arch])
        else:
            # Upsample cleanly to exact uniform quota
            for k in range(target_per_arch):
                triplets.append(arch_triplets[k % len(arch_triplets)])

    rng.shuffle(triplets)
    return triplets


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/implicit_reasoning_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    real_spans, rare_compounds = mine_clean_spans(root, char2id)
    causal_rows = build_implicit_causal_corpus(real_spans, rare_compounds, char2id)
    analogy_rows = build_implicit_analogy_triplets(char2id)

    # Hard verification: ZERO leak of ANY 5-Mirror word across entire corpus!
    for r in causal_rows:
        assert is_safe(r["text"], char2id), f"Leak in causal: {r}"
    for r in analogy_rows:
        for k in ("anchor", "pos_iso", "neg_trap"):
            assert is_safe(r[k], char2id), f"Leak in analogy: {r}"

    p_c = out_dir / "implicit_causal_pairs.jsonl"
    p_a = out_dir / "implicit_analogy_triplets.jsonl"
    with p_c.open("w", encoding="utf-8") as f:
        for r in causal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with p_a.open("w", encoding="utf-8") as f:
        for r in analogy_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Implicit Reasoning Corpus Ready in {time.time()-t0:.1f}s] "
        f"0% 5-Mirror leak, 0 OOV (<= {len(char2id)} Hippocampus chars)!\n"
        f"  · implicit_causal_pairs.jsonl  : {len(causal_rows)} rows "
        f"(causal={sum(1 for r in causal_rows if r['kind']=='causal')}, bg={sum(1 for r in causal_rows if r['kind']=='bg')})\n"
        f"  · implicit_analogy_triplets.jsonl: {len(analogy_rows)} triplets across 14 cross-domain archetypes!"
    )


if __name__ == "__main__":
    main()
