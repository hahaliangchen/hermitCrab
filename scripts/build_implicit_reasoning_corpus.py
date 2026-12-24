#!/usr/bin/env python3
r"""
HermitCrab V2 · Zero-Leakage Counterfactual & Non-Template Reasoning Corpus Builder
===================================================================================
Strictly obeys `AGENTS.md` §1–§2 & minimal-intervention anti-memorization discipline:
- **100% ZERO LEAKAGE**: hard-bans EVERY entity, noun, and domain scenario from:
  1. All 5 Mirrors + Blind 4B (`v2_reasoning_5mirror_exam.rs`),
  2. Shiji / Medical / Conversation exams (`v2_conversation_exam.rs`),
  3. EVERY scenario & entity in `examples/audit_memorization_vs_reasoning.rs` (1A/1B/1C/1D)!
- **Strictly `<= Hippocampus 8,495-char vocab`** (`0 OOV`).
- Produces two adversarially balanced datasets:
  1. `implicit_causal_pairs.jsonl` (~10,000 rows):
     - Forward explicit & implicit/conditional causal (`导致/引发/如果...就.../若...则.../一...就.../随之/跟着`);
     - Reversed-order causal attribution (`B源于A / B源自A / B是因为A / B由A引起 / 之所以B是因为A`);
     - Necessary-condition reversed (`没有A就不会有B / 只有A才会B` -> logically `B ⇒ A`);
     - Hard non-causal negatives: static co-occurrence + **pure temporal succession** (`先看到A，接着又遇见B`)
       + **explicitly negated / independent causation** (`A并不会导致B`, `A与B互不影响`).
  2. `implicit_analogy_triplets.jsonl` (~4,800 minimal-intervention counterfactual triplets across
     12 disjoint everyday/craft/nature/science archetypes):
     - Every exemplar carries `(pos_event, same_setup_same_connective_outcome_flipped_neg, natural_neutral_neg)`
       so `BridgeQK64` CANNOT cheat via shared connectives (`竟/最后/彻底`) or shared setup verbs, and
       MUST separate genuine outcome polarity & relational structure!
"""

import gzip
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

from build_phase1_chinese_corpus import load_hcb5_char2id

# Hard zero-leakage guard: ban EVERY concept/entity from 5 Mirrors + Blind 4B + Shiji +
# Conversation Exam + EVERY 1A/1B/1C/1D scenario in `audit_memorization_vs_reasoning.rs`!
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
    # Mirror 4B (4 blind unseen-archetype scenarios)
    "水手", "顺风", "扬帆", "滑翔", "气流", "盘旋",
    "壁虎", "断尾", "天敌", "车队", "物资", "暴风雪",
    "铁匠", "钢坯", "火候", "宝刀", "面包师", "塌陷", "发酵", "欧包",
    "防波堤", "内港", "巨浪", "倾覆", "哨站", "补给营", "遇袭",
    # Mirror 5 (financial sophistry & swap)
    "虚增", "财务造假", "审计爆雷", "股价", "崩盘", "股东", "清仓", "政策收紧", "甲公司", "乙公司",
    # Medical / Shiji / Conversation Exam
    "细菌感染", "肺部炎症", "呼吸困难", "海拔缺氧", "花粉过敏", "刘邦", "韩信", "齐王", "项羽", "萧何",
    "紫晶", "寒气", "木门", "结霜", "冷风", "陈明", "橘猫", "赵叔", "刺猬",
    # EVERY scenario & entity from `examples/audit_memorization_vs_reasoning.rs` (1A/1B/1C/1D)!
    "温度升高", "水分蒸发", "空气湿润", "雾气聚集", "甲事件", "乙事件", "中南美", "成本等原因",
    "船长", "大副", "航海图", "罗盘", "远洋", "返航", "甲板",
    "师父", "徒弟", "木工", "诀窍", "对家", "作坊",
    "堤岸", "蚁穴", "土体", "管涌", "决口", "观测站",
    "齿轮", "润滑油", "轴瓦", "机床", "技师", "添油",
    "药师", "化验单", "标号", "煎药工", "草药",
    "库管", "出库流水", "漏记", "司机", "货品", "短缺", "处分",
    "园艺师", "蚜虫", "果园", "花农", "浓肥", "盆栽", "剧团", "新秀", "质检员", "焊缝", "桥梁",
    "两所中学", "操场", "课间",
]


def is_safe(s: str, char2id: Dict[str, int]) -> bool:
    if any(w in s for w in EXAM_FORBID_WORDS):
        return False
    return all(c in char2id for c in s)


def mine_clean_spans(root: Path, char2id: Dict[str, int], seed: int = 20261224) -> Tuple[List[str], List[str]]:
    """Mine real 2–5 char Chinese spans + rare OOV compounds strictly inside HCB5 vocab and disjoint from all evals."""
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

    zh_chars = [c for c in char2id.keys() if "\u4e00" <= c <= "\u9fff" and is_safe(c, char2id)]
    rng.shuffle(zh_chars)
    rare_compounds: List[str] = []
    for _ in range(1500):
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
    seed: int = 20261224,
) -> List[Dict]:
    """
    ~10,000 structurally diverse causal, reversed-causal, conditional, and hard non-causal examples:
    - Forward explicit causal (`导致/引发/造成/引起/促使/带来/触发/酿成`)
    - Forward implicit/comma conditionals (`如果...就.../如果发生了...随之出现/...一发生...就跟着来了/若...则...`)
    - Reversed-order causal attribution (`B源于A / B源自A / B是因为A / B由A引起 / 之所以B是因为A` -> `src=a, dst=b`)
    - Necessary-condition reversed (`没有A就不会出现B / 只有A之后才发生B` -> `src=b, dst=a`)
    - Hard non-causal negatives: static co-occurrence + pure temporal succession + explicitly negated causation!
    """
    rng = random.Random(seed)
    rows: List[Dict] = []

    # (template, src_is_a)
    forward_causal_tpls: List[Tuple[str, bool]] = [
        ("{a}会导致{b}", True),
        ("{a}会引发{b}", True),
        ("{a}导致{b}", True),
        ("{a}引发{b}", True),
        ("{a}会引起{b}", True),
        ("{a}引起{b}", True),
        ("{a}会造成{b}", True),
        ("{a}造成{b}", True),
        ("{a}容易导致{b}", True),
        ("{a}必然引发{b}", True),
        ("{a}会促使{b}", True),
        ("{a}会带来{b}", True),
        ("{a}会触发{b}", True),
        ("{a}同样会导致{b}", True),
        ("{a}也会引发{b}", True),
        ("只要{a}就会导致{b}", True),
        ("一旦{a}就会引发{b}", True),
        ("由于{a}从而造成{b}", True),
        # Non-template implicit & comma-joined conditionals (`如果...就...`, `一...就...`, `若...则...`, `随之`)
        ("如果{a}，就会出现{b}", True),
        ("如果发生了{a}，{b}随之出现", True),
        ("只要发生{a}，{b}就会跟着出现", True),
        ("{a}一发生，{b}就跟着来了", True),
        ("{a}一出现，{b}便随之产生", True),
        ("若出现{a}，则必然产生{b}", True),
        ("一旦出现{a}，{b}紧接着就发生", True),
        ("因为发生了{a}，所以产生了{b}", True),
        ("由于出现{a}，进而带来了{b}", True),
        ("伴随着{a}，{b}随之而来", True),
    ]

    # Reversed-order causal (`b` appears LEFT of `a`, true cause is `a -> b`!)
    reversed_causal_tpls: List[Tuple[str, bool]] = [
        ("{b}源于{a}", True),
        ("{b}源自{a}", True),
        ("{b}来源于{a}", True),
        ("{b}是因为{a}", True),
        ("{b}是由{a}引起的", True),
        ("{b}是由{a}导致的", True),
        ("{b}是由{a}造成的", True),
        ("之所以出现{b}，是因为{a}", True),
        ("{b}的根源在于{a}", True),
        ("{b}归因于{a}", True),
        ("出现{b}全因{a}", True),
    ]

    # Necessary-condition patterns (`没有A就不会B` / `只有A才B` => logically `b -> a`!)
    necessary_cond_tpls: List[Tuple[str, bool]] = [
        ("没有{a}，就不会出现{b}", False),
        ("若无{a}，便不会产生{b}", False),
        ("只有{a}，才会发生{b}", False),
        ("只有{a}之后才发生了{b}", False),
        ("唯有存在{a}，才能出现{b}", False),
    ]

    # Hard non-causal negatives: static co-occurrence + pure temporal coincidence + negated causation!
    bg_tpls: List[str] = [
        # Static co-occurrence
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
        # Pure temporal sequence WITHOUT causation (critical anti-shortcut contrast!)
        "先看到了{a}，接着又遇见了{b}",
        "上午提到{a}，下午顺便聊起了{b}",
        "先处理完{a}，随后再去看{b}",
        "昨天刚经历{a}，今天碰巧遇到{b}",
        "先经过{a}，然后路过了{b}",
        "先记录了{a}，之后才整理{b}",
        # Explicitly negated or independent non-causation!
        "{a}并不会导致{b}",
        "{a}与{b}互不影响",
        "{a}和{b}之间没有因果关系",
        "虽然发生了{a}，但并没有引起{b}",
        "{b}并不是因为{a}",
        "{b}并非源于{a}",
    ]

    def pick_pair(use_rare: bool) -> Tuple[str, str]:
        pool = rare_compounds if use_rare else real_spans
        a = pool[rng.randrange(len(pool))]
        b = pool[rng.randrange(len(pool))]
        while b == a or a in b or b in a:
            b = pool[rng.randrange(len(pool))]
        return a, b

    # 3,600 forward explicit + implicit conditional causal
    for idx in range(3600):
        a, b = pick_pair(use_rare=(idx % 10 < 5))
        tpl, src_is_a = forward_causal_tpls[idx % len(forward_causal_tpls)]
        sent = tpl.format(a=a, b=b)
        if is_safe(sent, char2id):
            rows.append({"kind": "causal", "text": sent, "src": a if src_is_a else b, "dst": b if src_is_a else a})

    # 1,800 reversed causal (`B源于A` / `B是因为A` -> `a -> b`)
    for idx in range(1800):
        a, b = pick_pair(use_rare=(idx % 10 < 5))
        tpl, src_is_a = reversed_causal_tpls[idx % len(reversed_causal_tpls)]
        sent = tpl.format(a=a, b=b)
        if is_safe(sent, char2id):
            rows.append({"kind": "causal", "text": sent, "src": a if src_is_a else b, "dst": b if src_is_a else a})

    # 800 necessary-condition (`没有A就不会B` / `只有A才B` -> `b -> a`)
    for idx in range(800):
        a, b = pick_pair(use_rare=(idx % 10 < 5))
        tpl, src_is_a = necessary_cond_tpls[idx % len(necessary_cond_tpls)]
        sent = tpl.format(a=a, b=b)
        if is_safe(sent, char2id):
            rows.append({"kind": "causal", "text": sent, "src": a if src_is_a else b, "dst": b if src_is_a else a})

    # 3,800 hard non-causal negatives (co-occurrence + pure temporal + negated causation)
    for idx in range(3800):
        a, b = pick_pair(use_rare=(idx % 10 < 5))
        tpl = bg_tpls[idx % len(bg_tpls)]
        sent = tpl.format(a=a, b=b)
        if is_safe(sent, char2id):
            rows.append({"kind": "bg", "text": sent, "src": a, "dst": b})

    rng.shuffle(rows)
    return rows


def build_implicit_analogy_triplets(char2id: Dict[str, int], seed: int = 20261224) -> List[Dict]:
    """
    Build ~4,800 minimal-intervention counterfactual analogy triplets across 12 completely disjoint
    everyday/science/craft archetypes (0% leak of BOTH 5 Mirrors AND `audit_memorization_vs_reasoning.rs`!).
    Each item is a 3-tuple:
      `(pos_iso_event, same_setup_same_connective_outcome_flipped_neg, same_domain_neutral_neg)`
    so `BridgeQK64` CANNOT shortcut on `竟 / 最后 / 彻底 / 反而` or shared setup verbs, and MUST
    learn genuine outcome polarity & relational structure!
    """
    rng = random.Random(seed)

    # Tuple: (true_archetype_event, SAME-SETUP+CONNECTIVE FLIPPED-OUTCOME counterfactual, neutral_scene)
    archetypes: Dict[str, List[Tuple[str, str, str]]] = {
        # 1. Trust/Appointment -> Abuse -> Betrayal  vs  Loyal/Grateful Fulfillment (same setup + `竟`)
        "trust_abuse_betray": [
            (
                "掌柜提拔伙计打理茶行，伙计摸清门道后竟私下卷走全部熟客。",
                "掌柜提拔伙计打理茶行，伙计摸清门道后竟主动帮茶行拓宽销路。",
                "伙计清晨打扫茶行门面，整齐摆放刚运到的新茶礼盒。",
            ),
            (
                "队长安排副手负责后勤装备，副手掌管仓库后竟悄悄倒卖器材。",
                "队长安排副手负责后勤装备，副手掌管仓库后竟细心修好破损器材。",
                "副手在仓库里清点后勤器材，按编号登记登山绳与干粮。",
            ),
            (
                "村长托付乡邻看守粮仓钥匙，乡邻值守后竟监守自盗运走新谷。",
                "村长托付乡邻看守粮仓钥匙，乡邻值守后竟连夜抢盖油布护住新谷。",
                "乡邻沿着粮仓外墙巡查屋瓦，确认新谷通风干燥完好。",
            ),
            (
                "导师推荐学生主持实验课题，学生拿到数据后竟署名抢占成果。",
                "导师推荐学生主持实验课题，学生拿到数据后竟如实署上团队全员。",
                "学生在实验室整理实验记录，核对仪器读数与样本标签。",
            ),
            (
                "园主聘请花匠打理珍稀兰圃，花匠熟悉培育后竟私卖名贵母株。",
                "园主聘请花匠打理珍稀兰圃，花匠熟悉培育后竟成功繁育多盆新株。",
                "花匠提着水壶走进兰圃浇水，轻柔擦拭翠绿兰叶灰尘。",
            ),
            (
                "馆长授权助理保管古籍善本，助理拿到密钥后竟偷偷拆页转卖。",
                "馆长授权助理保管古籍善本，助理拿到密钥后竟义务修补虫蛀书页。",
                "助理戴着白手套整理书架，按朝代目录登记馆藏善本编号。",
            ),
            (
                "庄主委派管家经营南北商号，管家独掌账权后竟暗中转移银两。",
                "庄主委派管家经营南北商号，管家独掌账权后竟开源节流赚回盈余。",
                "管家坐在窗边拨动算盘，逐笔核对商号本月进出货清单。",
            ),
            (
                "乐团团长栽培新人担任首席，新人走红后竟单方面撕毁演出协议。",
                "乐团团长栽培新人担任首席，新人走红后竟坚持回团参加公益义演。",
                "乐团成员在排练厅调试乐器，反复核对下周音乐会曲目顺序。",
            ),
        ],
        # 2. Cascading Deterioration -> Collapse  vs  Timely Intervention -> Saved (same setup + `最终/最后`)
        "cascade_breakdown": [
            (
                "水泵滤网长期堵塞造成供水减少，最终引起锅炉干烧彻底报废。",
                "水泵滤网长期堵塞造成供水减少，最终值班员及时疏通保住了锅炉。",
                "工人打开水泵机房检查滤网，记录锅炉压力表正常读数。",
            ),
            (
                "冷库门封条老化引起冷气外泄，最后导致整批鲜果腐烂变质。",
                "冷库门封条老化引起冷气外泄，最后工人迅速换新封条护住了鲜果。",
                "搬运工推着推车进出冷库，把新鲜水果按箱码放整齐。",
            ),
            (
                "港口航道泥沙堆积引起吃水变浅，最终迫使大型货轮搁浅停航。",
                "港口航道泥沙堆积引起吃水变浅，最终清淤船连夜疏浚恢复了通航。",
                "货轮鸣笛缓缓驶入港口泊位，岸边吊机正在平稳装卸集装箱。",
            ),
            (
                "电池散热通道积灰引发温升过高，最后触发主板烧毁彻底瘫痪。",
                "电池散热通道积灰引发温升过高，最后维修员及时清灰保住了主板。",
                "维修员拆开电池外壳清理灰尘，用毛刷轻扫主板散热鳍片。",
            ),
            (
                "温室薄膜破损造成夜间热量散失，最终害得幼苗大面积冻伤枯萎。",
                "温室薄膜破损造成夜间热量散失，最终菜农连夜补膜保住了全部幼苗。",
                "菜农清晨走进温室掀开草帘，查看嫩绿幼苗的长势与湿度。",
            ),
            (
                "琴弦受潮生锈导致张力失衡，最后引起演出中途突然崩断失声。",
                "琴弦受潮生锈导致张力失衡，最后调音师提前换弦保住了整场演出。",
                "调音师轻轻拨动吉他琴弦试音，在琴盒里放入一包干燥剂。",
            ),
            (
                "屋顶排水槽落叶淤积引起雨水倒灌，最终泡坏木梁导致天花坍塌。",
                "屋顶排水槽落叶淤积引起雨水倒灌，最终物业及时清掏保住了屋顶。",
                "工人沿着梯子巡检屋顶檐沟，把干燥落叶装进随身编织袋里。",
            ),
            (
                "输油管道接口渗漏引发压力骤降，最后造成整条机组停摆报损。",
                "输油管道接口渗漏引发压力骤降，最后巡检员果断拧紧阀门保住了机组。",
                "巡检员沿着管道走廊核对表盘，把每小时压力读数记进台账。",
            ),
        ],
        # 3. Evidence -> Exoneration / Cleared of Blame  vs  Evidence -> Confirmed Guilt (same `核查/彻底`)
        "evidence_exonerate": [
            (
                "店长调取门口监控拍到野猫撞翻花瓶，彻底洗清了保洁员的嫌疑。",
                "店长调取门口监控拍到保洁员故意撞翻花瓶，彻底坐实了对他的追责。",
                "保洁员拿着拖把清扫门口瓷砖，把落地花瓶摆回大厅角落。",
            ),
            (
                "老师比对笔迹查出涂改源自他人，公开还了班长一个清白。",
                "老师比对笔迹确认涂改确系班长所为，公开维持了对他的批评。",
                "班长在教室黑板前分发作业本，提醒同学按时交齐练习册。",
            ),
            (
                "站长核对车票存根找到检票失误，彻底免除了旅客的补票罚款。",
                "站长核对车票存根查明旅客确系逃票，彻底坐实了补票罚款决定。",
                "旅客拿着车票排队通过检票闸机，沿着站台指示牌寻找车厢。",
            ),
            (
                "主编查验原始底稿证实排字出错，公开撤销了对记者的通报批评。",
                "主编查验原始底稿发现记者确实虚构事实，正式加重了通报批评。",
                "记者坐在编辑部电脑前整理采访录音，反复校对新闻稿标题。",
            ),
            (
                "船医检验饮水桶查明病因来自海盐，彻底洗刷了厨师的冤枉。",
                "船医检验饮水桶查明厨师确实用了变质原料，彻底坐实了失职追责。",
                "厨师在船舱厨房里淘米洗菜，准备傍晚船员们的热汤晚餐。",
            ),
            (
                "教官回放靶场测速仪确认风向突变，立即恢复了射手的考核成绩。",
                "教官回放靶场测速仪确认射手确有违规动作，正式取消了考核成绩。",
                "射手趴在靶场草垫上调整呼吸，仔细擦拭瞄准镜上的露水。",
            ),
            (
                "审计员逐页翻查旧合同揪出暗中篡改日期，当众还了采购员清白。",
                "审计员逐页翻查旧合同发现采购员私吃回扣，当众确认了违规追责。",
                "采购员抱着合同文件夹走进档案室，按照年份标签整齐摆上铁架。",
            ),
            (
                "钟表师拆开古钟机芯找到卡住齿轮的断针，证明了看管员并非失职。",
                "钟表师拆开古钟机芯发现看管员强行撬动发条，坐实了失职定论。",
                "看管员拿着绒布擦拭古钟玻璃门，听着均匀清脆的摆锤滴答声。",
            ),
        ],
        # 4. Early Warning -> Timely Action -> Prevented  vs  Ignored Warning -> Disaster
        "early_warning_prevent": [
            (
                "值班员提前发现油罐压力异常，迅速泄压保住了整座油库。",
                "值班员提前发现油罐压力异常，却拖延处置导致整座油库起火。",
                "值班员穿着工装巡视油库围墙，在巡检表上签下今日日期。",
            ),
            (
                "领航员及早察觉暗礁水色变化，果断转向躲开了触礁险情。",
                "领航员及早察觉暗礁水色变化，仍盲目直行最终撞上暗礁进水。",
                "领航员举起望远镜眺望海面，在海图旁记下潮汐涨落时刻。",
            ),
            (
                "侦察兵提前探明山谷伏兵动向，大军及时绕道避开了围歼。",
                "侦察兵提前探明山谷伏兵动向，主帅却置之不理导致全军中伏。",
                "侦察兵牵着战马在山谷溪边饮水，整理行囊里的干粮水壶。",
            ),
            (
                "兽医及早识破鸡群食欲减退征兆，迅速隔离保住了整个养殖场。",
                "兽医及早识破鸡群食欲减退征兆，却未及时隔离导致疫情蔓延全场。",
                "兽医提着药箱来到养殖场鸡舍，向饲养员讲解日常消毒流程。",
            ),
            (
                "调度员提前察觉支流洪峰逼近，果断错峰泄洪护住了下游城镇。",
                "调度员提前察觉支流洪峰逼近，却迟迟未开闸导致下游城镇被淹。",
                "调度员坐在水文站窗前翻看图纸，整理历年支流降雨观测表。",
            ),
            (
                "消防员及早闻到楼道焦糊气味，及时断电扑灭了初期火情。",
                "消防员及早闻到楼道焦糊气味，因误判来源延误扑救酿成大火。",
                "消防员在社区广场演示灭火器用法，耐心解答居民安全提问。",
            ),
        ],
        # 5. Over-Intervention / Shortcut Backfiring  vs  Careful Steady Approach Succeeding
        "over_intervene_backfire": [
            (
                "匠人为赶工期省去烘干工序，反而让做出的木柜开裂变形报废。",
                "匠人耐心按步骤完成烘干工序，最后做出的木柜严丝合缝十分耐用。",
                "匠人在棚里挑选纹理笔直的松木，按照图纸画下切割墨线。",
            ),
            (
                "厨师想提鲜倒入过量调味料，反而盖住食材本味让整锅汤难以下咽。",
                "厨师严格控制火候适量调味，最后熬出的清汤鲜香醇厚广受好评。",
                "厨师站在灶台边文火慢炖清汤，用勺子轻轻撇去表面浮油。",
            ),
            (
                "跑者为冲成绩天天加倍猛练，反而拉伤膝盖不得不提前退赛。",
                "跑者循序渐进科学安排训练，最后刷新纪录顺利跑完全程。",
                "跑者换上透气跑鞋在塑胶跑道热身，按配速表匀速跑完五公里。",
            ),
            (
                "织工为求快把纱线绷得过紧，反而频繁断线拖慢了整匹布的进度。",
                "织工细心调匀纱线松紧度，最后又快又好织完了整匹细布。",
                "织工坐在织布机前穿梭引线，细心检查布面花纹是否匀称平整。",
            ),
            (
                "养鱼人怕饿着鱼苗成把猛撒饲料，反而污染水质导致鱼塘缺氧翻塘。",
                "养鱼人按时定量科学投放饲料，最后水质清澈鱼群个个肥壮丰收。",
                "养鱼人划着小船巡视鱼塘水面，观察清澈塘水里游动的鱼群。",
            ),
            (
                "修表匠图省事强行拧紧发条，反而崩断游丝让怀表彻底停摆。",
                "修表匠循序轻调发条与游丝，最后让老怀表走时精准重获新生。",
                "修表匠戴着放大镜坐在灯下，用镊子小心摆正怀表内部零件。",
            ),
        ],
        # 6. Superficial Gain vs Hidden Flaw  vs  Plain Exterior with Solid Quality
        "surface_vs_hidden_flaw": [
            (
                "涂料表面光鲜亮丽，实际甲醛超标并未达到环保标准。",
                "涂料外观朴素低调，实际检验各项指标远超环保安全标准。",
                "工人刷完墙壁涂料打开门窗通风，在角落码放干净滚筒刷。",
            ),
            (
                "捷径看似少走三里，其实泥泞陡峭根本无法通行车辆。",
                "大路看似多绕两里，其实平整宽阔车辆通行格外省时安全。",
                "行人沿着山间步道慢慢前行，欣赏路边盛开的野花与松林。",
            ),
            (
                "折扣表面便宜划算，暗地却缩水材质并不值得入手。",
                "标价看似没有折扣，实则用料扎实做工考究经久耐用。",
                "顾客在商场货架前对比商品标价，挑选尺码合适的棉质外套。",
            ),
            (
                "新机外观轻薄时尚，实则散热极差并不能稳定高负荷运行。",
                "旧款机型外观厚实普通，实则散热极佳高负荷运行依然稳健。",
                "店员擦拭展柜里的电子设备屏幕，向顾客介绍基础操作按键。",
            ),
            (
                "协议条款表面公平对等，暗藏违约陷阱并未保护弱势一方。",
                "协议条款文字简洁平实，实际权责清晰充分保障双方权益。",
                "双方律师在会议室里逐页核对合同日期，确认附件盖章齐全。",
            ),
        ],
        # 7. Cooperation Solving What Single Effort Failed  vs  Division Failing
        "cooperation_success": [
            (
                "单靠一人推不动沉重石磨，邻居齐心合力终于把石磨抬进院子。",
                "几个人各自发力互不配合，折腾半天依然没把沉重石磨挪动半步。",
                "院子角落里摆着一盘青石磨盘，旁边堆着晒干的金黄玉米棒。",
            ),
            (
                "木匠独自搭不起高大屋梁，瓦匠配合搭手终于顺利封了屋顶。",
                "工匠们各干各的彼此推诿，结果屋梁歪斜迟迟无法封顶。",
                "瓦匠站在梯子上整齐码放青瓦，阳光照在崭新的木质屋檐上。",
            ),
            (
                "小船独行难闯急流险滩，几艘渔船拉纤协作终于平安渡过峡谷。",
                "几艘渔船争抢航道互不相让，结果挤在险滩动弹不得被迫返航。",
                "几艘木制渔船停泊在平缓港湾，渔民坐在船头修补尼龙渔网。",
            ),
            (
                "单台水车抽不干深坑积水，全村接力架起三台水车迅速排清涝水。",
                "各户只顾自扫门前互不连通，结果深坑积水越涨越高淹了低洼田。",
                "溪边木水车随着水流缓缓转动，清凉溪水顺着竹槽流进稻田。",
            ),
            (
                "一人抄录厚重典籍进度极慢，书院学子分工校抄半月便整理完毕。",
                "学子们各抄各的没有统一体例，结果错漏百出不得不全部重抄。",
                "书院书架上整齐排列着线装古籍，学子们在窗前静静临摹字帖。",
            ),
        ],
        # 8. Single Bottleneck Stalling Whole Flow  vs  Clearing Bottleneck Restoring Flow
        "bottleneck_stall": [
            (
                "收费站只有一条通道开放，最终造成整条高速排起数公里长龙。",
                "收费站迅速加开全部备用通道，最终整条高速车流恢复畅通无阻。",
                "收费员微笑点头示意放行，车辆按序平稳驶过收费亭。",
            ),
            (
                "厨房仅剩一只灶眼能点火，最终导致大堂十几桌客人迟迟等不到菜。",
                "厨房连夜修好全部备用灶眼，最终大堂十几桌菜品准时上齐。",
                "服务员端着瓷盘穿梭在餐桌之间，礼貌询问客人茶水是否续杯。",
            ),
            (
                "装订机突然卡纸停机，最后使得全部印好的画册堆在车间出不去。",
                "维修工迅速清出卡纸恢复装订机，最后全部画册顺利按期出库。",
                "工人在印刷车间核对画册色卡，把刚裁切好的封面叠放整齐。",
            ),
            (
                "抽血窗口只安排一人值守，最终导致候诊大厅挤满焦急等待的病人。",
                "诊所增派三名护士开启全部窗口，最终候诊大厅秩序井然迅速清空。",
                "护士在候诊大厅整理叫号屏，提醒病人按照顺序安静就座。",
            ),
            (
                "分拣中心扫码仪频繁失灵，最后导致数千件包裹滞留在传送带前。",
                "技术人员及时更换高速扫码仪，最后数千件包裹当天全部发运完毕。",
                "快递员把包裹按区域搬上货架，仔细核对每张运单上的条码。",
            ),
        ],
        # 9. Mutual Concession Reaching Peace  vs  Stubbornness Deepening Deadlock
        "mutual_concession_peace": [
            (
                "两户邻居各自退让半尺地界，多年争执不休的宅基纠纷彻底平息。",
                "两户邻居寸步不让互相指责，原本微小的地界分歧演变成长期官司。",
                "两户邻居在宅基地旁栽下枣树，傍晚坐在门槛边聊起家常。",
            ),
            (
                "茶商主动降低三成运费而货主延长交期，双方顺利签下长期供货协议。",
                "茶商坚持涨价而货主死守原价，谈判彻底破裂双方中止全部合作。",
                "茶商与货主在茶室品尝新茶，翻看今年各省茶园的采摘记录。",
            ),
            (
                "乐队主唱放宽编曲限制且鼓手调整节奏，整支团队重归默契录完专辑。",
                "主唱和鼓手各执己见互不妥协，排练不欢而散整支乐队宣布解散。",
                "主唱和鼓手在录音棚调试话筒，检查琴弦音准与耳机监听音量。",
            ),
            (
                "摊主同意让利两元而顾客多买两斤，原本僵持的交易立刻皆大欢喜。",
                "摊主死不松口而顾客转身就走，原本快谈妥的买卖最终彻底黄了。",
                "摊主在菜市场摆好新鲜番茄，顾客提着竹篮挑选饱满红润的果实。",
            ),
            (
                "甲方放宽验收周期且乙方增派人手，停滞半月的装修工程顺利重启。",
                "甲方拒绝延期且乙方撤走工人，停滞的装修工程陷入无限期烂尾。",
                "工人在客厅墙面拉起水平线，认真测量瓷砖缝隙与踢脚线尺寸。",
            ),
        ],
        # 10. Treating Symptom Instead of Root Cause  vs  Fixing Root Cause Permanently
        "misdiagnosis_worsen": [
            (
                "木船漏水却只顾往外舀水不堵裂缝，忙活半天船舱照样越灌越满。",
                "船工潜下船底彻底封堵木板裂缝，舀干积水后船舱再也没有进水。",
                "老船工坐在船舱里整理木桨，把防水桐油均匀刷在木板上。",
            ),
            (
                "屋里潮湿发霉却只靠反复粉刷白墙，未修暗管结果墙皮再次脱落。",
                "维修工凿开墙面换掉渗水暗管，重新粉刷后墙面多年保持干爽洁白。",
                "油漆工调好乳胶漆拎起滚筒，沿着墙角细致涂刷洁白涂层。",
            ),
            (
                "池塘藻类疯长却只靠人工打捞浮藻，不截断污水没三天又绿成一片。",
                "环保队先截断上游排污口再清淤，池塘水质彻底恢复清澈见底。",
                "清洁员划着小舟穿过荷花池，把飘落的枯叶收进船头的竹篓里。",
            ),
            (
                "员工士气低落却只靠严厉罚款施压，不改过重排班导致辞职翻倍。",
                "主管取消过度罚款并合理调整排班，团队士气回升离职率大幅下降。",
                "主管在会议室宣读下月值班表，提醒大家按时提交季度工作总结。",
            ),
            (
                "庄稼发黄却盲目狂撒化肥不查虫害，根部被啃空越施肥越枯萎。",
                "农技员查出地下虫害对症除虫，几天后枯黄的庄稼便重新返青。",
                "村民背着竹篓走过田埂小路，查看灌溉水渠里的水位与流速。",
            ),
        ],
        # 11. Diverting All Resources to One Side Starving the Other  vs  Balanced Allocation
        "resource_diversion_neglect": [
            (
                "剧组把九成经费全砸在华丽布景上，导致剧本粗制滥造口碑惨淡。",
                "剧组把经费合理分给剧本与布景，上映后剧情扎实画面精美大获成功。",
                "美术师在摄影棚搭建古风庭院布景，认真核对灯笼雕花与门窗配色。",
            ),
            (
                "城守抽调全部精锐奔赴东门迎敌，致使西门空虚被敌军趁夜突破。",
                "城守在东西两门均衡留守精锐，敌军夜袭西门遭到迎头痛击落荒而逃。",
                "守城士兵列队走上青砖城墙，轮班擦拭长矛并检查箭楼火把。",
            ),
            (
                "农户把全部井水引去浇灌南坡果树，致使北坡麦田干裂大幅减收。",
                "农户轮流分时灌溉南坡果树与北坡麦田，秋收时果园麦地双双丰产。",
                "农户清晨打开水泵检查胶管，沿着山坡石阶察看树冠枝叶长势。",
            ),
            (
                "车厂把全部芯片优先装进新款旗舰车，导致主力畅销车型停产丢单。",
                "车厂按销量比例均衡分配芯片产能，新款与主力车型均顺利交付。",
                "工人在装配车间核对车身编号，逐项测试车灯仪表与门锁开关。",
            ),
            (
                "报社抽走调查记者全去写娱乐花边，结果深度专栏滑坡读者流失。",
                "报社保持深度调查与轻阅读双线并重，报纸口碑与订阅量稳步攀升。",
                "记者坐在办公桌前翻看旧报纸，把本周采访提纲工整抄进笔记本。",
            ),
        ],
        # 12. Gradual Small Neglect -> Sudden Collapse  vs  Routine Small Maintenance -> Lasting Safety
        "gradual_erosion_collapse": [
            (
                "屋檐瓦片长年渗水无人修补，日积月累泡烂主梁终于在一夜暴雨中塌顶。",
                "房主每年入秋坚持检查更换裂瓦，经历数场大暴雨屋顶主梁依然稳固。",
                "木匠搬来竹梯靠在屋檐边，逐片擦净青瓦上的苔藓与落叶。",
            ),
            (
                "账目每天少记几笔零星开销，半年滚雪球般累积出巨大亏空震惊全行。",
                "会计坚持每日结清每一笔零星开销，年终盘点账实相符分毫不差。",
                "会计坐在书桌前拨动算盘，按月份把票据装订进牛皮纸档案袋。",
            ),
            (
                "麻绳天天在石棱上轻微磨损无人更换，最终吊起重物时骤然崩断。",
                "石匠每次开工前检查磨损麻绳并及时垫护，整年吊装作业零事故。",
                "石匠把麻绳盘成圆圈挂在墙钩，拿起凿子轻轻修整石块边缘。",
            ),
            (
                "鱼缸滤棉数月不洗悄悄滋生杂质，水质慢慢恶化直到整缸锦鲤翻白。",
                "主人坚持每周清洗更换鱼缸滤棉，清水长年透亮整缸锦鲤鲜活健壮。",
                "主人站在鱼缸前撒下一小撮鱼食，观赏色彩斑斓的锦鲤游来游去。",
            ),
            (
                "草坪边缘杂草起初只冒出几株，放任不管两个夏天竟蔓延吞没花坛。",
                "园丁每逢周末及时拔除零星杂草，整个花坛四季繁花盛开整洁美观。",
                "园丁推着修剪机沿花坛慢行，空气中弥漫着青草泥土的清香。",
            ),
        ],
    }

    # Restore uniform 3-chunk automatic multi-noun surface traps alongside counterfactual flips
    # so `BridgeQK64` learns BOTH outcome-polarity sensitivity AND shared-noun suppression!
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
    target_per_arch = 360
    arch_names = list(archetypes.keys())

    for arch_name, items in archetypes.items():
        clean_items = [
            (pos, flip, neut)
            for (pos, flip, neut) in items
            if is_safe(pos, char2id) and is_safe(flip, char2id) and is_safe(neut, char2id)
        ]
        n = len(clean_items)
        assert n >= 4, f"Archetype {arch_name} has too few safe items: {n}"
        arch_triplets: List[Dict] = []
        for i in range(n):
            anc, flip_i, neut_i = clean_items[i]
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
                pos_j, flip_j, _ = clean_items[j]
                # 1. Minimal-intervention SAME-SETUP + SAME-CONNECTIVE outcome-flipped counterfactual!
                arch_triplets.append({
                    "archetype": arch_name,
                    "neg_kind": "flip_same_setup",
                    "anchor": anc,
                    "pos_iso": pos_j,
                    "neg_trap": flip_i,
                })
                # 2. Cross-domain SAME-CONNECTIVE outcome-flipped counterfactual!
                arch_triplets.append({
                    "archetype": arch_name,
                    "neg_kind": "flip_cross_domain",
                    "anchor": anc,
                    "pos_iso": pos_j,
                    "neg_trap": flip_j,
                })
                # 3. Cross-archetype confusion hard negative
                other_arch = rng.choice([k for k in arch_names if k != arch_name])
                other_pos = rng.choice(archetypes[other_arch])[0]
                if is_safe(other_pos, char2id):
                    arch_triplets.append({
                        "archetype": arch_name,
                        "neg_kind": "cross_arch",
                        "anchor": anc,
                        "pos_iso": pos_j,
                        "neg_trap": other_pos,
                    })
                # 4. Natural same-domain neutral descriptive trap
                arch_triplets.append({
                    "archetype": arch_name,
                    "neg_kind": "neutral",
                    "anchor": anc,
                    "pos_iso": pos_j,
                    "neg_trap": neut_i,
                })
                # 5. Automatic 3-chunk shared-noun surface trap (suppresses shared-noun bias on Mirror 4!)
                if auto_traps:
                    arch_triplets.append({
                        "archetype": arch_name,
                        "neg_kind": "neutral",
                        "anchor": anc,
                        "pos_iso": pos_j,
                        "neg_trap": rng.choice(auto_traps),
                    })

        rng.shuffle(arch_triplets)
        if len(arch_triplets) >= target_per_arch:
            triplets.extend(arch_triplets[:target_per_arch])
        else:
            for k in range(target_per_arch):
                triplets.append(arch_triplets[k % len(arch_triplets)])

    rng.shuffle(triplets)
    return triplets


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/implicit_reasoning_corpus_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    real_spans, rare_compounds = mine_clean_spans(root, char2id)
    causal_rows = build_implicit_causal_corpus(real_spans, rare_compounds, char2id)
    analogy_rows = build_implicit_analogy_triplets(char2id)

    # Hard verification: ZERO leak of ANY 5-Mirror OR audit_memorization_vs_reasoning word!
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

    n_flip_same = sum(1 for r in analogy_rows if r["neg_kind"] == "flip_same_setup")
    n_flip_cross = sum(1 for r in analogy_rows if r["neg_kind"] == "flip_cross_domain")
    n_cross = sum(1 for r in analogy_rows if r["neg_kind"] == "cross_arch")
    n_neut = sum(1 for r in analogy_rows if r["neg_kind"] == "neutral")
    print(
        f"[Counterfactual Implicit Reasoning Corpus v2 Ready in {time.time()-t0:.1f}s] "
        f"0% Exam/Audit leak, 0 OOV (<= {len(char2id)} chars)!\n"
        f"  · implicit_causal_pairs.jsonl   : {len(causal_rows)} rows "
        f"(causal={sum(1 for r in causal_rows if r['kind']=='causal')}, bg={sum(1 for r in causal_rows if r['kind']=='bg')})\n"
        f"  · implicit_analogy_triplets.jsonl: {len(analogy_rows)} triplets across 12 archetypes "
        f"(flip_same={n_flip_same}, flip_cross={n_flip_cross}, cross_arch={n_cross}, neutral={n_neut})"
    )


if __name__ == "__main__":
    main()
