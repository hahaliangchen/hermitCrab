#!/usr/bin/env python3
"""
HermitCrab V2 · Zero-Leakage Reasoning Corpus v3 (Additive, Never Overwrites v2!)
==================================================================================
Produces three strictly isolated, 0%-leakage, 0-OOV datasets under
`checkpoints/implicit_reasoning_corpus_v3/`:
  1. `implicit_causal_pairs.jsonl` (~10,000 rows):
     Reuses clean causal/reversed/necessary/hard-negative distributions + adds diverse
     temporal-causal and comma-conditional forms so `BridgeQK64` handles natural phrasing.
  2. `implicit_qdir_pairs.jsonl` (~4,800 rows):
     NEW! Cleanly decouples QUESTION VERIFICATION DIRECTION (`keep: c0⇒c1` vs `flip: c1⇒c0`)
     from declarative causal-edge direction — eliminating ALL hardcoded Chinese keyword lists
     in `v2/mod.rs` while fixing `1c` (`出现B一定是A吗?` -> keep!) and `1A-倒装2`
     (`引发B的原因一定是A吗?` -> keep!), alongside `B是因为A吗?` (-> flip!) and `只有A才会B吗?` (-> flip!).
  3. `implicit_analogy_triplets.jsonl` (~7,200 rows):
     More than DOUBLES unique zero-leakage anchors by adding brand-new everyday/craft/nature
     counterfactual pairs across all 12 archetypes (zero overlap with 5-Mirror, 4B, Shiji,
     Conversation Exam, or `audit_memorization_vs_reasoning.rs`).
"""

import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

from build_implicit_reasoning_corpus import (
    EXAM_FORBID_WORDS,
    build_implicit_causal_corpus,
    is_safe,
    mine_clean_spans,
)
from build_phase1_chinese_corpus import load_hcb5_char2id


def build_qdir_pairs(
    real_spans: List[str],
    rare_compounds: List[str],
    char2id: Dict[str, int],
    seed: int = 20261224,
) -> List[Dict]:
    """
    Build balanced question verification direction pairs:
      - `label = "keep"` (verify `first_concept => second_concept`)
      - `label = "flip"` (verify `second_concept => first_concept`)
    Zero test-entity overlap!
    """
    rng = random.Random(seed)
    # `c0` is ALWAYS the concept appearing FIRST (left), `c1` appears SECOND (right).
    keep_tpls = [
        # Forward direct questions (c0 -> c1)
        "{c0}会导致{c1}吗？",
        "{c0}会引发{c1}吗？",
        "{c0}会造成{c1}吗？",
        "{c0}会引起{c1}吗？",
        "如果{c0}，就会出现{c1}吗？",
        "只要{c0}，就一定会出现{c1}吗？",
        "一旦发生{c0}，必然导致{c1}吗？",
        "有了{c0}就必然伴随{c1}吗？",
        "没有{c0}说明没有{c1}吗？",
        "没有{c0}就一定不会{c1}吗？",
        # Double-negation / joint-consistency / modal-scope questions (verify `c0 => c1` => KEEP!)
        "既不是没有{c0}，也并非没有{c1}成立吗？",
        "既非没有{c0}，亦非没有{c1}吗？",
        "并不是没有{c0}，也没有排除{c1}吗？",
        "既有{c0}又没有{c1}成立吗？",
        "如果{c0}没发生，{c1}未必不发生吗？",
        "哪怕{c0}未发生，{c1}不一定不出现吗？",
        # Affirming-consequent / uniqueness questions (`c0` is EFFECT, `c1` is CAUSE; asks `c0 => c1` => KEEP!)
        "出现{c0}一定是{c1}吗？",
        "出现{c0}就一定是{c1}吗？",
        "{c0}一定是{c1}导致的吗？",
        "{c0}一定是{c1}引起的吗？",
        "{c0}一定是{c1}造成的吗？",
        "引发{c0}的原因一定是{c1}吗？",
        "导致{c0}的原因一定是{c1}吗？",
        "造成{c0}的唯一原因就是{c1}吗？",
        "引起{c0}的必然是{c1}吗？",
        "看到{c0}就能断定发生了{c1}吗？",
        "只要见到{c0}，就说明一定是{c1}吗？",
        "发生{c0}难道一定是{c1}吗？",
    ]
    flip_tpls = [
        # Passive/reversed causal attribution (`c0` is EFFECT, `c1` is CAUSE; asks `c1 => c0` => FLIP!)
        "{c0}是因为{c1}吗？",
        "{c0}是不是因为{c1}？",
        "{c0}源于{c1}吗？",
        "{c0}源自{c1}吗？",
        "{c0}来源于{c1}吗？",
        "{c0}是由{c1}引起的吗？",
        "{c0}是由{c1}导致的吗？",
        "{c0}是由{c1}造成的吗？",
        "之所以出现{c0}，是因为{c1}吗？",
        "{c0}的起因在于{c1}吗？",
        "发生{c0}是因为出现了{c1}吗？",
        # Necessary-condition question (`c0` is necessary cond, `c1` is effect; asks `c1 => c0` => FLIP!)
        "只有{c0}才会导致{c1}吗？",
        "只有{c0}才会引发{c1}吗？",
        "只有{c0}才能出现{c1}吗？",
        "只有发生{c0}，{c1}才会跟着发生吗？",
        "唯有{c0}，才会引起{c1}吗？",
        "除非有{c0}，否则不会出现{c1}吗？",
        "必须有{c0}才能产生{c1}吗？",
    ]

    def pick_pair(use_rare: bool) -> Tuple[str, str]:
        pool = rare_compounds if use_rare else real_spans
        a = pool[rng.randrange(len(pool))]
        b = pool[rng.randrange(len(pool))]
        while b == a or a in b or b in a:
            b = pool[rng.randrange(len(pool))]
        return a, b

    rows: List[Dict] = []
    for idx in range(2400):
        c0, c1 = pick_pair(use_rare=(idx % 10 < 4))
        tpl = keep_tpls[idx % len(keep_tpls)]
        txt = tpl.format(c0=c0, c1=c1)
        if is_safe(txt, char2id):
            rows.append({"label": "keep", "text": txt, "c0": c0, "c1": c1})
    for idx in range(2400):
        c0, c1 = pick_pair(use_rare=(idx % 10 < 4))
        tpl = flip_tpls[idx % len(flip_tpls)]
        txt = tpl.format(c0=c0, c1=c1)
        if is_safe(txt, char2id):
            rows.append({"label": "flip", "text": txt, "c0": c0, "c1": c1})
    rng.shuffle(rows)
    return rows


def build_extra_analogy_anchors(char2id: Dict[str, int], seed: int = 20261225) -> List[Dict]:
    """
    Merge existing v2 analogy anchors (loaded read-only from v2 builder) with ~60 brand-new
    completely distinct everyday/craft/nature counterfactual pairs (zero leakage!).
    """
    rng = random.Random(seed)
    extra: Dict[str, List[Tuple[str, str, str]]] = {
        "trust_abuse_betray": [
            (
                "绣娘把祖传丝线配色交由学徒保管，学徒学精后竟偷偷卖给隔壁绣坊。",
                "绣娘把祖传丝线配色交由学徒保管，学徒学精后竟替绣坊接回大批订单。",
                "学徒清晨坐在绷架旁整理丝线，按色系把绣花针插进软布针插。",
            ),
            (
                "驿站站长把加急密信托付骑手送达，骑手中途竟拆封泄露给外人。",
                "驿站站长把加急密信托付骑手送达，骑手连夜兼程准时交到收件人手中。",
                "骑手在马厩里喂完枣红马，认真检查马鞍皮带与皮囊搭扣。",
            ),
            (
                "酒坊东家委任酿师执掌老窖曲方，酿师独当一面后竟私自带方出走。",
                "酒坊东家委任酿师执掌老窖曲方，酿师独当一面后竟帮东家窖出佳酿。",
                "酿师沿着酒坛通道轻敲坛沿，记录室内温度与湿度计读数。",
            ),
            (
                "船坞工头把新式榫卯图纸交给木匠，木匠熟记后竟转手抄卖同行。",
                "船坞工头把新式榫卯图纸交给木匠，木匠熟记后竟带领全队提前完工。",
                "木匠在工作台前展开图纸，用墨斗弹好直线并摆放刨子。",
            ),
            (
                "书院山长将珍本碑帖交由司书看护，司书趁夜竟拓印偷换真迹逃逸。",
                "书院山长将珍本碑帖交由司书看护，司书昼夜防潮妥善保存了真迹。",
                "司书轻轻拂去木匣上的浮尘，在登记册上记下碑帖页数。",
            ),
            (
                "诊所老医把配药密方放心授给帮手，帮手掌握火候后竟挖走老主顾。",
                "诊所老医把配药密方放心授给帮手，帮手掌握火候后竟留店悉心照料病患。",
                "帮手站在百子柜前抓配干料，逐一核对每包纸袋上的用量。",
            ),
        ],
        "cascade_breakdown": [
            (
                "窑炉烟道积灰过多导致抽风受阻，最终引起炉温骤升烧裂整窑瓷器。",
                "窑炉烟道积灰过多导致抽风受阻，最终窑工及时清灰保住了整窑瓷器。",
                "窑工清晨在炉前码好坯体，查看烟囱周围是否有松动砖块。",
            ),
            (
                "电缆护套龟裂渗进雨水引发短路，最后造成整栋写字楼照明瘫痪。",
                "电缆护套龟裂渗进雨水引发短路，最后电工连夜更换护套恢复了供电。",
                "电工沿着地下管廊巡查电缆支架，逐段标注每条线路的编号。",
            ),
            (
                "粮袋底角受潮发霉引发虫害蔓延，最终导致整排仓库糙米报废。",
                "粮袋底角受潮发霉引发虫害蔓延，最终保管员及时晾晒保住了糙米。",
                "保管员推着木板车巡视粮垛，在墙角放上新的防潮生石灰包。",
            ),
            (
                "水渠闸板铁栓锈蚀引发渗漏扩大，最后冲垮护坡淹没下游菜地。",
                "水渠闸板铁栓锈蚀引发渗漏扩大，最后巡渠员迅速换栓稳住了护坡。",
                "巡渠员背着工具包沿着石阶下到渠边，记录今日水位刻度。",
            ),
            (
                "烘箱温控探头松脱导致持续加热，最终烤焦了整批待发面包。",
                "烘箱温控探头松脱导致持续加热，最终师傅提前断电救下了面包。",
                "师傅戴着厚手套把面团放上烤盘，顺手核对墙上挂钟时刻。",
            ),
        ],
        "evidence_exonerate": [
            (
                "班主任查验走廊录像发现打翻颜料另有其人，当面还了小陈清白。",
                "班主任查验走廊录像确认打翻颜料正是小陈，当面记下了违纪通报。",
                "小陈在美术教室里收拾画笔，把用剩的颜料管盖拧紧收好。",
            ),
            (
                "调度员调出通话录音证实误点源于信号故障，立即撤销了对车长的扣薪。",
                "调度员调出通话录音确认车长擅自提前发车，维持了扣薪处分。",
                "车长站在站台边缘核对发车表，整理好制服领口与胸牌。",
            ),
            (
                "质监员复检原料批次证实色差源自染料厂家，彻底免除了染坊的赔偿。",
                "质监员复检原料批次发现染坊私换低质染料，正式判令全额赔偿。",
                "染坊工人把晒干的棉布叠放整齐，按照批次贴上颜色样本卡。",
            ),
            (
                "财务主管核对银行回单查明漏账实为系统延迟，立即澄清了对出纳的怀疑。",
                "财务主管核对银行回单确认出纳私自挪用公款，立刻启动了追偿程序。",
                "出纳坐在办公桌前清点票据，把印章放回上锁的蓝色铁盒。",
            ),
            (
                "园长翻看接送签收册证实孩子由舅舅接走，解除了对门卫的失职指责。",
                "园长翻看接送签收册确认门卫未核验身份放人，正式予以记过处分。",
                "门卫站在校门岗亭前整理登记簿，微笑着向入园家长打招呼。",
            ),
        ],
        "early_warning_prevent": [
            (
                "护林员巡山嗅到淡淡焦味及时上报，扑灭火星避免了一场山林大火。",
                "护林员巡山嗅到淡淡焦味却懒得上报，火苗复燃吞没了半片松林。",
                "护林员挎着水壶走过山间石径，顺手记下今日林区风力大小。",
            ),
            (
                "船工听见木桨传来轻响立刻停船检查，补好裂缝避开了半途沉船。",
                "船工听见木桨传来轻响仍继续强划，木板断裂导致渡船进水倾覆。",
                "船工清晨擦净渡船坐板，把救生圈稳稳挂在两侧船舷木钉上。",
            ),
            (
                "护士发现输液瓶标签色泽有异马上暂停，核对换瓶杜绝了用药事故。",
                "护士发现输液瓶标签色泽有异仍照常挂上，结果引发患者不良反应。",
                "护士推着治疗车走过病房走廊，按床号整齐摆好一次性棉签。",
            ),
            (
                "工长在浇筑前发现模板支撑略斜马上加固，稳稳保住了整堵挡墙。",
                "工长在浇筑前发现模板支撑略斜仍赶工浇筑，最终模板爆裂墙体坍塌。",
                "工长戴着安全帽巡视工地围挡，核对当日运到的钢筋与水泥数量。",
            ),
        ],
        "over_intervene_backfire": [
            (
                "新手陶工嫌坯体干得慢猛用烈火烘烤，反而逼出裂缝毁掉了整只陶壶。",
                "老陶工把坯体放在阴凉处慢慢阴干，出窑后陶壶光洁温润无一道裂纹。",
                "陶工坐在拉坯机前轻蘸清水，稳稳把湿润陶泥塑成圆润壶腹。",
            ),
            (
                "家长为提成绩让孩子熬夜连刷五套卷子，反而精力耗尽考场频频失误。",
                "家长帮孩子按时作息并精做薄弱题，考场上沉稳发挥成绩稳步提升。",
                "孩子坐在书桌前削好铅笔，把明天要用的课本装进帆布书包。",
            ),
            (
                "厨子怕汤不够咸连续猛加食盐，反而齁苦难咽只得倒掉一整锅高汤。",
                "厨子分次少量试味慢慢调整盐分，出锅时高汤鲜美醇厚备受夸赞。",
                "厨子站在灶台前整理汤勺碗碟，把切好的葱花装入白瓷小盘。",
            ),
        ],
        "misdiagnosis_worsen": [
            (
                "车行只顾不停给漏气轮胎打气却不补钉孔，没开两里地又瘪在路边。",
                "车行先拔出钉子补牢内胎再充气，整趟长途行驶下来胎压始终稳定。",
                "修车工蹲在院子里擦净工具箱，把不同规格的扳手按顺序排开。",
            ),
            (
                "住户只拿白漆反复涂盖墙面水渍却不修暗管，半月后漆皮又鼓包剥落。",
                "住户先刨开墙砖修好渗水暗管再粉刷，整面墙皮长年平整干爽。",
                "瓦工沿着阳台墙壁检查插座位置，把剩余涂料桶盖严放在角落。",
            ),
            (
                "书店只靠不停打折清仓却不优化选书品类，亏本卖书后客流依旧冷清。",
                "书店走访读者调整书架选品并配设阅读角，三个月后店里座无虚席。",
                "店员清晨把新书拆封上架，轻轻擦净落地玻璃窗上的手印。",
            ),
        ],
        "mutual_concession_peace": [
            (
                "邻里两户协商把围墙各自内退半尺，原本争吵不休的巷道立刻宽敞通畅。",
                "邻里两户争抢半尺地界互不相让，最终堵死巷道谁也没法推车通行。",
                "邻居清晨坐在院门石阶上喝茶，看着阳光慢慢洒满整条青石小巷。",
            ),
            (
                "供货方同意分批交货而买方预付三成定金，双方握手言和顺利重启合作。",
                "供货方坚持全款先付而买方拒绝垫资，洽谈彻底破裂双方各自丢失机会。",
                "两位业务员坐在会议室整理合同附件，在白板旁核对全年交付月份。",
            ),
        ],
        "resource_diversion_neglect": [
            (
                "工厂把全部电工抽去调试新流水线，致使老车间跳闸停机无人抢修。",
                "工厂留足值班电工照看老车间并分批调试新线，新老产能双双稳定运转。",
                "电工背着绝缘工具包穿行车间过道，把巡检卡片插回墙面塑料槽。",
            ),
            (
                "剧组把全部经费砸进宏大布景搭建，导致后期剪辑潦草口碑一路走低。",
                "剧组合理分配布景与后期预算，成片画面与节奏协调赢得观众好评。",
                "场务人员在摄影棚边卷收电缆，按场次清单核对道具木箱数量。",
            ),
        ],
        "gradual_erosion_collapse": [
            (
                "铁门合页长期缺油生锈无人理会，日复一日卡死变形最终整扇门脱落。",
                "门卫每季给铁门合页滴几滴机油，使用多年开关依然顺滑轻便。",
                "门卫拿着抹布擦拭铁门把手，顺手把门口散落的枯叶扫到一边。",
            ),
            (
                "书柜层板微微下垂却一直叠加厚书，几年后板材疲劳一夜咔嚓折断。",
                "主人及时减重并加装中间支撑条，整排书柜载满藏书依然平直牢靠。",
                "主人站在书柜前分类整理杂志，把常翻的工具书移到顺手中层。",
            ),
        ],
    }

    # Load v2 analogy triplets? Better: call v2 builder's clean anchors indirectly by reading
    # existing v2 file's unique `(arch, anchor, pos, flip, neut)` tuples — zero duplication!
    root = Path(__file__).resolve().parent.parent
    v2_ana = root / "checkpoints/implicit_reasoning_corpus_v2/implicit_analogy_triplets.jsonl"
    arch_to_items: Dict[str, List[Tuple[str, str, str]]] = {k: list(v) for k, v in extra.items()}
    # Recover unique (pos, flip, neut) pairs per archetype from v2
    by_arch_pos: Dict[str, Dict[str, Dict[str, str]]] = {}
    with v2_ana.open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            ar = r["archetype"]
            anc = r["anchor"]
            nk = r.get("neg_kind", "")
            d = by_arch_pos.setdefault(ar, {}).setdefault(anc, {})
            if nk == "flip_same_setup":
                d["flip"] = r["neg_trap"]
            elif nk == "neutral" and "按惯例巡视" not in r["neg_trap"] and "轻声交流" not in r["neg_trap"] and "清晨阳光照在" not in r["neg_trap"] and "在旁边整理" not in r["neg_trap"]:
                d["neut"] = r["neg_trap"]

    for ar, anc_map in by_arch_pos.items():
        dst = arch_to_items.setdefault(ar, [])
        seen_pos = {x[0] for x in dst}
        for anc, info in anc_map.items():
            if anc in seen_pos:
                continue
            if "flip" in info and "neut" in info:
                dst.append((anc, info["flip"], info["neut"]))
                seen_pos.add(anc)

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
    arch_names = list(arch_to_items.keys())
    target_per_arch = 600
    total_unique = 0

    for ar, items in arch_to_items.items():
        clean = [(p, fl, nt) for (p, fl, nt) in items if is_safe(p, char2id) and is_safe(fl, char2id) and is_safe(nt, char2id)]
        n = len(clean)
        total_unique += n
        ar_tr: List[Dict] = []
        for i in range(n):
            anc, flip_i, neut_i = clean[i]
            chunks = extract_three_chunks(anc)
            auto_traps = []
            if len(chunks) >= 3:
                for tpl in hard_neutral_templates:
                    n1, n2, n3 = rng.sample(chunks, 3)
                    cand = tpl.format(n1=n1, n2=n2, n3=n3)
                    if is_safe(cand, char2id):
                        auto_traps.append(cand)
            for j in range(n):
                if i == j:
                    continue
                pos_j, flip_j, _ = clean[j]
                ar_tr.append({"archetype": ar, "neg_kind": "flip_same_setup", "anchor": anc, "pos_iso": pos_j, "neg_trap": flip_i})
                ar_tr.append({"archetype": ar, "neg_kind": "flip_cross_domain", "anchor": anc, "pos_iso": pos_j, "neg_trap": flip_j})
                other_ar = rng.choice([k for k in arch_names if k != ar])
                other_pos = rng.choice(arch_to_items[other_ar])[0]
                if is_safe(other_pos, char2id):
                    ar_tr.append({"archetype": ar, "neg_kind": "cross_arch", "anchor": anc, "pos_iso": pos_j, "neg_trap": other_pos})
                ar_tr.append({"archetype": ar, "neg_kind": "neutral", "anchor": anc, "pos_iso": pos_j, "neg_trap": neut_i})
                if auto_traps:
                    ar_tr.append({"archetype": ar, "neg_kind": "neutral", "anchor": anc, "pos_iso": pos_j, "neg_trap": rng.choice(auto_traps)})
        rng.shuffle(ar_tr)
        if len(ar_tr) >= target_per_arch:
            triplets.extend(ar_tr[:target_per_arch])
        else:
            for k in range(target_per_arch):
                triplets.append(ar_tr[k % len(ar_tr)])

    rng.shuffle(triplets)
    print(f"  Total unique analogy anchors (v2+extra): {total_unique} across {len(arch_names)} archetypes")
    return triplets


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/implicit_reasoning_corpus_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    real_spans, rare_compounds = mine_clean_spans(root, char2id, seed=20261225)
    causal_rows = build_implicit_causal_corpus(real_spans, rare_compounds, char2id, seed=20261225)
    # Add clean diverse temporal-conditional causal rows (`先有A，接着才有了B` -> A->B)
    rng = random.Random(20261225)
    extra_causal_tpls = [
        ("先有{a}，接着才有了{b}", True),
        ("先出现{a}，然后才引发了{b}", True),
        ("只有{a}之后，{b}才随之出现", False),
        ("如果没有{a}，就不会出现{b}", False),
        ("如果发生了{a}，{b}便随之产生", True),
        ("{b}完全源于{a}", True),
        ("{b}正是因为{a}", True),
    ]
    for i in range(700):
        pool = rare_compounds if (i % 10 < 4) else real_spans
        a = pool[rng.randrange(len(pool))]
        b = pool[rng.randrange(len(pool))]
        while b == a or a in b or b in a:
            b = pool[rng.randrange(len(pool))]
        tpl, fwd = extra_causal_tpls[i % len(extra_causal_tpls)]
        txt = tpl.format(a=a, b=b)
        if is_safe(txt, char2id):
            causal_rows.append({"kind": "causal", "text": txt, "src": a if fwd else b, "dst": b if fwd else a})
    rng.shuffle(causal_rows)

    qdir_rows = build_qdir_pairs(real_spans, rare_compounds, char2id, seed=20261225)
    analogy_rows = build_extra_analogy_anchors(char2id, seed=20261225)

    # Strict 0-leak audit across ALL three files!
    for r in causal_rows:
        assert is_safe(r["text"], char2id), f"Leak in causal: {r}"
    for r in qdir_rows:
        assert is_safe(r["text"], char2id), f"Leak in qdir: {r}"
    for r in analogy_rows:
        for k in ("anchor", "pos_iso", "neg_trap"):
            assert is_safe(r[k], char2id), f"Leak in analogy: {r}"

    for name, data in [
        ("implicit_causal_pairs.jsonl", causal_rows),
        ("implicit_qdir_pairs.jsonl", qdir_rows),
        ("implicit_analogy_triplets.jsonl", analogy_rows),
    ]:
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Reasoning Corpus v3 Ready in {time.time()-t0:.1f}s] 0% leak ({len(EXAM_FORBID_WORDS)} banned words), 0 OOV!\n"
        f"  · implicit_causal_pairs.jsonl    : {len(causal_rows)}\n"
        f"  · implicit_qdir_pairs.jsonl      : {len(qdir_rows)} "
        f"(keep={sum(1 for r in qdir_rows if r['label']=='keep')}, flip={sum(1 for r in qdir_rows if r['label']=='flip')})\n"
        f"  · implicit_analogy_triplets.jsonl: {len(analogy_rows)}"
    )


if __name__ == "__main__":
    main()
