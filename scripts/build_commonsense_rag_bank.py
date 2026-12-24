#!/usr/bin/env python3
r"""
HermitCrab Option A · Clean Native Chinese Commonsense & Science RAG Knowledge Bank Builder
===========================================================================================
Builds a crisp, zero-noise, high-signal Chinese everyday commonsense & elementary-science knowledge
bank (`checkpoints/commonsense_rag/commonsense_bank.jsonl`) strictly inside the HCB5 `8,495`-char
vocabulary (`0 OOV`), ready to pre-encode into a millisecond cold-load `.hrag` binary index for
Chinese Hippocampus #1 (0-bit frozen weights, zero weight mutation!).

Sources (all 100% native Chinese, strictly cleaned):
1. Authoritative Everyday Science, Nature, Life, Geography, History & Health Commonsense (~120 core entries)
2. 12 Volumes of People's Education Press Elementary Science Textbooks (`data/china_textbook/sci_g1_1..g6_2.txt`)
3. Clean factual entries from `data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl`
4. Clean concise encyclopedia lead facts from `data/chinese_open/massive_scale/wikipedia_cn.json`
"""

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Set

from build_phase1_chinese_corpus import load_hcb5_char2id

# Authoritative everyday science, nature, life, geography, history & safety core facts
CORE_COMMONSENSE = [
    # Physics, Light, Sound, Heat, Electricity, Matter
    ("常识·物理·闪电与雷声", "打雷时闪电和雷声其实是同时发生的，但光在空气中的传播速度约为每秒30万千米，远快于声音每秒约340米的传播速度，所以人们总是先看到闪电后听到雷声。"),
    ("常识·物理·水的三态与沸点", "在标准大气压下，纯水的冰点是0摄氏度，沸点是100摄氏度。海拔越高气压越低，水的沸点也会随之降低，因此在高原地区水不到100摄氏度就会沸腾。"),
    ("常识·物理·热胀冷缩与水结冰", "大多数物体受热时体积会膨胀、遇冷时会收缩，这就是热胀冷缩。但水在0到4摄氏度之间比较特殊，结冰时体积反而会变大，所以冰块密度比水小，能浮在水面上。"),
    ("常识·物理·摩擦力", "两个相互接触的物体在相对运动时，接触面上会产生阻碍运动的摩擦力。鞋底的花纹和轮胎的纹路是为了增大摩擦力防滑，而给机器轴加润滑油是为了减小摩擦力。"),
    ("常识·物理·惯性与安全带", "物体保持原有静止或匀速直线运动状态的性质叫做惯性。汽车突然刹车时，乘客由于惯性会向前倾倒，因此乘车系好安全带至关重要。"),
    ("常识·物理·重力与失重", "地球附近的物体都受到地球吸引产生的重力，重力的方向总是竖直向下。苹果落地、水往低处流都是重力作用的结果。"),
    ("常识·物理·导体与绝缘体", "铜、铁、铝、盐水和人体容易导电，属于导体；干燥的木头、塑料、橡胶和玻璃不容易导电，属于绝缘体。电线外层包塑料皮就是为了防止触电。"),
    ("常识·物理·天空为什么是蓝色", "太阳光是由红、橙、黄、绿、青、蓝、紫七种色光混合而成的。当太阳光穿过地球大气层时，波长较短的蓝光更容易被空气分子向四周散射，所以晴朗的天空看起来是蓝色的。"),
    ("常识·物理·彩虹的形成", "雨后空气中悬浮着许多细小的水滴，太阳光照进水滴后经过折射和反射发生色散，分解出七种颜色的光，于是天空就出现了美丽的彩虹。"),
    ("常识·物理·声音的传播", "声音是由物体振动产生的，它需要通过固体、液体或气体等介质才能传播。在没有空气的真空中声音无法传播，所以宇航员在太空必须靠无线电通话。"),
    ("常识·物理·磁铁特性", "磁铁具有吸引铁、钴、镍等金属的性质，两端磁性最强分别叫南极和北极。磁铁同极相互排斥，异极相互吸引，指南针就是利用地球磁场指示方向的。"),
    ("常识·物理·杠杆与省力", "撬棍、剪刀、指甲刀和镊子都是杠杆的应用。动力臂大于阻力臂时可以省力但费距离，如撬棍和开瓶器；动力臂小于阻力臂时费力但省距离，如筷子和镊子。"),
    ("常识·化学·燃烧三要素", "物体燃烧必须同时满足三个条件：有可燃物、与氧气或空气接触、温度达到可燃物的着火点。灭火的原理就是破坏其中任意一个条件。"),
    ("常识·化学·铁生锈原因", "铁制品长期暴露在潮湿空气中，与水和氧气同时接触会发生氧化反应生成红褐色的铁锈。刷油漆、涂机油或保持干燥可以有效防止铁生锈。"),
    ("常识·化学·空气成分", "地球表面的干燥空气中，氮气约占78%，氧气约占21%，其余约1%为氩气、二氧化碳及其他微量气体。氧气支持呼吸和燃烧。"),
    ("常识·化学·二氧化碳性质", "二氧化碳比空气重，既不能燃烧也不支持燃烧，常用来制作灭火器；但大气中过多的二氧化碳会增强温室效应，导致全球气候变暖。"),
    # Biology, Plants, Animals, Human Health
    ("常识·生物·光合作用", "绿色植物的叶片在阳光照射下，利用叶绿体把二氧化碳和水转化成储存能量的有机物，同时释放出氧气，这个过程叫做光合作用。"),
    ("常识·生物·植物呼吸作用", "植物白天进行光合作用，但白天和黑夜都在持续进行呼吸作用，吸收氧气并释放二氧化碳，因此卧室夜晚不宜摆放过多大型绿植。"),
    ("常识·生物·种子发芽条件", "大多数植物种子萌发需要适宜的温度、一定的水分和充足的空气三个基本条件，发芽初期主要消耗种子自身储存的营养，不一定需要阳光。"),
    ("常识·生物·哺乳动物特征", "哺乳动物大多体表有毛、体温恒定，采用胎生方式繁殖，并由母体分泌乳汁哺育幼崽。鲸鱼、海豚和蝙蝠都属于哺乳动物，而不是鱼类或鸟类。"),
    ("常识·生物·昆虫特征", "昆虫的身体通常分为头、胸、腹三部分，头部有一对触角，胸部生有三对足（六条腿），多数还长有两对翅膀。蜘蛛有八条腿，属于节肢动物但不是昆虫。"),
    ("常识·生物·食物链", "生态系统中各种生物之间因为捕食关系形成食物链，一般从绿色植物等生产者开始，经过草食动物和肉食动物，最后由细菌和真菌等分解者分解归还自然。"),
    ("常识·生物·仙人掌为何有刺", "仙人掌生活在干旱炎热的沙漠里，为了减少水分蒸发，它的叶子退化成了细小的尖刺，而肥厚多汁的绿色茎不仅负责储水，还承担了光合作用。"),
    ("常识·健康·人体血液循环", "心脏像一台永不休息的泵，通过血管把富含氧气和营养的血液输送到全身各个器官，同时把代谢产生的二氧化碳带回肺部排出体外。"),
    ("常识·健康·发烧与免疫", "人体正常腋下体温约为36到37摄氏度。生病发烧往往是免疫系统调动防御机制对抗病毒或细菌的表现，高烧不退时应及时就医并多喝温水。"),
    ("常识·健康·均衡营养", "人体需要碳水化合物、蛋白质、脂肪、维生素、矿物质和水六大类营养素。挑食偏食容易导致营养不良，日常饮食应当粗细搭配、多吃新鲜蔬菜水果。"),
    ("常识·健康·保护视力", "长时间近距离看手机或书本会让眼睛睫状肌持续紧张导致近视。看书时保持一尺距离、每用眼40分钟远眺放松、每天保证充足户外阳光活动能有效保护视力。"),
    ("常识·健康·牙齿与刷牙", "食物残渣在口腔细菌作用下会产生酸性物质腐蚀牙釉质引起蛀牙。坚持早晚正确刷牙、饭后漱口、少吃睡前甜食能保护牙齿健康。"),
    # Astronomy, Earth Science, Weather, Geography
    ("常识·天文·地球自转与昼夜", "地球绕着地轴自西向东不停自转，自转一周大约需要24小时，这就是白天和黑夜交替以及太阳东升西落的原因。"),
    ("常识·天文·地球公转与四季", "地球沿着椭圆轨道绕太阳公转，公转一周大约需要365天（一年）。由于地轴存在约23.5度的倾斜，太阳直射点在南北回归线之间移动，从而产生了春夏秋冬四季变化。"),
    ("常识·天文·月相与潮汐", "月球本身不发光，我们看到的月光是它反射的太阳光。月球绕地球公转一周约29.5天，因此呈现出新月、上弦月、满月、下弦月等月相变化；月球和太阳的引力还会引起海水涨落潮汐。"),
    ("常识·天文·太阳系八大行星", "太阳系按距离太阳由近及远共有八大行星：水星、金星、地球、火星、木星、土星、天王星和海王星。其中木星体积和质量最大，土星拥有最壮观的行星环。"),
    ("常识·天文·日食与月食", "当月球运行到太阳和地球之间且三者排成一条直线时，月球挡住太阳光形成日食；当地球运行到太阳和月球之间挡住射向月球的太阳光时，就会发生月食。"),
    ("常识·气象·水循环与降雨", "江河湖海里的水受热蒸发变成水蒸气升到高空，遇冷液化成无数小水滴或凝华成小冰晶聚集成云，水滴越聚越大重得托不住时就会降落成雨或雪，重新流回江海。"),
    ("常识·气象·风的形成", "地面受热不均匀会导致不同地区空气温度和气压产生差异。热空气上升、冷空气从高压区流向低压区补充，空气的水平流动就形成了风。"),
    ("常识·气象·霜露雾雪", "夜晚地面降温，近地面水蒸气凝结在草叶上形成露水，温度低于0摄氏度直接凝华成白色冰晶就是霜；水蒸气在近地面空气中凝结成悬浮小水滴形成雾。"),
    ("常识·地理·中国四大高原与大河", "中国地势西高东低呈三级阶梯分布，拥有青藏高原、内蒙古高原、黄土高原和云贵高原四大高原。长江是中国第一长河，黄河是中华民族的母亲河。"),
    ("常识·地理·世界七大洲四大洋", "地球表面约71%是海洋、29%是陆地。陆地分为亚洲、非洲、北美洲、南美洲、南极洲、欧洲和大洋洲七大洲；海洋分为太平洋、大西洋、印度洋和北冰洋四大洋。"),
    ("常识·地理·地震避险", "地震是由地壳板块挤压或断裂释放能量引起的。发生地震时在室内应迅速躲避到承重墙墙角或结实桌下护住头部，震动暂停后走楼梯有序撤离到空旷地带，切勿乘坐电梯。"),
    # Chinese Culture, History, Literature, Life & Safety
    ("常识·文化·二十四节气", "二十四节气是中国古人根据太阳在黄道上的位置总结出的农耕历法体系，包括立春、雨水、惊蛰、春分、清明、谷雨、立夏、夏至、立秋、秋分、立冬、冬至等，精准反映季节气候变化。"),
    ("常识·文化·四大发明", "中国古代四大发明是指造纸术、印刷术、火药和指南针，它们极大地推动了人类文明的知识传播、航海探索与社会进步。"),
    ("常识·文化·四大名著", "中国古典文学四大名著是指《红楼梦》（曹雪芹）、《西游记》（吴承恩）、《三国演义》（罗贯中）和《水浒传》（施耐庵）。"),
    ("常识·文化·传统节日", "中国主要传统节日有春节（正月初一）、元宵节（正月十五）、清明节（踏青祭祖）、端午节（五月初五吃粽子赛龙舟纪念屈原）、中秋节（八月十五赏月吃月饼）和重阳节（九月初九敬老登高）。"),
    ("常识·历史·朝代简序", "中国古代主要朝代顺序大致为：夏、商、周、秦、汉、三国、两晋、南北朝、隋、唐、五代十国、宋、元、明、清。秦始皇统一六国建立秦朝，刘邦建立西汉。"),
    ("常识·生活·垃圾分类", "生活垃圾通常分为四类：可回收物（纸张、塑料瓶、金属、玻璃）、厨余垃圾（剩饭菜叶果皮）、有害垃圾（废电池、过期药品、灯管）和其他垃圾。"),
    ("常识·生活·用电与防火安全", "湿手不能触摸开关和插座，因为普通自来水能导电；油锅着火千万不能用水泼，应当立即关火并盖上锅盖隔绝空气灭火；发生火灾拨打119，急救拨打120，报警拨打110。"),
    ("常识·生活·食品安全与保质期", "食物在温暖潮湿环境中容易滋生细菌和霉菌导致变质。买食品要看生产日期和保质期，发霉变质的食物即便切掉霉变部分也可能含有毒素，不可食用。"),
    ("常识·生活·节约用水", "地球上虽然水资源丰富，但可供人类直接利用的淡水占比很少且分布不均。随手关紧水龙头、淘米水浇花、一水多用都是日常生活节约用水的好习惯。"),
    ("常识·生活·交通规则", "行人过马路应走人行横道斑马线，严格遵守红灯停、绿灯行的信号指示，切勿翻越护栏或在马路上追逐打闹。"),
    ("常识·动物·巧克力对狗有害", "巧克力中含有大量可可碱和咖啡因，狗的代谢系统分解可可碱极慢，误食巧克力容易引发呕吐、心律不齐甚至中毒，因此绝不能给宠物狗喂食巧克力。"),
    ("常识·动物·候鸟迁徙", "大雁、燕子等许多鸟类在秋季气温下降、食物减少时会成群飞往温暖的南方越冬，次年春季再飞回北方繁殖，这种随季节有规律的往返行为叫做迁徙。"),
    ("常识·动物·冬眠现象", "青蛙、蛇、刺猬和熊等动物在寒冷冬季食物匮乏时，会寻找隐蔽洞穴降低体温和心率进入冬眠状态，减少能量消耗直到春天回暖苏醒。"),
    ("常识·科学·人工智能与计算机", "计算机内部用二进制0和1来表示和处理信息，中央处理器负责运算与控制，内存用于临时高速存放运行数据，硬盘用于长期断电保存文件。"),
    ("常识·科学·抗生素使用常识", "抗生素（如青霉素、头孢）只对细菌感染有效，对普通感冒、流感等病毒感染没有治疗作用。滥用抗生素容易催生耐药菌，必须遵医嘱规范使用。"),
]


def clean_sci_textbooks(root: Path, char2id: Dict[str, int], seen: Set[str]) -> List[Dict]:
    """Mine clean, intact elementary science knowledge sentences from `sci_g1_1..sci_g6_2.txt`."""
    out: List[Dict] = []
    sci_dir = root / "data/china_textbook"
    good_cues = ("是", "叫做", "因为", "可以", "产生", "引起", "需要", "组成", "作用", "原理", "变化", "能量", "地球", "太阳", "植物", "动物", "空气", "水分", "电流", "磁铁")
    bad_cues = (
        "画一画", "填一填", "记录表", "实验报告", "小组讨论", "观察图", "活动手册", "第 ", "页",
        "（1）", "（2）", "思考题", "教科版", "人教版", "义务教育", "上述实验", "下列", "哪一项",
        "发生了什么", "为什么", "什么变化", "想一想", "说一说", "做一做", "试一试", "测一测", "如图", "图所示",
    )
    numbered_prefix_re = re.compile(r"^\d+[\.、\)）]")
    for p in sorted(sci_dir.glob("sci_g[1-6]_[12].txt")):
        raw = p.read_text(encoding="utf-8", errors="ignore")
        raw = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", raw)
        for sent in re.split(r"[。！？\n]", raw):
            s = re.sub(r"\s+", "", sent).strip()
            if not (18 <= len(s) <= 95):
                continue
            if numbered_prefix_re.match(s) or "?" in s or "？" in s or "什么" in s or "怎么" in s:
                continue
            if any(b in s for b in bad_cues):
                continue
            if not any(g in s for g in good_cues):
                continue
            zh = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
            if zh < len(s) * 0.72:
                continue
            sf = s + "。"
            if sf in seen or not all(c in char2id for c in sf):
                continue
            seen.add(sf)
            out.append({"source": f"小学科学·{p.stem}#{len(out)+1}", "text": sf})
    return out


def mine_clean_commonsense_qa(root: Path, char2id: Dict[str, int], seen: Set[str], limit: int = 800) -> List[Dict]:
    """Mine crisp, factual everyday commonsense facts from `zh_commonsense_sft_15k.jsonl`."""
    out: List[Dict] = []
    p = root / "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl"
    if not p.exists():
        return out
    bad = ("作为AI", "人工智能模型", "抱歉", "无法回答", "http", "www", "1.", "2.", "①", "\n", "点击", "下载", "微信")
    with p.open(encoding="utf-8") as f:
        for ln in f:
            if len(out) >= limit:
                break
            try:
                r = json.loads(ln)
            except Exception:
                continue
            q = str(r.get("q", "")).strip()
            a = str(r.get("a", "")).strip()
            if not (6 <= len(q) <= 32 and 24 <= len(a) <= 130):
                continue
            if any(b in a or b in q for b in bad):
                continue
            # Require clear factual answer ending cleanly
            if not a.endswith(("。", "！")):
                continue
            text = a
            zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
            if zh < len(text) * 0.72:
                continue
            if text in seen or not all(c in char2id for c in text):
                continue
            seen.add(text)
            src = f"生活常识·{q.rstrip('？?')[:18]}"
            out.append({"source": src, "text": text})
    return out


def mine_clean_wikipedia_leads(root: Path, char2id: Dict[str, int], seen: Set[str], limit: int = 700) -> List[Dict]:
    """Stream-mine concise, high-signal Chinese Wikipedia definition leads from `wikipedia_cn.json`."""
    out: List[Dict] = []
    p = root / "data/chinese_open/massive_scale/wikipedia_cn.json"
    if not p.exists():
        return out
    def_re = re.compile(r"^([\u4e00-\u9fff]{2,6})(?:（[^）]{1,18}）)?(是指|是一种|是[\u4e00-\u9fff]{2,})")
    bad_lead = (
        "消歧义", "重定向", "列表", "模板", "分类", "维基", "http", "行政区划", "下辖以下",
        "是位于中国", "村委会", "乡镇", "机场", "车站", "高速公路", "铁路", "足球", "球员",
        "演员", "歌手", "专辑", "电视剧", "漫画", "动画", "电子游戏", "公司", "企业", "大学",
        "中学", "小学", "街道", "社区", "县", "市辖区", "自治州", "省", "镇", "村",
    )
    good_topic = (
        "科学", "物理", "化学", "生物", "植物", "动物", "星球", "行星", "恒星", "太阳", "地球",
        "人体", "器官", "细胞", "血液", "气候", "大气", "海洋", "元素", "金属", "能量", "定律",
        "现象", "原理", "历史", "朝代", "文学", "诗歌", "数学", "几何", "医学", "营养", "声音",
        "光线", "电流", "磁场", "火山", "地震", "冰川", "森林", "沙漠", "昆虫", "鸟类", "鱼类",
    )
    with p.open(encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if len(out) >= limit:
                break
            if '"completion":' not in ln:
                continue
            try:
                # Line looks like:   "completion": "...",
                s_val = ln.split('"completion":', 1)[1].strip().rstrip(",")
                text = json.loads(s_val).strip()
            except Exception:
                continue
            first_para = text.split("\n")[0].strip()
            m = def_re.match(first_para)
            if not m:
                continue
            title = m.group(1)
            sents = [s.strip() for s in first_para.split("。") if len(s.strip()) >= 12]
            if not sents:
                continue
            lead = sents[0] + "。"
            if len(lead) < 42 and len(sents) >= 2 and len(lead) + len(sents[1]) + 1 <= 135:
                lead = lead + sents[1] + "。"
            if not (30 <= len(lead) <= 138):
                continue
            if any(b in lead for b in bad_lead):
                continue
            if not any(g in lead for g in good_topic):
                continue
            zh = sum(1 for c in lead if "\u4e00" <= c <= "\u9fff")
            if zh < len(lead) * 0.78:
                continue
            if lead in seen or not all(c in char2id for c in lead):
                continue
            seen.add(lead)
            out.append({"source": f"百科·{title}", "text": lead})
    return out


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/commonsense_rag"
    out_dir.mkdir(parents=True, exist_ok=True)
    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")

    seen: Set[str] = set()
    entries: List[Dict] = []

    for src, txt in CORE_COMMONSENSE:
        assert all(c in char2id for c in txt), f"OOV char in core commonsense: {txt}"
        seen.add(txt)
        entries.append({"source": src, "text": txt})

    sci_entries = clean_sci_textbooks(root, char2id, seen)
    cs_entries = mine_clean_commonsense_qa(root, char2id, seen, limit=800)
    wiki_entries = mine_clean_wikipedia_leads(root, char2id, seen, limit=1200)

    entries.extend(sci_entries)
    entries.extend(cs_entries)
    entries.extend(wiki_entries)

    out_p = out_dir / "commonsense_bank.jsonl"
    with out_p.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(
        f"[Commonsense & Science RAG Bank Ready in {time.time()-t0:.1f}s] 0 OOV (<= {len(char2id)} chars)!\n"
        f"  · Core Everyday Science/Life/Culture : {len(CORE_COMMONSENSE)}\n"
        f"  · 12 Elementary Science Textbooks    : {len(sci_entries)}\n"
        f"  · Clean Commonsense QA Facts         : {len(cs_entries)}\n"
        f"  · Clean Wikipedia CN Leads           : {len(wiki_entries)}\n"
        f"  · TOTAL -> {out_p} ({len(entries)} entries)"
    )


if __name__ == "__main__":
    main()
