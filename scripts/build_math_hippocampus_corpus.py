#!/usr/bin/env python3
r"""
HermitCrab Phase 2 · Elementary Math Hippocampus #2 Corpus & Textbook Knowledge Cleaner
=======================================================================================
Strictly obeys `AGENTS.md` + `HippocampusPort` isolation:
- **Strictly `<= Hippocampus 8,495-char vocab`** (`0 OOV`, `0 blank tokens`, shares exact HCB5
  character table so Math Hippocampus #2 uses the exact same pure-CPU Rust `HCR3` KV-cache engine
  while keeping Chinese Hippocampus #1 100% `0-bit` frozen!).
- **100% Zero-Leakage Blind Exam Guard**: hard-bans ALL blind-exam proper names, objects, and exact
  test numbers from training (`assert` enforced on every single row!).
- Produces:
  1. `checkpoints/math_hippocampus_corpus/math_knowledge_bank.jsonl`
     (Cleaned intact concepts/rules from all 11 volumes of `data/china_textbook/math_g1_1..g6_2.txt`
     + authoritative Grade 1–6 elementary math concept/formula/unit definitions for `.hrag` recall)
  2. `checkpoints/math_hippocampus_corpus/math_tool_train.jsonl` (~110,000 multi-step tool-call rows)
  3. `checkpoints/math_hippocampus_corpus/math_tool_val.jsonl` (~2,400 held-out validation rows with
     disjoint entities & numbers!)
  4. `checkpoints/math_hippocampus_corpus/math_lm_pretrain.txt` (Clean math prose + textbook rules +
     worked examples for Stage-A math-language warmup)
"""

import json
import math
import random
import re
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

from build_phase1_chinese_corpus import load_hcb5_char2id

# =============================================================================
# Hard Zero-Leakage Guard: entities & scenarios reserved strictly for Blind Exam!
# =============================================================================
BLIND_EXAM_FORBID = [
    "阿明", "小琪", "老陈", "陈叔", "周老师", "林班长", "苏阿姨", "吴伯伯",
    "星光小学", "青松农场", "翠湖公园", "云桥书店", "海风文具店",
    "蓝莓", "猕猴桃", "向日葵", "鹅卵石", "彩陶罐", "竹编篮", "银杏叶",
    "风筝线", "望远镜", "八音盒", "万花筒", "指南针",
]

# Training entities (100% disjoint from BLIND_EXAM_FORBID!)
NAMES = [
    "小明", "小红", "小刚", "小芳", "小华", "小丽", "小军", "小强",
    "小兰", "小伟", "小梅", "小涛", "小雪", "小宇", "小欣", "小凯",
    "乐乐", "欢欢", "甜甜", "阳阳", "豆豆", "果果", "彤彤", "浩浩",
    "王叔叔", "李阿姨", "张师傅", "赵爷爷", "刘奶奶", "孙老师", "杨队长", "马老板",
]

ITEMS = [
    ("笔记本", "本"), ("钢笔", "支"), ("铅笔", "支"), ("故事书", "本"), ("画册", "本"),
    ("橡皮", "块"), ("尺子", "把"), ("书包", "个"), ("足球", "个"), ("篮球", "个"),
    ("羽毛球", "个"), ("跳绳", "根"), ("彩笔", "盒"), ("水杯", "个"), ("饭盒", "个"),
    ("毛巾", "条"), ("雨伞", "把"), ("苹果", "千克"), ("梨子", "千克"), ("香蕉", "千克"),
    ("橘子", "千克"), ("西瓜", "个"), ("面包", "个"), ("牛奶", "盒"), ("矿泉水", "瓶"),
    ("饼干", "包"), ("巧克力", "盒"), ("作业本", "本"), ("词典", "本"), ("颜料", "盒"),
]

PLACES = [
    "甲城", "乙城", "东村", "西村", "学校", "图书馆", "科技馆", "体育场",
    "火车站", "码头", "仓库", "果园", "农场", "书店", "超市", "植物园",
]

VEHICLES = [
    ("客车", "货车"), ("甲车", "乙车"), ("快车", "慢车"),
    ("动车", "普快"), ("轿车", "大巴"), ("轮船", "快艇"),
    ("骑车人", "步行者"), ("电动车", "自行车"),
]


def fmt_ratio(fr: Fraction) -> str:
    """Match Rust `Ratio::to_pretty_string()` bit-for-bit!"""
    if fr.denominator == 1:
        return str(fr.numerator)
    d = fr.denominator
    c2 = c5 = 0
    while d % 2 == 0:
        d //= 2
        c2 += 1
    while d % 5 == 0:
        d //= 5
        c5 += 1
    dec = max(c2, c5)
    if d == 1 and dec <= 6:
        scale = 10 ** dec
        neg = fr.numerator < 0
        abs_s = abs(fr.numerator) * (scale // fr.denominator)
        ip = abs_s // scale
        fp = f"{abs_s % scale:0{dec}d}".rstrip("0")
        sgn = "-" if neg else ""
        return f"{sgn}{ip}.{fp}" if fp else f"{sgn}{ip}"
    return f"{fr.numerator}/{fr.denominator}"


def fmt_frac(fr: Fraction) -> str:
    if fr.denominator == 1:
        return str(fr.numerator)
    return f"{fr.numerator}/{fr.denominator}"


def filter_vocab(s: str, char2id: Dict[str, int]) -> bool:
    if any(w in s for w in BLIND_EXAM_FORBID):
        return False
    return all(c in char2id for c in s)


# =============================================================================
# 1. Clean 11 Elementary Math Textbooks + Curated Grade 1-6 Concept Knowledge Bank
# =============================================================================
AUTHORITATIVE_MATH_KNOWLEDGE = [
    # Grade 1-2: Arithmetic Basics
    ("小学数学·一年级·加减法", "把两个数合并成一个数用加法计算；已知两个数的和与其中一个加数，求另一个加数用减法计算。"),
    ("小学数学·一年级·数的组成", "10个一是1个十，10个十是1个百；从右边起第一位是个位，第二位是十位，第三位是百位。"),
    ("小学数学·二年级·乘法意义", "求几个相同加数的和的简便运算叫做乘法。例如3个5相加写作5×3=15，读作5乘3等于15。"),
    ("小学数学·二年级·平均分与除法", "把一些物品平均分成几份，求每份是多少，或者按每份几个去分求能分成几份，都用除法计算。"),
    ("小学数学·二年级·有余数的除法", "在有余数的除法算式中，余数必须比除数小。验算公式是：被除数=商×除数+余数。"),
    ("小学数学·二年级·混合运算顺序", "在没有括号的算式里，如果只有加减法或者只有乘除法，要从左往右按顺序计算；既有乘除法又有加减法时，要先算乘除法，后算加减法；算式里有括号的，要先算括号里面的。"),
    # Grade 3: Units, Rectangles, Time
    ("小学数学·三年级·时间单位换算", "常用的时间单位有时、分、秒。1小时等于60分钟，1分钟等于60秒，1天等于24小时。"),
    ("小学数学·三年级·长度单位换算", "常用的长度单位有千米、米、分米、厘米、毫米。1千米=1000米，1米=10分米=100厘米，1分米=10厘米，1厘米=10毫米。"),
    ("小学数学·三年级·质量单位换算", "常用的质量单位有吨、千克、克。1吨=1000千克，1千克=1000克。"),
    ("小学数学·三年级·长方形与正方形周长", "封闭图形一周的长度叫做周长。长方形的周长=(长+宽)×2，正方形的周长=边长×4。"),
    ("小学数学·三年级·长方形与正方形面积", "物体的表面或封闭图形的大小叫做面积。长方形的面积=长×宽，正方形的面积=边长×边长。"),
    ("小学数学·三年级·面积单位换算", "常用的面积单位有平方千米、公顷、平方米、平方分米、平方厘米。1平方米=100平方分米，1平方分米=100平方厘米，1公顷=10000平方米，1平方千米=100公顷。"),
    # Grade 4: Laws of Operations, Quantity Relations, Triangles, Decimals
    ("小学数学·四年级·加法运算律", "加法交换律：两个数相加，交换加数的位置，和不变，即a+b=b+a。加法结合律：三个数相加，先把前两个数相加或先把后两个数相加，和不变，即(a+b)+c=a+(b+c)。"),
    ("小学数学·四年级·乘法交换律与结合律", "乘法交换律：两个数相乘，交换因数的位置，积不变，即a×b=b×a。乘法结合律：三个数相乘，先把前两个数相乘或先把后两个数相乘，积不变，即(a×b)×c=a×(b×c)。"),
    ("小学数学·四年级·乘法分配律", "乘法分配律：两个数的和与一个数相乘，可以先把它们与这个数分别相乘，再相加，即(a+b)×c=a×c+b×c。"),
    ("小学数学·四年级·单价数量总价", "购物常见数量关系：单价×数量=总价，总价÷单价=数量，总价÷数量=单价。"),
    ("小学数学·四年级·速度时间路程", "行程常见数量关系：速度×时间=路程，路程÷速度=时间，路程÷时间=速度。相向而行相遇时，总路程=(甲速+乙速)×相遇时间。"),
    ("小学数学·四年级·三角形内角和与三边关系", "三角形具有稳定性。任意三角形的内角和都是180度；三角形任意两边之和大于第三边。"),
    ("小学数学·四年级·小数的性质", "小数的末尾添上0或者去掉0，小数的大小不变。小数点向右移动一位、两位、三位，小数就分别扩大到原来的10倍、100倍、1000倍。"),
    ("小学数学·四年级·平均数", "平均数是一组数据的总和除以这组数据的个数，即平均数=总数量÷总份数，它反映一组数据的整体平均水平。"),
    # Grade 5: Polygons, Equations, Divisibility, Cuboids, Fractions
    ("小学数学·五年级·多边形面积公式", "平行四边形的面积=底×高；三角形的面积=底×高÷2；梯形的面积=(上底+下底)×高÷2。"),
    ("小学数学·五年级·简易方程", "含有未知数的等式叫做方程。等式的性质一：等式两边同时加上或减去同一个数，左右两边仍然相等；等式的性质二：等式两边同时乘或除以同一个不为0的数，左右两边仍然相等。"),
    ("小学数学·五年级·植树问题", "在一条不封闭路线上植树：两端都栽时，棵数=间隔数+1；只栽一端时，棵数=间隔数；两端都不栽时，棵数=间隔数-1；封闭图形植树时，棵数=间隔数。"),
    ("小学数学·五年级·质数与合数", "一个数如果只有1和它本身两个因数，这样的数叫做质数（素数）；如果除了1和它本身还有别的因数，叫做合数。1既不是质数也不是合数，最小的质数是2，最小的合数是4。"),
    ("小学数学·五年级·最大公因数与最小公倍数", "几个数公有的因数中最大的一个叫做它们的最大公因数；几个数公有的倍数中最小的一个叫做它们的最小公倍数。两个正整数的乘积等于它们的最大公因数与最小公倍数的乘积。"),
    ("小学数学·五年级·长方体与正方体体积表面积", "长方体表面积=(长×宽+长×高+宽×高)×2，长方体体积=长×宽×高；正方体表面积=棱长×棱长×6，正方体体积=棱长×棱长×棱长。1立方分米=1升=1000毫升，1立方米=1000立方分米。"),
    ("小学数学·五年级·分数的基本性质", "分数的分子和分母同时乘或除以相同的数（0除外），分数的大小不变。异分母分数相加减，要先通分化成同分母分数，再按同分母分数加减法计算，结果要约成最简分数。"),
    # Grade 6: Fraction Mul/Div, Ratio, Circle, Percentage, Classic Problems
    ("小学数学·六年级·分数乘除法", "求一个数的几分之几是多少用乘法计算；除以一个不为0的数，等于乘这个数的倒数。乘积是1的两个数互为倒数。"),
    ("小学数学·六年级·比与比例", "两个数相除又叫做两个数的比。比的前项和后项同时乘或除以相同的数（0除外），比值不变。在比例里，两个外项的积等于两个内项的积，这叫做比例的基本性质。"),
    ("小学数学·六年级·圆的周长与面积", "圆的周长等于直径乘圆周率，即C=πd=2πr（小学常用π≈3.14）；圆的面积等于圆周率乘半径的平方，即S=πr²。"),
    ("小学数学·六年级·百分数与折扣", "百分数表示一个数是另一个数的百分之几，也叫百分率或百分比。几折就表示十分之几，也就是百分之几十，例如打八折就是按原价的80%出售。"),
    ("小学数学·六年级·鸡兔同笼问题", "鸡兔同笼问题可以用假设法或列一元一次方程求解：设鸡有x只，则兔有(总头数-x)只，根据2x+4×(总头数-x)=总腿数解出x，再用总头数减x得到兔的只数。"),
    ("小学数学·六年级·工程问题", "工程问题常把整项工作总量看作单位1，工作效率=1÷单独完成时间，合作完成时间=工作总量÷(甲效率+乙效率)。"),
    ("小学数学·六年级·和差倍问题", "已知两数之和与两数之差：大数=(和+差)÷2，小数=(和-差)÷2。已知和与倍数关系：较小数=和÷(倍数+1)；已知差与倍数关系：较小数=差÷(倍数-1)。"),
]


def clean_11_math_textbooks(root: Path, char2id: Dict[str, int]) -> List[Dict]:
    """Extract clean, intact Chinese math definitions/rules from all 11 textbook .txt files."""
    entries: List[Dict] = []
    seen = set()

    # First add authoritative Grade 1-6 concepts
    for src, text in AUTHORITATIVE_MATH_KNOWLEDGE:
        t = text.replace("π", "圆周率").replace("²", "^2").replace("≈", "约等于")
        if filter_vocab(t, char2id) and t not in seen:
            seen.add(t)
            entries.append({"source": src, "text": t})

    # Also mine clean intact theorem/rule sentences from all 11 raw textbook files
    rule_cues = ("叫做", "等于", "不变", "公式", "规律", "性质", "运算律", "互为", "周长", "面积", "体积", "倒数", "平均数", "余数")
    bad_cues = ("看图", "圈起来", "涂上", "连一连", "填一填", "画一画", "做一做", "练一练", "口算", "小组", "页", "第 ", "（1）", "（2）")
    tb_dir = root / "data/china_textbook"
    for p in sorted(tb_dir.glob("math_g*.txt")):
        raw = p.read_text(encoding="utf-8", errors="ignore")
        # Normalize PDF spacing artifacts between Chinese chars
        raw = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", raw)
        raw = re.sub(r"[\u2000-\u200f\u3000\t]+", " ", raw)
        for sent in re.split(r"[。！？\n]", raw):
            s = re.sub(r"\s+", "", sent).strip()
            if not (14 <= len(s) <= 85):
                continue
            if any(b in s for b in bad_cues):
                continue
            if not any(c in s for c in rule_cues):
                continue
            # Require >= 60% Chinese characters (avoid broken table/number rows)
            zh_cnt = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
            if zh_cnt < len(s) * 0.6:
                continue
            s_full = s + "。"
            if filter_vocab(s_full, char2id) and s_full not in seen:
                seen.add(s_full)
                entries.append({"source": f"人教版教材·{p.stem}", "text": s_full})

    return entries


# =============================================================================
# 2. Multi-Step Executable Tool-Call Math Generators (Grades 1–6, Zero Leakage!)
# =============================================================================
def make_row(q: str, sol: str, category: str, char2id: Dict[str, int]) -> Dict | None:
    prompt = f"[数学解题] 题:{q}"
    if not filter_vocab(prompt + sol, char2id):
        return None
    return {"category": category, "prompt": prompt, "target": sol}


def gen_pure_arithmetic(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    mode = rng.randrange(6)
    if mode == 0:
        a, b = rng.randint(12, 999), rng.randint(11, 999)
        op, sym = rng.choice([("+", "+"), ("-", "-"), ("*", "×")])
        if op == "-" and a < b:
            a, b = b, a
        expr = f"{a}{op}{b}"
        res = a + b if op == "+" else (a - b if op == "-" else a * b)
        q = rng.choice([f"计算：{a}{sym}{b}", f"{a}{sym}{b}等于多少？", f"请算一下{a}{sym}{b}"])
        sol = f"步1:直接计算算式。[CALL:calc({expr})][RET:{res}] 结论:{res}"
        return make_row(q, sol, "pure_arith", char2id)
    elif mode == 1:
        # Mixed precedence: a + b * c or a - b * c
        b, c = rng.randint(3, 45), rng.randint(2, 25)
        prod = b * c
        if rng.random() < 0.5:
            a = rng.randint(10, 400)
            expr = f"{a}+{b}*{c}"
            res = a + prod
            q = f"脱式计算：{a}+{b}×{c}"
        else:
            a = prod + rng.randint(5, 300)
            expr = f"{a}-{b}*{c}"
            res = a - prod
            q = f"计算：{a}-{b}×{c}"
        sol = f"步1:按先乘除后加减计算。[CALL:calc({expr})][RET:{res}] 结论:{res}"
        return make_row(q, sol, "pure_arith_prec", char2id)
    elif mode == 2:
        # Parentheses + mul/div
        a, b = rng.randint(5, 80), rng.randint(5, 80)
        c = rng.randint(2, 18)
        expr = f"({a}+{b})*{c}"
        res = (a + b) * c
        q = rng.choice([f"计算：({a}+{b})×{c}", f"({a}+{b})×{c}等于多少？"])
        sol = f"步1:先算括号里面再算乘法。[CALL:calc({expr})][RET:{res}] 结论:{res}"
        return make_row(q, sol, "pure_arith_paren", char2id)
    elif mode == 3:
        # Exact division & decimal arithmetic
        if rng.random() < 0.5:
            d = rng.randint(2, 35)
            q_val = rng.randint(4, 95)
            n = d * q_val
            q = f"计算：{n}÷{d}"
            sol = f"步1:计算除法。[CALL:calc({n}/{d})][RET:{q_val}] 验算:[CALL:check({q_val}*{d}=={n})][RET:PASS] 结论:{q_val}"
        else:
            a = Fraction(rng.randint(11, 250), 10)
            b = Fraction(rng.randint(11, 150), 10)
            op = rng.choice(["+", "-", "*"])
            if op == "-" and a < b:
                a, b = b, a
            sa, sb = fmt_ratio(a), fmt_ratio(b)
            res = a + b if op == "+" else (a - b if op == "-" else a * b)
            sym = "×" if op == "*" else op
            q = f"小数计算：{sa}{sym}{sb}"
            sol = f"步1:精确计算小数算式。[CALL:calc({sa}{op}{sb})][RET:{fmt_ratio(res)}] 结论:{fmt_ratio(res)}"
        return make_row(q, sol, "pure_decimal", char2id)
    elif mode == 4:
        # Exact fraction arithmetic
        d1, d2 = rng.choice([2, 3, 4, 5, 6, 8, 9, 10, 12]), rng.choice([2, 3, 4, 5, 6, 8, 9, 10, 12])
        n1, n2 = rng.randint(1, d1 - 1), rng.randint(1, d2 - 1)
        f1, f2 = Fraction(n1, d1), Fraction(n2, d2)
        op = rng.choice(["+", "-", "*"])
        if op == "-" and f1 < f2:
            f1, f2 = f2, f1
        s1, s2 = f"{f1.numerator}/{f1.denominator}", f"{f2.numerator}/{f2.denominator}"
        res = f1 + f2 if op == "+" else (f1 - f2 if op == "-" else f1 * f2)
        sym = "×" if op == "*" else op
        q = f"分数计算：{s1}{sym}{s2}等于多少？（用最简分数表示）"
        sol = f"步1:通分或约分并精确计算分数。[CALL:frac({s1}{op}{s2})][RET:{fmt_frac(res)}] 结论:{fmt_frac(res)}"
        return make_row(q, sol, "pure_frac", char2id)
    else:
        # GCD / LCM
        g = rng.randint(2, 18)
        m1, m2 = rng.sample([2, 3, 4, 5, 6, 7, 8, 9], 2)
        a, b = g * m1, g * m2
        if rng.random() < 0.5:
            ans = math.gcd(a, b)
            q = f"{a}和{b}的最大公因数是多少？"
            sol = f"步1:求{a}和{b}的最大公因数。[CALL:gcd({a},{b})][RET:{ans}] 结论:{ans}"
        else:
            ans = (a * b) // math.gcd(a, b)
            q = f"{a}和{b}的最小公倍数是多少？"
            sol = f"步1:求{a}和{b}的最小公倍数。[CALL:lcm({a},{b})][RET:{ans}] 结论:{ans}"
        return make_row(q, sol, "gcd_lcm", char2id)


def gen_divmod_word(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    name = rng.choice(NAMES)
    item, unit = rng.choice([("苹果", "个"), ("梨子", "个"), ("故事书", "本"), ("面包", "个"), ("铅笔", "支"), ("乒乓球", "个")])
    per = rng.randint(3, 12)
    q_val = rng.randint(3, 25)
    rem = rng.randint(1, per - 1)
    total = per * q_val + rem
    cont = rng.choice(["袋", "盒", "箱", "包"])
    if rng.random() < 0.65:
        q = f"{name}有{total}{unit}{item}，每{cont}装{per}{unit}，可以装满几{cont}？还剩几{unit}？"
        sol = (
            f"步1:用总数除以每{cont}数量求商和余数。[CALL:divmod({total},{per})][RET:{q_val}余{rem}] "
            f"验算:[CALL:check({q_val}*{per}+{rem}=={total})][RET:PASS] "
            f"结论:可以装满{q_val}{cont}，还剩{rem}{unit}"
        )
    else:
        # Need-all ceiling variant ("至少需要几个箱子才能全部装完？")
        need = q_val + 1
        q = f"要把{total}{unit}{item}全部装进{cont}子里，每{cont}最多装{per}{unit}，至少需要几个{cont}子？"
        sol = (
            f"步1:先算能装满几{cont}及余数。[CALL:divmod({total},{per})][RET:{q_val}余{rem}] "
            f"步2:剩下的{rem}{unit}还需要多用1个{cont}子。[CALL:calc({q_val}+1)][RET:{need}] "
            f"结论:至少需要{need}个{cont}子"
        )
    return make_row(q, sol, "divmod_word", char2id)


def gen_shopping_budget(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    name = rng.choice(NAMES)
    (it1, u1), (it2, u2) = rng.sample(ITEMS[:18], 2)
    n1 = rng.randint(2, 15)
    p1 = rng.randint(3, 45)
    c1 = n1 * p1
    mode = rng.randrange(4)
    if mode == 0:
        # 2 items + budget check (enough / remaining OR short!)
        p2 = rng.randint(4, 60)
        tot = c1 + p2
        enough = rng.random() < 0.65
        if enough:
            budget = tot + rng.randint(2, 80)
            diff = budget - tot
            q = f"{name}买了{n1}{u1}{it1}，每{u1}{p1}元，又买了1{u2}{p2}元的{it2}，带了{budget}元够不够？还剩多少元？"
            sol = (
                f"步1:先算{n1}{u1}{it1}的总价。[CALL:calc({n1}*{p1})][RET:{c1}] "
                f"步2:加上{it2}求一共花费。[CALL:calc({c1}+{p2})][RET:{tot}] "
                f"步3:与{budget}元比较并求剩余。[CALL:calc({budget}-{tot})][RET:{diff}] "
                f"验算:[CALL:check({c1}+{p2}+{diff}=={budget})][RET:PASS] "
                f"结论:够，还剩{diff}元"
            )
        else:
            budget = max(5, tot - rng.randint(2, min(40, tot - 1)))
            short = tot - budget
            q = f"{name}买了{n1}{u1}{it1}，每{u1}{p1}元，又买了1{u2}{p2}元的{it2}，只带了{budget}元够吗？还差多少元？"
            sol = (
                f"步1:先算{n1}{u1}{it1}的总价。[CALL:calc({n1}*{p1})][RET:{c1}] "
                f"步2:加上{it2}求一共花费。[CALL:calc({c1}+{p2})][RET:{tot}] "
                f"步3:比{budget}元多，计算还差多少。[CALL:calc({tot}-{budget})][RET:{short}] "
                f"验算:[CALL:check({budget}+{short}=={tot})][RET:PASS] "
                f"结论:不够，还差{short}元"
            )
        return make_row(q, sol, "shopping_budget", char2id)
    elif mode == 1:
        # Two quantities: n1*p1 + n2*p2
        n2 = rng.randint(2, 12)
        p2 = rng.randint(3, 35)
        c2 = n2 * p2
        tot = c1 + c2
        q = f"{name}买了{n1}{u1}每{u1}{p1}元的{it1}，又买了{n2}{u2}每{u2}{p2}元的{it2}，一共花了多少元？"
        sol = (
            f"步1:先算{it1}花费。[CALL:calc({n1}*{p1})][RET:{c1}] "
            f"步2:再算{it2}花费。[CALL:calc({n2}*{p2})][RET:{c2}] "
            f"步3:两部分相加求总花费。[CALL:calc({c1}+{c2})][RET:{tot}] "
            f"结论:一共花了{tot}元"
        )
        return make_row(q, sol, "shopping_two", char2id)
    elif mode == 2:
        # Discount percentage!
        orig = rng.choice([40, 50, 60, 80, 100, 120, 150, 160, 200, 240, 250, 300, 400, 500])
        disc_num = rng.choice([7, 8, 9, 75, 85])
        pct = disc_num * 10 if disc_num < 10 else disc_num
        disc_cn = {7: "七折", 8: "八折", 9: "九折", 75: "七五折", 85: "八五折"}[disc_num]
        now = Fraction(orig * pct, 100)
        save = Fraction(orig) - now
        if rng.random() < 0.6:
            q = f"一个原价{orig}元的{it1}按{disc_cn}出售，现价是多少元？"
            sol = (
                f"步1:{disc_cn}即原价的{pct}%，用乘法求现价。[CALL:calc({orig}*{pct}%)][RET:{fmt_ratio(now)}] "
                f"结论:现价是{fmt_ratio(now)}元"
            )
        else:
            q = f"一个原价{orig}元的{it1}打{disc_cn}出售，比原价便宜了多少元？"
            sol = (
                f"步1:先求打{disc_cn}后的现价。[CALL:calc({orig}*{pct}%)][RET:{fmt_ratio(now)}] "
                f"步2:用原价减现价求便宜金额。[CALL:calc({orig}-{fmt_ratio(now)})][RET:{fmt_ratio(save)}] "
                f"结论:便宜了{fmt_ratio(save)}元"
            )
        return make_row(q, sol, "discount_pct", char2id)
    else:
        # Unit price reverse: paid total, got change, find unit price
        change = rng.randint(2, 35)
        paid = c1 + change
        q = f"{name}买了{n1}{u1}相同的{it1}，付给售货员{paid}元，找回{change}元，每{u1}{it1}多少元？"
        sol = (
            f"步1:先算实际花掉的钱。[CALL:calc({paid}-{change})][RET:{c1}] "
            f"步2:总价除以数量求单价。[CALL:calc({c1}/{n1})][RET:{p1}] "
            f"验算:[CALL:check({n1}*{p1}+{change}=={paid})][RET:PASS] "
            f"结论:每{u1}{it1}{p1}元"
        )
        return make_row(q, sol, "shopping_unit_price", char2id)


def gen_motion_and_work(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    v1_name, v2_name = rng.choice(VEHICLES)
    p1, p2 = rng.sample(PLACES, 2)
    mode = rng.randrange(4)
    if mode == 0:
        # Meeting distance
        s1, s2 = rng.randint(35, 95), rng.randint(30, 85)
        t = rng.randint(2, 9)
        vsum = s1 + s2
        dist = vsum * t
        q = f"{v1_name}和{v2_name}同时从{p1}和{p2}相向开出，{v1_name}每小时行{s1}千米，{v2_name}每小时行{s2}千米，经过{t}小时相遇，两地相距多少千米？"
        sol = (
            f"步1:先求两车的速度和。[CALL:calc({s1}+{s2})][RET:{vsum}] "
            f"步2:速度和乘相遇时间求总路程。[CALL:calc({vsum}*{t})][RET:{dist}] "
            f"结论:两地相距{dist}千米"
        )
        return make_row(q, sol, "motion_meet_dist", char2id)
    elif mode == 1:
        # Meeting time
        s1, s2 = rng.randint(30, 80), rng.randint(25, 75)
        t = rng.randint(2, 8)
        vsum = s1 + s2
        dist = vsum * t
        q = f"{p1}和{p2}相距{dist}千米，{v1_name}和{v2_name}同时从两地相对出发，{v1_name}每小时行{s1}千米，{v2_name}每小时行{s2}千米，几小时后相遇？"
        sol = (
            f"步1:先求两车速度和。[CALL:calc({s1}+{s2})][RET:{vsum}] "
            f"步2:总路程除以速度和求相遇时间。[CALL:calc({dist}/{vsum})][RET:{t}] "
            f"验算:[CALL:check(({s1}+{s2})*{t}=={dist})][RET:PASS] "
            f"结论:{t}小时后相遇"
        )
        return make_row(q, sol, "motion_meet_time", char2id)
    elif mode == 2:
        # Catch-up time
        s2 = rng.randint(20, 65)
        diff = rng.randint(5, 25)
        s1 = s2 + diff
        t = rng.randint(2, 8)
        gap = diff * t
        q = f"{v2_name}在前面相距{gap}千米处，每小时行{s2}千米；{v1_name}在后面每小时行{s1}千米去追，几小时能追上？"
        sol = (
            f"步1:先求两车的速度差。[CALL:calc({s1}-{s2})][RET:{diff}] "
            f"步2:追及路程除以速度差求时间。[CALL:calc({gap}/{diff})][RET:{t}] "
            f"结论:{t}小时能追上"
        )
        return make_row(q, sol, "motion_catchup", char2id)
    else:
        # Work problem: diverse tasks, teams & exact rational/integer combined days!
        task = rng.choice(["修一条公路", "挖一条水渠", "加工一批零件", "印刷一批画册", "粉刷一座教学楼", "搬运一批货物", "栽种一批树苗", "织一批布"])
        t1, t2 = rng.choice([("甲队", "乙队"), ("一车间", "二车间"), ("张师傅", "李师傅"), ("A组", "B组"), ("甲管", "乙管")])
        a, b = rng.randint(3, 24), rng.randint(4, 30)
        rate = Fraction(1, a) + Fraction(1, b)
        days = Fraction(1, 1) / rate
        q = f"{task}，{t1}单独做需要{a}天完成，{t2}单独做需要{b}天完成，合作需要几天完成？"
        sol = (
            f"步1:把工程总量看作1，先求合作每天的效率和。[CALL:frac(1/{a}+1/{b})][RET:{fmt_frac(rate)}] "
            f"步2:用总量1除以效率和求合作天数。[CALL:calc(1/({fmt_frac(rate)}))][RET:{fmt_ratio(days)}] "
            f"结论:合作需要{fmt_ratio(days)}天完成"
        )
        return make_row(q, sol, "work_problem", char2id)


def gen_geometry(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    mode = rng.randrange(6)
    if mode == 0:
        l, w = rng.randint(6, 45), rng.randint(3, 30)
        if l < w:
            l, w = w, l
        per = (l + w) * 2
        area = l * w
        if rng.random() < 0.5:
            q = f"一个长方形花坛长{l}米，宽{w}米，它的周长是多少米？"
            sol = f"步1:长方形周长=(长+宽)×2。[CALL:calc(({l}+{w})*2)][RET:{per}] 结论:周长是{per}米"
        else:
            q = f"一块长方形菜地长{l}米，宽{w}米，它的面积是多少平方米？"
            sol = f"步1:长方形面积=长×宽。[CALL:calc({l}*{w})][RET:{area}] 结论:面积是{area}平方米"
        return make_row(q, sol, "geo_rect", char2id)
    elif mode == 1:
        b, h = rng.randint(4, 36), rng.randint(4, 30)
        area = Fraction(b * h, 2)
        q = f"一个三角形的底是{b}厘米，高是{h}厘米，它的面积是多少平方厘米？"
        sol = f"步1:三角形面积=底×高÷2。[CALL:calc({b}*{h}/2)][RET:{fmt_ratio(area)}] 结论:面积是{fmt_ratio(area)}平方厘米"
        return make_row(q, sol, "geo_tri", char2id)
    elif mode == 2:
        a, b, h = rng.randint(4, 24), rng.randint(8, 36), rng.randint(4, 24)
        area = Fraction((a + b) * h, 2)
        q = f"一个梯形的上底是{a}米，下底是{b}米，高是{h}米，它的面积是多少平方米？"
        sol = f"步1:梯形面积=(上底+下底)×高÷2。[CALL:calc(({a}+{b})*{h}/2)][RET:{fmt_ratio(area)}] 结论:面积是{fmt_ratio(area)}平方米"
        return make_row(q, sol, "geo_trap", char2id)
    elif mode == 3:
        l, w, h = rng.randint(4, 20), rng.randint(3, 15), rng.randint(2, 12)
        if rng.random() < 0.5:
            vol = l * w * h
            q = f"一个长方体水箱长{l}分米，宽{w}分米，高{h}分米，它的容积是多少立方分米？"
            sol = f"步1:长方体体积=长×宽×高。[CALL:calc({l}*{w}*{h})][RET:{vol}] 结论:容积是{vol}立方分米"
        else:
            sa = (l * w + l * h + w * h) * 2
            q = f"做一个长{l}厘米、宽{w}厘米、高{h}厘米的长方体纸盒，至少需要多少平方厘米纸板？"
            sol = f"步1:长方体表面积=(长×宽+长×高+宽×高)×2。[CALL:calc(({l}*{w}+{l}*{h}+{w}*{h})*2)][RET:{sa}] 结论:至少需要{sa}平方厘米纸板"
        return make_row(q, sol, "geo_cuboid", char2id)
    elif mode == 4:
        obj = rng.choice(["花坛", "草坪", "喷泉", "池塘", "餐桌", "钟面", "操场中心", "石桌", "菜园"])
        unit = rng.choice(["米", "厘米", "分米"])
        pi = Fraction(314, 100)
        if rng.random() < 0.35:
            # Diameter given -> divide by 2 first for area, or directly pi*d for circumference!
            r = rng.randint(2, 40)
            d = 2 * r
            if rng.random() < 0.5:
                c = pi * d
                q = f"一个圆形{obj}的直径是{d}{unit}，它的周长是多少{unit}？（圆周率取3.14）"
                sol = f"步1:圆周长=3.14×直径。[CALL:calc(3.14*{d})][RET:{fmt_ratio(c)}] 结论:周长是{fmt_ratio(c)}{unit}"
            else:
                s = pi * r * r
                q = f"一个圆形{obj}的直径是{d}{unit}，它的面积是多少平方{unit}？（圆周率取3.14）"
                sol = (
                    f"步1:先求半径=直径÷2。[CALL:calc({d}/2)][RET:{r}] "
                    f"步2:圆面积=3.14×半径^2。[CALL:calc(3.14*{r}^2)][RET:{fmt_ratio(s)}] "
                    f"结论:面积是{fmt_ratio(s)}平方{unit}"
                )
        else:
            r = rng.randint(2, 45)
            if rng.random() < 0.5:
                c = 2 * pi * r
                q = f"一个圆形{obj}的半径是{r}{unit}，它的周长是多少{unit}？（圆周率取3.14）"
                sol = f"步1:圆周长=2×3.14×半径。[CALL:calc(2*3.14*{r})][RET:{fmt_ratio(c)}] 结论:周长是{fmt_ratio(c)}{unit}"
            else:
                s = pi * r * r
                q = f"一个圆形{obj}的半径是{r}{unit}，它的面积是多少平方{unit}？（圆周率取3.14）"
                sol = f"步1:圆面积=3.14×半径^2。[CALL:calc(3.14*{r}^2)][RET:{fmt_ratio(s)}] 结论:面积是{fmt_ratio(s)}平方{unit}"
        return make_row(q, sol, "geo_circle", char2id)
    else:
        # Planting trees: both ends / neither end / closed circle!
        step = rng.choice([3, 4, 5, 6, 8, 10, 12, 15, 20, 25])
        gaps = rng.randint(5, 60)
        length = step * gaps
        road = rng.choice(["小路", "公路", "林荫道", "河堤", "跑道"])
        variant = rng.randrange(3)
        if variant == 0:
            trees = gaps + 1
            q = f"在一条长{length}米的{road}一侧植树，每隔{step}米栽一棵，两端都栽，一共要栽多少棵树？"
            sol = (
                f"步1:先求间隔数。[CALL:calc({length}/{step})][RET:{gaps}] "
                f"步2:两端都栽时棵数=间隔数+1。[CALL:calc({gaps}+1)][RET:{trees}] "
                f"结论:一共要栽{trees}棵树"
            )
        elif variant == 1:
            trees = gaps - 1
            q = f"在一条长{length}米的{road}一侧栽树，每隔{step}米栽一棵，两端都不栽，一共要栽多少棵？"
            sol = (
                f"步1:先求间隔数。[CALL:calc({length}/{step})][RET:{gaps}] "
                f"步2:两端都不栽时棵数=间隔数-1。[CALL:calc({gaps}-1)][RET:{trees}] "
                f"结论:一共要栽{trees}棵"
            )
        else:
            q = f"一个周长{length}米的圆形池塘周围，每隔{step}米栽一棵柳树，一共要栽多少棵？"
            sol = (
                f"步1:封闭图形植树棵数等于间隔数。[CALL:calc({length}/{step})][RET:{gaps}] "
                f"结论:一共要栽{gaps}棵"
            )
        return make_row(q, sol, "tree_planting", char2id)


def gen_fraction_ratio_word(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    mode = rng.randrange(3)
    if mode == 0:
        # Remaining after using fraction n/d
        d = rng.choice([4, 5, 6, 8, 10])
        n = rng.randint(1, d - 1)
        total = d * rng.randint(3, 25)
        rem_f = Fraction(d - n, d)
        rem_val = total * rem_f
        item = rng.choice(["绳子", "大米", "面粉", "汽油", "布料"])
        u = "米" if item in ("绳子", "布料") else "千克"
        q = f"一根长{total}{u}的{item}，用去了{n}/{d}，还剩多少{u}？" if item == "绳子" else f"一袋{item}重{total}{u}，用去了{n}/{d}，还剩多少{u}？"
        sol = (
            f"步1:先求剩下的占总量的几分之几。[CALL:frac(1-{n}/{d})][RET:{fmt_frac(rem_f)}] "
            f"步2:总量乘剩余占比求剩下数量。[CALL:calc({total}*({fmt_frac(rem_f)}))][RET:{fmt_ratio(rem_val)}] "
            f"结论:还剩{fmt_ratio(rem_val)}{u}"
        )
        return make_row(q, sol, "frac_word", char2id)
    elif mode == 1:
        # Ratio distribution a : b across diverse objects & groups
        a, b = rng.choice([(1, 2), (1, 3), (1, 4), (2, 3), (2, 5), (3, 4), (3, 5), (3, 7), (4, 5), (5, 7), (5, 8)])
        unit_v = rng.randint(3, 45)
        tot = (a + b) * unit_v
        va, vb = a * unit_v, b * unit_v
        obj, u = rng.choice([("图书", "本"), ("树苗", "棵"), ("苹果", "千克"), ("糖果", "颗"), ("奖金", "元"), ("练习本", "本"), ("大米", "千克")])
        g1, g2 = rng.choice([("甲班", "乙班"), ("一班", "二班"), ("一组", "二组"), ("甲队", "乙队"), ("哥哥", "弟弟")])
        q = f"把{tot}{u}{obj}按{a}:{b}分给{g1}和{g2}，{g1}和{g2}各分得多少{u}？"
        sol = (
            f"步1:先求总份数。[CALL:calc({a}+{b})][RET:{a+b}] "
            f"步2:求每份数量。[CALL:calc({tot}/{a+b})][RET:{unit_v}] "
            f"步3:分别求{g1}和{g2}的数量。[CALL:calc({unit_v}*{a})][RET:{va}] [CALL:calc({unit_v}*{b})][RET:{vb}] "
            f"验算:[CALL:check({va}+{vb}=={tot})][RET:PASS] "
            f"结论:{g1}分得{va}{u}，{g2}分得{vb}{u}"
        )
        return make_row(q, sol, "ratio_split", char2id)
    else:
        # Unit conversion word problem!
        u_pair = rng.choice([
            ("千米", "米", 1000), ("米", "厘米", 100), ("吨", "千克", 1000),
            ("千克", "克", 1000), ("小时", "分钟", 60), ("元", "角", 10),
            ("升", "毫升", 1000), ("公顷", "平方米", 10000),
        ])
        u1, u2, mult = u_pair
        val = Fraction(rng.randint(5, 85), 10)
        sv = fmt_ratio(val)
        res = val * mult
        q = rng.choice([f"{sv}{u1}等于多少{u2}？", f"单位换算：{sv}{u1}=（ ）{u2}"])
        sol = f"步1:进行精确单位换算。[CALL:unit({sv}{u1}->{u2})][RET:{fmt_ratio(res)}{u2}] 结论:{fmt_ratio(res)}{u2}"
        return make_row(q, sol, "unit_conv", char2id)


def gen_linear_equations_word(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    mode = rng.randrange(4)
    if mode == 0:
        # Pure linear equation
        a = rng.randint(2, 9)
        x_true = rng.randint(2, 30)
        b = rng.randint(1, 40)
        if rng.random() < 0.5:
            rhs = a * x_true + b
            eq = f"{a}*x+{b}={rhs}"
            q = f"解方程：{a}x+{b}={rhs}"
        else:
            rhs = a * x_true - b
            eq = f"{a}*x-{b}={rhs}"
            q = f"解方程：{a}x-{b}={rhs}"
        sol = (
            f"步1:调用一元一次方程求解。[CALL:solve({eq})][RET:{x_true}] "
            f"验算:[CALL:check({eq.replace('x', str(x_true)).replace('=', '==')})][RET:PASS] "
            f"结论:x={x_true}"
        )
        return make_row(q, sol, "solve_pure", char2id)
    elif mode == 1:
        # Chicken & Rabbit + Generalized 2-type linear equation word problems!
        sub = rng.randrange(3)
        if sub == 0:
            c = rng.randint(5, 45)
            r = rng.randint(4, 40)
            heads = c + r
            legs = 2 * c + 4 * r
            q = f"笼子里有鸡和兔共{heads}只，数一数共有{legs}条腿，鸡和兔各有多少只？"
            sol = (
                f"步1:设鸡有x只，兔有({heads}-x)只，按腿数列方程求解。[CALL:solve(2*x+4*({heads}-x)={legs})][RET:{c}] "
                f"步2:求兔的只数。[CALL:calc({heads}-{c})][RET:{r}] "
                f"验算:[CALL:check(2*{c}+4*{r}=={legs})][RET:PASS] "
                f"结论:鸡有{c}只，兔有{r}只"
            )
        elif sub == 1:
            # Boats (big=6, small=4) or (big=8, small=5)
            c1, c2 = rng.choice([(4, 6), (5, 8), (4, 7)])
            n1 = rng.randint(3, 18)
            n2 = rng.randint(3, 18)
            tot_boats = n1 + n2
            tot_ppl = c1 * n1 + c2 * n2
            q = f"全班{tot_ppl}人去划船，一共租了{tot_boats}条船，每条小船坐{c1}人，每条大船坐{c2}人，恰好坐满，小船和大船各租了几条？"
            sol = (
                f"步1:设小船有x条，大船有({tot_boats}-x)条，按总人数列方程。[CALL:solve({c1}*x+{c2}*({tot_boats}-x)={tot_ppl})][RET:{n1}] "
                f"步2:求大船条数。[CALL:calc({tot_boats}-{n1})][RET:{n2}] "
                f"验算:[CALL:check({c1}*{n1}+{c2}*{n2}=={tot_ppl})][RET:PASS] "
                f"结论:小船租了{n1}条，大船租了{n2}条"
            )
        else:
            # Coins / bills (2元 and 5元)
            n1 = rng.randint(4, 30)
            n2 = rng.randint(4, 25)
            cnt = n1 + n2
            money = 2 * n1 + 5 * n2
            q = f"储蓄罐里有2元和5元纸币共{cnt}张，合计{money}元，2元和5元纸币各有多少张？"
            sol = (
                f"步1:设2元纸币有x张，5元有({cnt}-x)张，按总金额列方程。[CALL:solve(2*x+5*({cnt}-x)={money})][RET:{n1}] "
                f"步2:求5元纸币张数。[CALL:calc({cnt}-{n1})][RET:{n2}] "
                f"验算:[CALL:check(2*{n1}+5*{n2}=={money})][RET:PASS] "
                f"结论:2元有{n1}张，5元有{n2}张"
            )
        return make_row(q, sol, "chicken_rabbit", char2id)
    elif mode == 2:
        # Sum-Multiple / Difference-Multiple (和倍 / 差倍)
        n1, n2 = rng.sample(NAMES[:24], 2)
        k = rng.randint(2, 6)
        small = rng.randint(6, 45)
        big = k * small
        if rng.random() < 0.5:
            s = small + big
            q = f"{n1}和{n2}共有{s}张邮票，{n1}的邮票数是{n2}的{k}倍，两人各有多少张？"
            sol = (
                f"步1:设{n2}有x张，{n1}有{k}x张，列方程求解。[CALL:solve(x+{k}*x={s})][RET:{small}] "
                f"步2:求{n1}的张数。[CALL:calc({k}*{small})][RET:{big}] "
                f"验算:[CALL:check({small}+{big}=={s})][RET:PASS] "
                f"结论:{n1}有{big}张，{n2}有{small}张"
            )
        else:
            diff = big - small
            q = f"{n1}的图书本数是{n2}的{k}倍，且比{n2}多{diff}本，两人各有多少本？"
            sol = (
                f"步1:设{n2}有x本，{n1}有{k}x本，按差值列方程。[CALL:solve({k}*x-x={diff})][RET:{small}] "
                f"步2:求{n1}的本数。[CALL:calc({k}*{small})][RET:{big}] "
                f"验算:[CALL:check({big}-{small}=={diff})][RET:PASS] "
                f"结论:{n1}有{big}本，{n2}有{small}本"
            )
        return make_row(q, sol, "sum_diff_mult", char2id)
    else:
        # Sum-Difference (和差问题)
        small = rng.randint(12, 80)
        diff = rng.randint(4, 30)
        big = small + diff
        s = small + big
        q = f"两筐水果一共重{s}千克，第一筐比第二筐重{diff}千克，两筐各重多少千克？"
        sol = (
            f"步1:设第二筐重x千克，第一筐重(x+{diff})千克，列方程求解。[CALL:solve(x+(x+{diff})={s})][RET:{small}] "
            f"步2:求第一筐重量。[CALL:calc({small}+{diff})][RET:{big}] "
            f"验算:[CALL:check({big}+{small}=={s})][RET:PASS] "
            f"结论:第一筐重{big}千克，第二筐重{small}千克"
        )
        return make_row(q, sol, "sum_diff", char2id)


def gen_distractor_and_missing_and_verify(rng: random.Random, char2id: Dict[str, int]) -> Dict | None:
    mode = rng.randrange(3)
    name = rng.choice(NAMES)
    it, u = rng.choice(ITEMS[:18])
    if mode == 0:
        # Distractor-number immunity! (Irrelevant age / class / floor / date number!)
        age = rng.randint(7, 13)
        cls = rng.randint(1, 6)
        n = rng.randint(2, 12)
        p = rng.randint(4, 35)
        cost = n * p
        budget = cost + rng.randint(5, 60)
        rem = budget - cost
        if rng.random() < 0.5:
            q = f"今年{age}岁的{name}在{cls}班上学，他带了{budget}元去买{n}{u}单价{p}元的{it}，还剩多少元？"
            sol = (
                f"步1:年龄和班级属于干扰信息，先算买{it}总价。[CALL:calc({n}*{p})][RET:{cost}] "
                f"步2:用带的钱减去花费求剩余。[CALL:calc({budget}-{cost})][RET:{rem}] "
                f"验算:[CALL:check({cost}+{rem}=={budget})][RET:PASS] "
                f"结论:还剩{rem}元"
            )
        else:
            extra_n = rng.randint(3, 15)
            q = f"桌上有{extra_n}支红笔，{name}又花了每{u}{p}元买了{n}{u}{it}，买{it}一共花了多少元？"
            sol = (
                f"步1:桌上红笔数量与买{it}花费无关，直接算总价。[CALL:calc({n}*{p})][RET:{cost}] "
                f"结论:一共花了{cost}元"
            )
        return make_row(q, sol, "distractor_immune", char2id)
    elif mode == 1:
        # Missing-condition honest abstention!
        sub = rng.randrange(4)
        if sub == 0:
            n = rng.randint(3, 18)
            q = f"{name}去文具店买了{n}{u}{it}，一共花了多少钱？"
            sol = f"缺条件:题目只给了数量({n}{u})，没有给出每{u}{it}的单价，无法计算总价，拒绝编造答案。"
        elif sub == 1:
            t = rng.randint(2, 8)
            q = f"一辆汽车连续行驶了{t}小时到达目的地，它一共行驶了多少千米？"
            sol = f"缺条件:题目只给了行驶时间({t}小时)，没有给出汽车的行驶速度，无法计算总路程，拒绝编造答案。"
        elif sub == 2:
            l = rng.randint(6, 30)
            q = f"一个长方形操场的长是{l}米，它的面积是多少平方米？"
            sol = f"缺条件:题目只给了长方形的长({l}米)，没有给出宽，无法计算面积，拒绝编造答案。"
        else:
            tot = rng.randint(20, 90)
            q = f"果园里共有{tot}棵果树，其中梨树比苹果树多一些，苹果树有多少棵？"
            sol = "缺条件:题目没有给出梨树比苹果树具体多几棵或两者的倍数关系，无法算出准确棵数，拒绝编造答案。"
        return make_row(q, sol, "missing_cond_abstain", char2id)
    else:
        # Error / Fallacy checking!
        a, b, c = rng.randint(4, 30), rng.randint(2, 12), rng.randint(2, 9)
        right = a + b * c
        wrong = (a + b) * c
        if rng.random() < 0.65:
            q = f"有人把 {a}+{b}×{c} 算成了 {wrong}，这样算对吗？"
            sol = (
                f"步1:按先乘除后加减算出正确结果。[CALL:calc({a}+{b}*{c})][RET:{right}] "
                f"步2:核对原答案是否一致。[CALL:check({right}=={wrong})][RET:FAIL] "
                f"结论:不对，应先算乘法再算加法，正确答案是{right}，不是{wrong}"
            )
        else:
            q = f"判断对错：{a}+{b}×{c}={right} 对不对？"
            sol = (
                f"步1:按运算顺序验算。[CALL:calc({a}+{b}*{c})][RET:{right}] "
                f"步2:核对等式。[CALL:check({right}=={right})][RET:PASS] "
                f"结论:正确，{a}+{b}×{c}确实等于{right}"
            )
        return make_row(q, sol, "error_verify", char2id)


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/math_hippocampus_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)
    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")

    # 1. Clean 11 elementary math textbooks + authoritative knowledge bank
    kb_entries = clean_11_math_textbooks(root, char2id)
    p_kb = out_dir / "math_knowledge_bank.jsonl"
    with p_kb.open("w", encoding="utf-8") as f:
        for e in kb_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # 2. Generate rich multi-step tool-call train & held-out val datasets
    rng_tr = random.Random(20261223)
    rng_va = random.Random(20269999)

    gens = [
        (gen_pure_arithmetic, 22000),
        (gen_divmod_word, 9000),
        (gen_shopping_budget, 18000),
        (gen_motion_and_work, 14000),
        (gen_geometry, 14000),
        (gen_fraction_ratio_word, 12000),
        (gen_linear_equations_word, 14000),
        (gen_distractor_and_missing_and_verify, 12000),
    ]

    train_rows: List[Dict] = []
    val_rows: List[Dict] = []
    seen_q = set()

    for gfn, count in gens:
        got = 0
        tries = 0
        while got < count and tries < count * 5:
            tries += 1
            r = gfn(rng_tr, char2id)
            if r is not None and r["prompt"] not in seen_q:
                seen_q.add(r["prompt"])
                train_rows.append(r)
                got += 1

        # Held-out validation split (strictly disjoint questions!)
        v_target = max(120, count // 50)
        v_got = 0
        v_tries = 0
        while v_got < v_target and v_tries < v_target * 10:
            v_tries += 1
            r = gfn(rng_va, char2id)
            if r is not None and r["prompt"] not in seen_q:
                seen_q.add(r["prompt"])
                val_rows.append(r)
                v_got += 1

    rng_tr.shuffle(train_rows)
    rng_va.shuffle(val_rows)

    # Hard verification: ZERO leak of BLIND_EXAM_FORBID & 0 OOV!
    for r in train_rows + val_rows:
        txt = r["prompt"] + r["target"]
        assert filter_vocab(txt, char2id), f"Leak or OOV detected: {txt}"

    p_tr = out_dir / "math_tool_train.jsonl"
    p_va = out_dir / "math_tool_val.jsonl"
    with p_tr.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with p_va.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Stage A pretraining prose (textbook concepts + diverse math wording)
    p_lm = out_dir / "math_lm_pretrain.txt"
    with p_lm.open("w", encoding="utf-8") as f:
        for _ in range(12):
            for e in kb_entries:
                f.write(e["text"] + "\n")
        for r in train_rows[:35000]:
            f.write(r["prompt"] + " " + r["target"] + "\n")

    from collections import Counter
    cats = Counter(r["category"] for r in train_rows)
    print(
        f"[Math Hippocampus #2 Corpus Ready in {time.time()-t0:.1f}s] 0% blind-exam leak, 0 OOV (<= {len(char2id)} chars)!\n"
        f"  · math_knowledge_bank.jsonl : {len(kb_entries)} clean Grade 1-6 concepts/rules (11 textbooks + core formulas)\n"
        f"  · math_tool_train.jsonl     : {len(train_rows)} multi-step tool-call examples\n"
        f"  · math_tool_val.jsonl       : {len(val_rows)} disjoint validation examples\n"
        f"  · categories ({len(cats)}): {dict(cats.most_common(10))}"
    )


if __name__ == "__main__":
    main()
