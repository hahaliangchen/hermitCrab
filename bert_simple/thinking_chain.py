"""Executable Multi-Anchor State-Transition Thinking Chain Engine (Pure CPU).

Turns natural Chinese reasoning questions into verifiable, bounded state transitions:
    s_0 = AnchorFence(question)
    s_t = Op_{a_t}(s_{t-1}, facts, book_passages)   [gated by goal anchor gravity!]
    y   = Decode(s_T)

Supported Thinking Operators (each returning transparent `thinking_steps`):
  1. EventWindowCollector   ("鸿门宴的人物有谁？" / "赤壁之战有哪些人物？")
  2. PostEraMentionFilter   ("后世谁提到过刘邦？" / "后人谁评价过项羽？")
  3. ChainRelay2Hop         ("鲧的孙子是谁？" / "启的祖父是谁？" / "禹的孙子是谁？")
  4. EntityContrastDiff     ("刘邦和项羽有什么不同？" / "苹果和香蕉有什么区别？")
  5. AnchoredStateTransition ("苹果吃起来怎么样？" / "病毒怎么防治？" / "压力导致什么？")
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter
from typing import Any

import jieba  # type: ignore
import jieba.posseg as pseg  # type: ignore
import numpy as np

from .multidomain_washer import CANONICAL_ALIASES, FastPOSNounGuard

jieba.setLogLevel(20)

# Dynasty baseline order (matches index_books_to_sqlite.py)
DYNASTY_INFO: list[tuple[int, str, tuple[str, ...]]] = [
    (1, "夏商", ("大禹", "禹", "鲧", "启", "商汤", "夏桀", "商纣")),
    (2, "西周春秋", ("周武王", "周公", "齐桓公", "晋文公", "楚庄王", "孔子", "孙武", "孙子", "伍子胥", "勾践", "管仲")),
    (3, "战国", ("商鞅", "苏秦", "张仪", "廉颇", "蔺相如", "白起", "赵襄子", "智伯瑶", "屈原", "荆轲", "孟尝君")),
    (4, "秦朝", ("秦始皇", "嬴政", "胡亥", "李斯", "蒙恬", "陈胜", "吴广", "赵高")),
    (5, "西汉", ("刘邦", "汉高祖", "汉王", "沛公", "项羽", "项籍", "韩信", "张良", "萧何", "彭越", "樊哙", "范增", "项伯", "项庄", "曹参", "陈平", "周勃", "文帝", "景帝", "汉武帝", "卫青", "霍去病", "司马迁", "张骞", "张耳", "英布", "吕后", "刘彻")),
    (6, "东汉", ("刘秀", "光武帝", "班超", "张衡", "王莽", "蔡伦", "董卓", "班昭", "马援", "邓禹")),
    (7, "三国", ("曹操", "刘备", "孙权", "诸葛亮", "周瑜", "关羽", "张飞", "司马懿", "曹丕", "吕布", "袁绍", "赵云", "荀彧", "郭嘉", "陆逊", "姜维", "曹植")),
    (8, "两晋南北朝", ("司马炎", "祖逖", "谢安", "刘裕", "萧道成", "侯景", "陶渊明", "王羲之", "苻坚", "拓跋宏", "孝文帝", "高欢", "宇文泰")),
    (9, "隋唐", ("杨坚", "隋炀帝", "杨广", "李渊", "李世民", "唐太宗", "武则天", "唐玄宗", "李隆基", "安禄山", "郭子仪", "魏征", "房玄龄", "杜如晦", "李白", "杜甫", "薛仁贵", "狄仁杰", "韩愈")),
    (10, "五代宋辽金元", ("赵匡胤", "宋太祖", "司马光", "王安石", "苏轼", "岳飞", "文天祥", "欧阳修", "范仲淹", "寇准", "包拯", "成吉思汗", "忽必烈", "朱熹", "辛弃疾", "陆游")),
    (11, "明清", ("朱元璋", "明太祖", "朱棣", "郑和", "戚继光", "张居正", "于谦", "海瑞", "刘伯温", "徐达", "康熙", "乾隆", "林则徐", "曾国藩")),
]

ENTITY_ERA: dict[str, tuple[int, str]] = {}
for _ord, _ename, _names in DYNASTY_INFO:
    for _n in _names:
        ENTITY_ERA[_n] = (_ord, _ename)

REVERSE_ALIASES: dict[str, list[str]] = {
    "刘邦": ["刘邦", "汉高祖", "汉王", "沛公", "刘季", "高祖"],
    "项羽": ["项羽", "项籍", "西楚霸王", "霸王", "项王"],
    "秦始皇": ["秦始皇", "嬴政", "始皇"],
    "禹": ["大禹", "禹", "夏禹"],
    "刘秀": ["刘秀", "光武帝"],
    "李世民": ["李世民", "唐太宗"],
    "朱元璋": ["朱元璋", "明太祖"],
    "曹操": ["曹操", "魏武帝", "曹孟德"],
    "诸葛亮": ["诸葛亮", "孔明", "卧龙"],
    "赵匡胤": ["赵匡胤", "宋太祖"],
}

NON_PERSON_NR = frozenset(
    "鸿门宴 鸿门 霸上 咸阳 关中 彭城 垓下 赤壁 官渡 淝水 汉中 楚军 汉军 秦军 齐军 赵军 魏军 "
    "大王 将军 皇帝 皇上 天子 诸侯 丞相 宰相 大夫 太子 公子 使者 士兵 百姓 众人 左右 英雄 豪杰 "
    "天下 国家 朝廷 历史 故事 典故 传说 时期 时代 如今 后世 后人 前人 古人 今人 世人 人们 大家 "
    "高祖 太宗 太祖 武帝 文帝 景帝 先主 后主 汉朝 秦朝 唐朝 宋朝 明朝 魏国 蜀国 吴国 楚国 汉国 "
    "齐国 赵国 燕国 韩国 秦国 西汉 东汉 三国 史记 汉书 资治通鉴 三十六计 孙子兵法 周易 "
    "项伯项庄 樊哙张良 刘邦项羽 楚汉 汉室 秦室 王室 项氏 刘氏 曹氏 司马氏 诸葛氏 司马 "
    "安坐 高兴 平安 胜利 成功 失败 明白 道理 计策 办法 主意 意见 事情 问题 时候 地方".split()
)

KNOWN_PERSONS: set[str] = set(ENTITY_ERA.keys()) | {
    "张良", "萧何", "韩信", "樊哙", "范增", "项伯", "项庄", "曹无伤", "靳彊", "纪信", "夏侯婴", "灌婴",
    "周昌", "陈平", "周勃", "曹参", "郦食其", "陆贾", "叔孙通", "蒯通", "英布", "彭越", "张耳", "陈余",
    "钟离昧", "龙且", "虞姬", "季布", "亚父", "王翦", "王贲", "李信", "蒙恬", "章邯", "司马欣", "董翳",
    "智伯瑶", "赵襄子", "魏桓子", "韩康子", "吴起", "庞涓", "孙膑", "田忌", "邹忌", "乐毅", "田单",
    "李牧", "廉颇", "蔺相如", "毛遂", "平原君", "信陵君", "春申君", "吕不韦", "荆轲", "高渐离", "樊於期",
    "程昱", "贾诩", "徐庶", "庞统", "马超", "黄忠", "魏延", "法正", "鲁肃", "吕蒙", "黄盖", "甘宁",
    "司马师", "司马昭", "邓艾", "钟会", "陈寿", "裴松之", "王导", "桓温", "刘牢之", "檀道济",
    "李靖", "秦琼", "程咬金", "尉迟恭", "长孙无忌", "褚遂良", "李密", "王世充", "窦建德", "姚崇", "宋璟",
    "张巡", "颜真卿", "李晟", "裴度", "黄巢", "朱温", "柴荣", "赵普", "曹彬", "狄青", "韩世忠", "秦桧",
    "辛弃疾", "陆游", "耶律楚材", "刘基", "常遇春", "胡惟庸", "蓝玉", "严嵩", "海瑞", "袁崇焕", "李自成",
}

# Sensory target bridge for everyday attribute hops (minimal top-cap sensory priors!)
TASTE_SENSORY_MAP: dict[str, str] = {
    "糖类": "甜味/清甜",
    "果糖": "甜味",
    "蔗糖": "甜味",
    "苹果酸": "微酸/酸甜",
    "柠檬酸": "酸味",
    "酸": "酸味",
    "水分": "多汁/脆爽",
    "纤维": "脆爽口感",
    "辣椒素": "辣味",
    "咖啡因": "微苦提神",
}


def _extract_persons_from_seg(seg_text: str) -> list[str]:
    """Extract clean canonical person names from a segmented sentence."""
    out: list[str] = []
    # Check known persons directly by substring/token first (highest precision!)
    raw_text = seg_text.replace(" ", "")
    for p in KNOWN_PERSONS:
        if len(p) >= 2 and p in raw_text:
            c = CANONICAL_ALIASES.get(p, p)
            if c not in NON_PERSON_NR:
                out.append(c)
    # Also supplement with jieba.posseg nr tags on tokens
    for tok in seg_text.split():
        if len(tok) < 2 or len(tok) > 4 or tok in NON_PERSON_NR:
            continue
        pseg.dt.check_initialized()
        flag = pseg.dt.word_tag_tab.get(tok)
        if flag == "nr":
            c = CANONICAL_ALIASES.get(tok, tok)
            if (
                c not in NON_PERSON_NR
                and c not in {"宝剑", "贺喜", "祝寿", "宗庙", "安抚", "承露盘", "仁德", "言辞", "折冲", "向东", "修武", "高雅", "巴结", "智慧", "文武"}
                and not any(c.endswith(s) for s in ("国", "朝", "军", "城", "山", "水", "州", "郡", "县", "王", "帝", "侯", "剑", "刀", "盘", "庙", "殿", "印", "年", "派", "氏", "族", "府", "宫"))
            ):
                out.append(c)
    return list(dict.fromkeys(out))


class MultiAnchorThinkingEngine:
    """Runs transparent, executable multi-anchor state transitions over SQLite facts & passages."""

    def __init__(self, conn: sqlite3.Connection, pos_guard: FastPOSNounGuard):
        self.conn = conn
        self.pos_guard = pos_guard

    def try_think(self, question: str) -> dict[str, Any] | None:
        t0 = time.perf_counter()

        # 1) 2-hop kinship ChainRelay ("鲧的孙子是谁？" / "启的祖父是谁？" / "禹的孙子是谁？")
        res = self._op_kinship_2hop(question, t0)
        if res is not None:
            return res

        # 2) Post-era chronological mention ("后世谁提到过刘邦？" / "后人谁评价过项羽？")
        res = self._op_post_era_mentions(question, t0)
        if res is not None:
            return res

        # 3) Event window person aggregation ("鸿门宴的人物有谁？" / "赤壁之战有哪些人？")
        res = self._op_event_window_persons(question, t0)
        if res is not None:
            return res

        # 4) Two-entity contrast / diff ("刘邦和项羽有什么不同？" / "苹果和病毒有什么区别？")
        res = self._op_entity_contrast(question, t0)
        if res is not None:
            return res

        # 5) Multi-anchor gravity state transition ("苹果吃起来怎么样？" / "电脑病毒怎么处理？")
        res = self._op_anchored_state_transition(question, t0)
        if res is not None:
            return res

        return None

    # ------------------------------------------------------------------
    # Op 1: 2-Hop Kinship ChainRelay (3x6 Anchor Bridge)
    # ------------------------------------------------------------------
    def _op_kinship_2hop(self, question: str, t0: float) -> dict[str, Any] | None:
        if not any(k in question for k in ("孙子", "祖父", "爷爷")):
            return None
        is_rev = ("祖父" in question or "爷爷" in question)
        cur = self.conn.cursor()
        for tok in jieba.cut(question):
            ent = CANONICAL_ALIASES.get(tok.strip(), tok.strip())
            if not self.pos_guard.is_clean_anchor(ent):
                continue
            if not is_rev:
                row = cur.execute(
                    "SELECT f1.subj, f1.obj, f2.obj, f1.sample, f2.sample "
                    "FROM facts f1 JOIN facts f2 ON f1.obj = f2.subj "
                    "WHERE f1.rel = '父子' AND f2.rel = '父子' AND f1.subj = ? AND f2.obj != f1.subj LIMIT 1",
                    (ent,),
                ).fetchone()
                if row:
                    steps = [
                        f"① 立锚点围栏：起点=[{ent}]，目标关系=[孙子 = 父子 ∘ 父子（二跳接力）]",
                        f"② 第 1 跳转移：{row[0]} ──[父子]──▶ 共同锚点【{row[1]}】（证据：{row[3]}）",
                        f"③ 经 3×6 锚点桥【{row[1]}】由客位跃迁为主位，执行第 2 跳：{row[1]} ──[父子]──▶ 【{row[2]}】（证据：{row[4]}）",
                        f"④ 命中目标区「二跳孙辈」→ 刹停输出：【{row[2]}】",
                    ]
                    return {
                        "answered": True,
                        "mode": "思考链 · 3×6多跳接力",
                        "domain": "跨行多跳推理",
                        "answer": f"{row[0]}的孙子是【{row[2]}】（{row[0]}之子为{row[1]}，{row[1]}之子为{row[2]}）。",
                        "thinking_steps": steps,
                        "terms": [row[0], row[1], row[2]],
                        "ms": (time.perf_counter() - t0) * 1000.0,
                    }
            else:
                row = cur.execute(
                    "SELECT f1.subj, f1.obj, f2.obj, f1.sample, f2.sample "
                    "FROM facts f1 JOIN facts f2 ON f1.obj = f2.subj "
                    "WHERE f1.rel = '父子' AND f2.rel = '父子' AND f2.obj = ? AND f1.subj != f2.obj LIMIT 1",
                    (ent,),
                ).fetchone()
                if row:
                    steps = [
                        f"① 立锚点围栏：起点=[{ent}]，目标关系=[祖父 = 父子⁻¹ ∘ 父子⁻¹（逆向二跳）]",
                        f"② 逆向第 1 跳：{row[2]} ◀──[父子]── 共同锚点【{row[1]}】（证据：{row[4]}）",
                        f"③ 经 3×6 锚点桥【{row[1]}】逆向跃迁，执行第 2 跳：{row[1]} ◀──[父子]── 【{row[0]}】（证据：{row[3]}）",
                        f"④ 命中目标区「二跳祖辈」→ 刹停输出：【{row[0]}】",
                    ]
                    return {
                        "answered": True,
                        "mode": "思考链 · 3×6逆向多跳",
                        "domain": "跨行多跳推理",
                        "answer": f"{row[2]}的祖父是【{row[0]}】（{row[2]}之父为{row[1]}，{row[1]}之父为{row[0]}）。",
                        "thinking_steps": steps,
                        "terms": [row[2], row[1], row[0]],
                        "ms": (time.perf_counter() - t0) * 1000.0,
                    }
        return None

    # ------------------------------------------------------------------
    # Op 2: Post-Era Chronological Mention Filter ("后世谁提到过刘邦？")
    # ------------------------------------------------------------------
    def _op_post_era_mentions(self, question: str, t0: float) -> dict[str, Any] | None:
        if not any(k in question for k in ("后世", "后人", "后来谁", "之后谁", "以后谁")):
            return None
        if not any(k in question for k in ("提", "说", "评价", "谈", "效仿", "比作", "学", "引用", "提及")):
            return None

        # Find target historical figure
        target = None
        for cand in sorted(ENTITY_ERA.keys(), key=len, reverse=True):
            if cand in question:
                target = CANONICAL_ALIASES.get(cand, cand)
                break
        if not target or target not in ENTITY_ERA:
            return None

        base_era, base_era_name = ENTITY_ERA[target]
        aliases = REVERSE_ALIASES.get(target, [target])
        steps = [
            f"① 立多锚点围栏：核心人物=[{target}]（含别名：{'/'.join(aliases[:4])}），时间约束=[后世: 朝代序 > {base_era}({base_era_name})]，目标=[后世提及人物]",
            f"② 查基准时间轴：确认「{target}」属于【{base_era_name}】(朝代序号 = {base_era})",
        ]

        cur = self.conn.cursor()
        like_clauses = " OR ".join("text LIKE ?" for _ in aliases)
        params: list[Any] = [base_era] + [f"%{a}%" for a in aliases]
        rows = cur.execute(
            f"SELECT book, line_no, era_order, era_name, text, seg FROM book_passages "
            f"WHERE era_order > ? AND ({like_clauses}) ORDER BY era_order ASC LIMIT 120",
            params,
        ).fetchall()

        if not rows:
            steps.append(f"③ 跨书扫描朝代 > {base_era_name} 的全部段落：命中 0 条 → 诚实拒答")
            return {
                "answered": False,
                "mode": "思考链 · 跨朝代时间过滤",
                "domain": "跨书时间轴推理",
                "answer": f"在我读过的书库里，暂未找到晚于{base_era_name}明确提到「{target}」的段落（诚实拒答）。",
                "thinking_steps": steps,
                "terms": [target, "后世"],
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # Collect genuinely LATER-ERA persons appearing in or right next to those passages!
        later_person_hits: dict[str, tuple[int, str, str, str]] = {}  # person -> (era_ord, era_name, provenance, quote)
        filtered_same_era = 0
        for book, lno, e_ord, e_name, txt, seg in rows:
            # Also pull immediate +-2 context lines in same book to catch who is speaking!
            ctx_rows = cur.execute(
                "SELECT text, seg FROM book_passages WHERE book = ? AND line_no BETWEEN ? AND ?",
                (book, max(1, lno - 2), lno + 1),
            ).fetchall()
            combined_seg = " ".join(r[1] for r in ctx_rows)
            persons = _extract_persons_from_seg(combined_seg)
            for p in persons:
                if p == target or p in aliases:
                    continue
                p_era = ENTITY_ERA.get(p)
                if p_era is None:
                    continue
                if p_era[0] <= base_era:
                    filtered_same_era += 1
                    continue  # Strictly filter out contemporaries & earlier figures!
                if p not in later_person_hits:
                    later_person_hits[p] = (p_era[0], p_era[1], f"{book}:L{lno}", txt[:70])

        steps.append(
            f"③ 跨书扫描朝代晚于「{base_era_name}」的提及段落：共捞出 {len(rows)} 条跨朝代段落，"
            f"已用时间围栏自动过滤掉 {filtered_same_era} 次同代/前代人物干扰"
        )

        if not later_person_hits:
            # Still report the exact later-era dynasties & passages found!
            era_summary = sorted({f"{r[3]}({r[0]}:L{r[1]})" for r in rows[:4]})
            steps.append(f"④ 虽未锁定具体说话人专名，但找到了后世史书评论段落：{', '.join(era_summary)}")
            return {
                "answered": True,
                "mode": "思考链 · 跨朝代时间过滤",
                "domain": "跨书时间轴推理",
                "answer": f"后世史书在以下段落提到了{target}：{'；'.join(r[4][:55] + f'（{r[0]}·{r[3]}）' for r in rows[:3])}",
                "thinking_steps": steps,
                "terms": [target, "后世"],
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        ordered = sorted(later_person_hits.items(), key=lambda kv: kv[1][0])
        names_str = "、".join(f"{p}({info[1]})" for p, info in ordered[:8])
        evidence_lines = [f"· {p}（{info[1]}，{info[2]}）：「{info[3]}…」" for p, info in ordered[:4]]
        steps.append(f"④ 累加归集并通过时间约束验证，锁定 {len(ordered)} 位后世人物 → 刹停汇总输出")

        return {
            "answered": True,
            "mode": f"思考链 · 跨朝代时间过滤({len(ordered)}位后世人物)",
            "domain": "跨书时间轴推理",
            "answer": f"在我的书库里，晚于{base_era_name}提到过{target}的后世人物有：{names_str}。\n" + "\n".join(evidence_lines),
            "thinking_steps": steps,
            "terms": [target, "后世"] + [p for p, _ in ordered[:5]],
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    # ------------------------------------------------------------------
    # Op 3: Event Window Person Aggregation ("鸿门宴的人物有谁？")
    # ------------------------------------------------------------------
    def _op_event_window_persons(self, question: str, t0: float) -> dict[str, Any] | None:
        if not any(k in question for k in ("人物", "有谁", "哪些人", "都有谁", "参与者", "主角")):
            return None
        if any(k in question for k in ("孙子", "祖父", "后世", "不同", "区别")):
            return None

        cleaned = re.sub(r"(的人物|人物|有谁|都有谁|有哪些人|哪些人|主角|参与者|是谁|是|的|里|中|上|？|\?)", " ", question)
        cur = self.conn.cursor()

        # Prefer intact unsplit event phrase if it directly exists in book_passages (e.g. "三家分晋", "鸿门宴", "赤壁之战")
        raw_spans = [s.strip() for s in re.findall(r"[\u4e00-\u9fff]{2,8}", cleaned) if s.strip() not in {"什么", "怎么", "请问", "告诉", "一下"}]
        event_kw = ""
        for span in sorted(raw_spans, key=len, reverse=True):
            if cur.execute("SELECT 1 FROM book_passages WHERE text LIKE ? LIMIT 1", (f"%{span}%",)).fetchone():
                event_kw = span
                break
        if not event_kw:
            event_cands = [w.strip() for w in jieba.cut(cleaned) if len(w.strip()) >= 2]
            event_cands = [w for w in event_cands if w not in {"什么", "怎么", "请问", "告诉", "一下"}]
            if not event_cands:
                return None
            event_kw = max(event_cands, key=len)

        # Step 1: Coarse sparse locate across all books (ZERO "title must be at col 0" heuristic!)
        raw_anchors = cur.execute(
            "SELECT book, line_no, era_order, text FROM book_passages WHERE text LIKE ? "
            "ORDER BY CASE WHEN book IN ('史记','二十五史','资治通鉴','中华成语典故') THEN 0 ELSE 1 END, book, line_no LIMIT 32",
            (f"%{event_kw}%",),
        ).fetchall()
        if not raw_anchors:
            return None

        # Deduplicate anchors that are within 25 lines of each other in the same book
        cand_windows: list[dict[str, Any]] = []
        for b, lno, eo, txt in raw_anchors:
            if any(w["book"] == b and abs(w["line_no"] - lno) <= 25 for w in cand_windows):
                continue
            win_rows = cur.execute(
                "SELECT line_no, text, seg FROM book_passages WHERE book = ? AND line_no BETWEEN ? AND ?",
                (b, max(1, lno - 4), lno + 60),
            ).fetchall()
            # Build local bag-of-persons + content tokens for Passage Cohesion Attention
            tok_counter: Counter = Counter()
            line_persons: list[tuple[int, list[str]]] = []
            for wlno, wtxt, wseg in win_rows:
                ps = _extract_persons_from_seg(wseg)
                line_persons.append((wlno, ps))
                for p in ps:
                    tok_counter[p] += 2
                for t in wseg.split():
                    if len(t) >= 2:
                        tok_counter[t] += 1
            cand_windows.append(
                {
                    "book": b,
                    "line_no": lno,
                    "era": eo,
                    "rows": win_rows,
                    "line_persons": line_persons,
                    "bag": tok_counter,
                }
            )
            if len(cand_windows) >= 16:
                break

        # Step 2: IDF-Weighted Person-Cast Passage Self-Attention + Narrative Focus Gate
        # (1) Compares IDF-weighted person casts across candidate windows so unrelated chapters
        #     (e.g. 韩信拜将 mentioning 鸿门宴 in passing) cannot glue onto the event via ubiquitous tokens.
        # (2) Penalizes boilerplate/TOC blurbs (scattered across many dynasties, low cast repetition, or copy-paste clones).
        K = len(cand_windows)
        if K >= 2:
            # Build person-only bag per window + narrative focus score (high cast concentration, low era scatter)
            p_bags: list[Counter] = []
            narrative_focus = np.zeros(K, dtype=np.float64)
            for idx_w, cw in enumerate(cand_windows):
                pb: Counter = Counter()
                eras_seen: set[int] = set()
                for _, ps in cw["line_persons"]:
                    for p in ps:
                        pb[p] += 1
                        if p in ENTITY_ERA:
                            eras_seen.add(ENTITY_ERA[p][0])
                p_bags.append(pb)
                top5_cnt = sum(c for _, c in pb.most_common(5))
                distinct_p = max(len(pb), 1)
                # Real story window: few core characters repeating many times in 1-2 eras.
                # Preface/TOC blurb: dozens of emperors from 5+ eras each mentioned once, or ASCII cover text!
                ascii_ratio = sum(1 for _, wtxt, _ in cw["rows"][:6] for ch in wtxt if ord(ch) < 128 and ch.isalpha()) / (
                    sum(len(wtxt) for _, wtxt, _ in cw["rows"][:6]) + 1.0
                )
                cast_density = top5_cnt / (distinct_p + 3.0)
                era_penalty = 1.0 / (1.0 + 0.55 * max(0, len(eras_seen) - 2))
                cover_penalty = 0.20 if ascii_ratio > 0.12 else 1.0
                narrative_focus[idx_w] = cast_density * era_penalty * cover_penalty

            doc_freq: Counter = Counter()
            for pb in p_bags:
                for p in pb.keys():
                    doc_freq[p] += 1

            def _idf_person_cos(c1: Counter, c2: Counter) -> float:
                common = set(c1.keys()) & set(c2.keys())
                if not common:
                    return 0.0
                def wt(c: Counter, t: str) -> float:
                    # Sublinear TF * sharp IDF: ubiquitous era hubs (appearing in almost all windows) get lower weight
                    # than event-specific cast members (like 项伯/樊哙/范增/项庄 or 周瑜/鲁肃/诸葛亮)!
                    idf = math.log((K + 1.0) / (doc_freq[t] + 0.5)) + 0.15
                    return math.log1p(c[t]) * idf
                dot = sum(wt(c1, t) * wt(c2, t) for t in common)
                n1 = math.sqrt(sum(wt(c1, t) ** 2 for t in c1))
                n2 = math.sqrt(sum(wt(c2, t) ** 2 for t in c2))
                return dot / (n1 * n2 + 1e-12)

            sim_mat = np.zeros((K, K), dtype=np.float64)
            for i in range(K):
                for j in range(K):
                    if i != j:
                        s = _idf_person_cos(p_bags[i], p_bags[j])
                        # Defuse boilerplate echo-chambers (e.g. identical publisher blurbs across volumes of the same book)
                        if cand_windows[i]["book"] == cand_windows[j]["book"] and narrative_focus[i] < 0.8 and narrative_focus[j] < 0.8:
                            s *= 0.25
                        sim_mat[i, j] = s

            kw_density = np.array(
                [sum(1 for _, wtxt, _ in cw["rows"] if event_kw in wtxt) for cw in cand_windows],
                dtype=np.float64,
            )
            nf_norm = narrative_focus / (float(np.max(narrative_focus)) + 1e-12)
            cohesion = np.array(
                [float(np.mean(np.sort(sim_mat[i])[-min(3, K - 1) :])) for i in range(K)],
                dtype=np.float64,
            ) * (0.45 + 0.55 * nf_norm) * (0.75 + 0.25 * np.minimum(kw_density, 3.0) / 3.0)
            # When all pairwise sims are tiny (e.g. only 1 true narrative window among blurbs), fall back cleanly to narrative_focus!
            if float(np.max(cohesion)) < 0.12:
                cohesion = nf_norm * (0.75 + 0.25 * np.minimum(kw_density, 3.0) / 3.0)
            max_coh = float(np.max(cohesion))
            attn_pass = np.exp((cohesion - max_coh) * 9.0)
            attn_pass /= float(np.sum(attn_pass)) + 1e-12
            keep_mask = [cohesion[i] >= max(0.18, max_coh * 0.54) for i in range(K)]
            if not any(keep_mask):
                keep_mask[int(np.argmax(cohesion))] = True
        else:
            attn_pass = np.array([1.0], dtype=np.float64)
            keep_mask = [True]

        kept_windows = [(cand_windows[i], float(attn_pass[i])) for i in range(K) if keep_mask[i]]
        dropped_windows = [f"《{cand_windows[i]['book']}》L{cand_windows[i]['line_no']}" for i in range(K) if not keep_mask[i]]

        # Step 3: Entity-to-Entity Interaction Self-Attention (m x m matrix: who actually interacts on stage!)
        # Uses sublinear log(1 + tf) per window so one bursty side-character cannot drown out steady cast members!
        entity_score: Counter = Counter()
        entity_win_sets: dict[str, set[int]] = {}
        co_occur: Counter = Counter()
        scanned_lines = 0
        era_votes = Counter(w["era"] for w, _ in kept_windows if w["era"] > 0)
        primary_era = era_votes.most_common(1)[0][0] if era_votes else 0

        for w_idx, (win, p_attn) in enumerate(kept_windows):
            l_anchor = win["line_no"]
            lp = win["line_persons"]
            scanned_lines += len(lp)
            win_ent_tf: Counter = Counter()
            for idx_l, (wlno, ps) in enumerate(lp):
                if not ps:
                    continue
                clean_ps = [p for p in ps if not (primary_era > 0 and p in ENTITY_ERA and ENTITY_ERA[p][0] > primary_era)]
                if not clean_ps:
                    continue
                dist_w = math.exp(-abs(wlno - l_anchor) / 48.0)
                for p in clean_ps:
                    win_ent_tf[p] += dist_w
                    entity_win_sets.setdefault(p, set()).add(w_idx)
                neighbor_ps = list(clean_ps)
                if idx_l + 1 < len(lp):
                    for np_p in lp[idx_l + 1][1]:
                        if not (primary_era > 0 and np_p in ENTITY_ERA and ENTITY_ERA[np_p][0] > primary_era):
                            neighbor_ps.append(np_p)
                uniq_n = list(dict.fromkeys(neighbor_ps))
                for i_a in range(len(uniq_n)):
                    for i_b in range(i_a + 1, len(uniq_n)):
                        a, b = uniq_n[i_a], uniq_n[i_b]
                        co_occur[(a, b)] += dist_w * (0.45 + p_attn)
                        co_occur[(b, a)] += dist_w * (0.45 + p_attn)
            for p, tf in win_ent_tf.items():
                # Sublinear log-TF per window weighted by Stage-A passage attention!
                entity_score[p] += math.log1p(tf) * (0.45 + p_attn)

        cand_ents = [p for p, _ in entity_score.most_common(24)]
        if not cand_ents:
            return None
        m = len(cand_ents)
        ent_idx = {p: i for i, p in enumerate(cand_ents)}

        A = np.zeros((m, m), dtype=np.float64)
        for (a, b), wt in co_occur.items():
            if a in ent_idx and b in ent_idx:
                A[ent_idx[a], ent_idx[b]] += wt
        # Sublinear interaction matrix so high-frequency hubs don't starve supporting cast edges
        A_log = np.log1p(A)
        n_kept = max(len(kept_windows), 1)
        win_coverage = np.array([len(entity_win_sets.get(p, set())) / n_kept for p in cand_ents], dtype=np.float64)
        u = np.array([entity_score[p] for p in cand_ents], dtype=np.float64) * (0.20 + 0.80 * win_coverage)
        u_norm = u / (float(np.sum(u)) + 1e-12)
        deg = np.sum(A_log, axis=1)

        A_norm = A_log / (deg[:, None] + 1e-6)
        w = u_norm.copy()
        for _ in range(5):
            w = 0.62 * (A_norm.T @ w) + 0.38 * u_norm
            w /= float(np.sum(w)) + 1e-12

        # Single post-convergence attention gate: cross-window consensus + multi-peer interaction
        distinct_peers = np.sum(A > 0.15, axis=1)
        peer_gate = np.minimum(1.0, distinct_peers / 3.0)
        w = w * (0.20 + 0.80 * peer_gate) * (0.20 + 0.80 * win_coverage)
        w /= float(np.sum(w)) + 1e-12

        ranked = sorted([(float(w[i]), cand_ents[i], int(distinct_peers[i]), int(len(entity_win_sets.get(cand_ents[i], set())))) for i in range(m)], reverse=True)
        min_wins = 2 if n_kept >= 3 else 1
        protagonists = [
            (pct, p, peers)
            for pct, p, peers, wc in ranked
            if pct >= 0.032 and wc >= min_wins and (peers >= 2 or len(ranked) <= 4)
        ][:8]
        if not protagonists:
            protagonists = [(pct, p, peers) for pct, p, peers, _ in ranked[:5]]
        pruned_bystanders = [(pct, p) for pct, p, _, _ in ranked if p not in {x[1] for x in protagonists}][:4]

        top_names = [p for _, p, _ in protagonists]
        share_str = "、".join(f"{p}({pct*100:.1f}%)" for pct, p, _ in protagonists)
        used_books = "·".join(dict.fromkeys(w["book"] for w, _ in kept_windows))
        win_refs = "、".join(f"《{w['book']}》L{w['line_no']}" for w, _ in kept_windows[:3])

        steps = [
            f"① 稀疏粗定位：先用事件锚点 [{event_kw}] 捞出 {K} 个候选段落窗（不盲目全局注意，只框定候选池）",
            f"② 段落内聚自注意力去脏：自动聚焦高内聚核心窗（{win_refs}）"
            + (f"，自动压低并剔除 {len(dropped_windows)} 处离群串章噪声（如 {'、'.join(dropped_windows[:3])}）" if dropped_windows else ""),
            f"③ {m}×{m} 实体交互自注意力校验主角占比：{share_str}",
        ]
        if pruned_bystanders:
            steps.append(
                f"④ 自注意力踢出低互动路人：✗ 剪枝 {'、'.join(f'{p}({pct*100:.1f}%)' for pct, p in pruned_bystanders)} → 刹停输出"
            )
        else:
            steps.append(f"④ 注意力分布收敛清晰 → 刹停输出 {len(top_names)} 位核心人物")

        return {
            "answered": True,
            "mode": f"思考链 · 自注意力主角校验({len(top_names)}人)",
            "domain": used_books,
            "answer": f"「{event_kw}」的核心人物（按事件内交互注意力占比排序）：{share_str}。（依据：{win_refs} 等 {scanned_lines} 行）",
            "thinking_steps": steps,
            "terms": [event_kw] + top_names[:6],
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    # ------------------------------------------------------------------
    # Op 4: Two-Entity Contrast / Diff ("刘邦和项羽有什么不同？")
    # ------------------------------------------------------------------
    def _op_entity_contrast(self, question: str, t0: float) -> dict[str, Any] | None:
        if not any(k in question for k in ("不同", "区别", "差异", "对比", "相比")):
            return None
        cleaned_cmp = re.sub(r"(有什么|有哪些|有啥|之间|到底|请问|的不同|的区别|的差异|不同|区别|差异|对比|相比|？|\?)", " ", question)
        m = re.search(r"([\u4e00-\u9fff]{1,5})[和与跟同]([\u4e00-\u9fff]{1,5})", cleaned_cmp)
        if not m:
            return None
        a_raw, b_raw = m.group(1), m.group(2)
        # Trim trailing question glue
        for suf in ("有", "在", "之间", "的"):
            if b_raw.endswith(suf) and len(b_raw) > 1:
                b_raw = b_raw[:-len(suf)]
        ent_a = CANONICAL_ALIASES.get(a_raw, a_raw)
        ent_b = CANONICAL_ALIASES.get(b_raw, b_raw)
        if ent_a == ent_b:
            return None

        cur = self.conn.cursor()
        fa = cur.execute(
            "SELECT subj, rel, obj, freq, domains FROM facts WHERE subj = ? OR obj = ? ORDER BY freq DESC LIMIT 20",
            (ent_a, ent_a),
        ).fetchall()
        fb = cur.execute(
            "SELECT subj, rel, obj, freq, domains FROM facts WHERE subj = ? OR obj = ? ORDER BY freq DESC LIMIT 20",
            (ent_b, ent_b),
        ).fetchall()
        if not fa and not fb:
            return None

        dom_a = sorted({d for r in fa for d in r[4].split("·") if d})
        dom_b = sorted({d for r in fb for d in r[4].split("·") if d})
        rel_a = {f"{r[1]}→{r[2]}" if r[0] == ent_a else f"被{r[0]}{r[1]}" for r in fa[:8]}
        rel_b = {f"{r[1]}→{r[2]}" if r[0] == ent_b else f"被{r[0]}{r[1]}" for r in fb[:8]}
        shared = sorted(rel_a & rel_b)
        only_a = [f"{r[0]}{r[1]}{r[2]}" for r in fa[:4]]
        only_b = [f"{r[0]}{r[1]}{r[2]}" for r in fb[:4]]

        steps = [
            f"① 立双锚点围栏：实体A=[{ent_a}]，实体B=[{ent_b}]，目标算子=[找不同（交集+差集）]",
            f"② 拉取关系树枝：{ent_a} 命中 {len(fa)} 条高置信事实（领域：{'/'.join(dom_a[:3]) or '未知'}）；{ent_b} 命中 {len(fb)} 条（领域：{'/'.join(dom_b[:3]) or '未知'}）",
            f"③ 执行集合求交与求差：共同特征 {len(shared)} 项，各自独有关系特征已分离",
            "④ 刹停并结构化对比输出",
        ]
        parts = []
        if shared:
            parts.append(f"【共同点】均涉及：{'、'.join(shared[:4])}")
        if only_a:
            parts.append(f"【{ent_a} 特征】{'；'.join(only_a[:3])}")
        if only_b:
            parts.append(f"【{ent_b} 特征】{'；'.join(only_b[:3])}")
        return {
            "answered": True,
            "mode": "思考链 · 双锚点找不同对比",
            "domain": "跨空间对比推理",
            "answer": "\n".join(parts),
            "thinking_steps": steps,
            "terms": [ent_a, ent_b],
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    # ------------------------------------------------------------------
    # Op 5: Multi-Anchor Gravity State Transition ("苹果吃起来怎么样？")
    # ------------------------------------------------------------------
    def _op_anchored_state_transition(self, question: str, t0: float) -> dict[str, Any] | None:
        # Trigger on taste/sensation/effect chain questions where 1-2 hop state transition is needed!
        goal_kind = None
        goal_label = ""
        target_domains: set[str] = set()
        target_rels: set[str] = set()

        if any(k in question for k in ("吃起来", "味道", "口感", "甜不甜", "酸不酸")):
            goal_kind = "taste"
            goal_label = "味道/口感"
            target_domains = {"生活日常", "科学教育", "医疗健康"}
            target_rels = {"富含", "含有", "包含"}
        elif any(k in question for k in ("导致什么", "引起什么", "有什么危害")):
            goal_kind = "effect"
            goal_label = "后果/影响"
            target_rels = {"导致", "引起", "造成", "引发", "产生"}

        if not goal_kind:
            return None

        cleaned = re.sub(r"(吃起来|怎么样|什么味道|味道|口感|甜不甜|酸不酸|导致什么|引起什么|有什么危害|？|\?)", " ", question)
        toks = [CANONICAL_ALIASES.get(w.strip(), w.strip()) for w in jieba.cut(cleaned) if w.strip()]
        start_ent = next((t for t in toks if self.pos_guard.is_clean_anchor(t)), None)
        if not start_ent:
            return None

        cur = self.conn.cursor()
        out_edges = cur.execute(
            "SELECT subj, rel, obj, freq, domains FROM facts WHERE subj = ? ORDER BY freq DESC LIMIT 15",
            (start_ent,),
        ).fetchall()
        if not out_edges:
            return None

        steps = [f"① 立多锚点引力围栏：起点锚点 s₀=[{start_ent}]，目标引力锚点 g=[{goal_label}]"]
        accepted = []
        blocked = []
        for s, r, o, freq, doms in out_edges:
            dset = set(doms.split("·"))
            in_rel = r in target_rels
            in_dom = (not target_domains) or bool(dset & target_domains)
            if in_rel and in_dom:
                accepted.append((s, r, o, freq, doms))
            else:
                blocked.append(f"{s}-{r}->{o}[{doms.split('·')[0]}]")

        if blocked:
            steps.append(f"② 方向盘拦截偏离目标「{goal_label}」的跑题分支：✗ 剪枝 {'、'.join(blocked[:3])}")

        if not accepted:
            return None

        if goal_kind == "taste":
            hop1_str = "、".join(f"{r}{o}" for _, r, o, _, _ in accepted[:4])
            steps.append(f"③ 第 1 跳状态转移（朝目标引力推进）：{start_ent} ──▶ {hop1_str}")
            # Hop 2: map chemical/constituent state -> sensory taste via top-cap sensory prior!
            tastes = []
            for _, _, o, _, _ in accepted:
                for ck, tv in TASTE_SENSORY_MAP.items():
                    if ck in o and tv not in tastes:
                        tastes.append(tv)
            if tastes:
                steps.append(f"④ 第 2 跳感官基类映射：成分({', '.join(o for _, _, o, _, _ in accepted[:4])}) ──▶ 口感【{'、'.join(tastes)}】 → 落入目标区，精准刹停！")
                ans = f"{start_ent}吃起来偏向【{'、'.join(tastes)}】（因为{start_ent}{hop1_str}）。"
            else:
                steps.append("④ 到达成分层（无更多口感映射）→ 刹停输出已知成分")
                ans = f"根据已知成分推演，{start_ent}{hop1_str}。"
            return {
                "answered": True,
                "mode": "思考链 · 多锚点状态转移",
                "domain": "生活日常·感官推演",
                "answer": ans,
                "thinking_steps": steps,
                "terms": [start_ent, goal_label],
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # goal_kind == "effect": 1-2 hop causal chain!
        hop1_objs = [o for _, _, o, _, _ in accepted[:4]]
        steps.append(f"③ 第 1 跳因果推进：{start_ent} ──[导致/引起]──▶ {'、'.join(hop1_objs)}")
        # Try 2nd hop from the strongest effect!
        hop2 = cur.execute(
            "SELECT subj, rel, obj, freq FROM facts WHERE subj = ? AND rel IN ('导致','引起','造成','治疗','缓解') AND obj != ? ORDER BY freq DESC LIMIT 2",
            (hop1_objs[0], start_ent),
        ).fetchall()
        if hop2:
            steps.append(f"④ 第 2 跳因果延展：{hop2[0][0]} ──[{hop2[0][1]}]──▶ {hop2[0][2]} → 到达步数限度，刹停输出")
            ans = f"{start_ent}容易导致/引起：{'、'.join(hop1_objs)}；进一步可能关联「{hop2[0][0]}{hop2[0][1]}{hop2[0][2]}」。"
        else:
            steps.append("④ 命中目标区「后果/影响」→ 刹停输出")
            ans = f"{start_ent}容易导致/引起：{'、'.join(hop1_objs)}。"
        return {
            "answered": True,
            "mode": "思考链 · 因果状态转移",
            "domain": accepted[0][4],
            "answer": ans,
            "thinking_steps": steps,
            "terms": [start_ent, goal_label] + hop1_objs[:2],
            "ms": (time.perf_counter() - t0) * 1000.0,
        }
