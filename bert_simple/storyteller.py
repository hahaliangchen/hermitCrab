"""Three-Organ Storyteller Engine (Pure CPU, Grounded in Real Books + C3/Commonsense RAG + Organ 3「感」).

Supports:
  1. Specific classic / topic stories: "讲个负荆请罪的故事" / "讲个鸿门宴的故事" / "讲个田忌赛马" / "讲个关于勇气的 story"
  2. Genre / mood stories: "讲个睡前故事" / "讲个哲理故事" / "讲个历史故事" / "讲个成语故事" / "随便讲个故事"
  3. Seamless multi-turn story continuation: "接着讲" / "后来呢？" / "结局呢？" (advances the exact same story arc!)
  4. Non-repeating new story switching: "再讲一个" / "换个故事" (refractory skips told stories)

Architecture:
  - Organ 1 (FFN-First): Locates the true narrative start via B-tree indexes (`book_token_index` / `rag_token_index`).
  - Organ 2 (Local Filter): Strips TOC headers, dictionary metadata (`【词义】【出处】`), and OCR figure captions;
    extracts a continuous, complete narrative arc (220-380 chars) without mid-sentence cuts.
  - Organ 3 (「感」Force Voice): Measures Time/Space/Emotion force of the plot and wraps it with a live
    3D Taste-driven opening & closing reflection (说书品史味 / 老友茶话味 / 冷峻犀利味 / 理性克制味)!
"""

from __future__ import annotations

import random
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import jieba  # type: ignore

from .sensory_expression import SensoryExpressionOrgan
from .thinking_chain import KNOWN_PERSONS

jieba.setLogLevel(20)

# Curated clean classic story pool for open-ended "讲个历史/成语故事" (guarantees crisp real chapters!)
CLASSIC_STORY_POOL: list[tuple[str, str]] = [
    ("负荆请罪", "二十五史"),
    ("田忌赛马", "史记"),
    ("鸿门宴", "二十五史"),
    ("卧薪尝胆", "中华成语典故"),
    ("围魏救赵", "三十六计"),
    ("草船借箭", "中华成语典故"),
    ("完璧归赵", "史记"),
    ("破釜沉舟", "中华成语典故"),
    ("纸上谈兵", "中华成语典故"),
    ("四面楚歌", "中华成语典故"),
    ("背水一战", "中华成语典故"),
    ("三顾茅庐", "中华成语典故"),
    ("毛遂自荐", "史记"),
    ("指鹿为马", "中华成语典故"),
    ("商鞅变法", "史记"),
    ("望梅止渴", "中华成语典故"),
]


@dataclass
class ActiveStoryCursor:
    title: str
    kind: str  # "book" | "rag"
    book: str = ""
    next_line: int = 0
    end_line: int = 0
    rag_source: str = ""
    part_no: int = 1
    finished: bool = False


class StorytellerEngine:
    """Delivers complete, multi-part, non-repeating stories sculpted by Organ 3「感」."""

    def __init__(self, conn: sqlite3.Connection, sense_organ: SensoryExpressionOrgan):
        self.conn = conn
        self.sense_organ = sense_organ
        self.active_story: ActiveStoryCursor | None = None
        self.told_titles: set[str] = set()

    def reset(self) -> None:
        self.active_story = None
        self.told_titles.clear()

    def is_story_request(self, q: str) -> bool:
        if any(k in q for k in ("讲个故事", "说个故事", "听故事", "讲故事", "再讲一个", "换个故事", "再来一个故事", "睡前故事", "哲理故事", "历史故事", "成语故事", "童话故事", "寓言故事", "励志故事", "生活故事")):
            return True
        if re.search(r"(讲|说|来)(一个|个|一段|段).{1,12}(的故事|故事)", q):
            return True
        if re.search(r"(讲讲|讲个|说说|来个)(负荆请罪|田忌赛马|鸿门宴|卧薪尝胆|围魏救赵|草船借箭|完璧归赵|破釜沉舟|纸上谈兵|四面楚歌|背水一战|三顾茅庐|毛遂自荐|指鹿为马|望梅止渴|空城计)", q):
            return True
        return False

    def _is_clean_narrative_line(self, txt: str) -> bool:
        t = txt.strip()
        if len(t) < 10 or len(t) > 220:
            return False
        if t.count("◎") >= 2 or "【【" in t or "REFLECTIONS" in t or "出版社" in t:
            return False
        if any(m in t for m in ("【用计范例】", "【兵法范例】", "兵法宝典", "目录下", "【词义】", "【用法】", "【出处】", "【译文】", "这则成语出自", "这个成语出自", "这个成语的意思", "陶俑", "骑马俑", "三孔布", "拓片", "绢画", "印及印文", "战国时期的古玉", "常备军的构成")):
            return False
        if t.count("【") >= 2 or len(re.findall(r"\d{2,3}", t)) >= 4:
            return False
        return True

    def _clean_line(self, txt: str, title: str = "") -> str:
        t = txt.strip()
        # Strip leading OCR museum/illustration captions glued before the chapter title
        if title and title in t:
            idx = t.find(title)
            if 0 < idx <= 28:
                t = t[idx + len(title) :].lstrip(" ：:，,。】」")
            elif idx == 0 and len(t) > len(title) + 6:
                t = t[len(title) :].lstrip(" ：:，,。】」")
        t = re.sub(r"^【典故】", "", t).strip()
        t = re.sub(r"^.*?(遗址|复原图|器皿|陶俑|大瓦当|金鼎|酒壶|壁画)[^\u3002。]{0,6}", "", t).strip()
        return t

    def _find_book_story_start(self, topic: str, preferred_book: str = "") -> tuple[str, int] | None:
        """Locate the genuine narrative chapter opening (NOT a TOC or dictionary header!) in book_passages."""
        cur = self.conn.cursor()
        # Search using fast B-tree index if available, fallback to LIKE
        rows = cur.execute(
            "SELECT book, line_no, text FROM book_passages WHERE text LIKE ? "
            "ORDER BY CASE WHEN book = ? THEN 0 WHEN book IN ('二十五史','史记','资治通鉴','中华成语典故','三十六计') THEN 1 ELSE 2 END, line_no LIMIT 20",
            (f"%{topic}%", preferred_book),
        ).fetchall()
        if not rows:
            return None

        best_candidate: tuple[int, str, int] | None = None
        for b, lno, txt in rows:
            if len(txt) > 240 or txt.count("◎") >= 2 or "【【" in txt or "【用计范例】" in txt or "【兵法范例】" in txt:
                continue
            # Check the next 12 lines to verify this anchor actually leads into a real narrative story!
            win = cur.execute(
                "SELECT line_no, text FROM book_passages WHERE book = ? AND line_no BETWEEN ? AND ? ORDER BY line_no ASC",
                (b, lno, lno + 14),
            ).fetchall()
            # If the anchor is a `中华成语典故` header (`【词义】`), jump forward to its `【典故】` line!
            start_lno = lno
            has_diangu = False
            for wlno, wtxt in win[:8]:
                if "【典故】" in wtxt:
                    start_lno = wlno
                    has_diangu = True
                    break
            body_lines = [
                wtxt for wlno, wtxt in win
                if wlno >= start_lno and self._is_clean_narrative_line(wtxt)
            ]
            body_chars = sum(len(x) for x in body_lines)
            if body_chars < 110:
                continue
            # Strong chapter-opening priority: true story heading (starts with topic or 【典故】) beats casual mentions!
            pos_t = txt.find(topic)
            is_true_heading = (pos_t == 0) or (0 < pos_t <= 16 and not any(x in txt[:pos_t] for x in ("，", "。", "《", "记载")))
            title_bonus = 1500 if is_true_heading else (1100 if has_diangu else 0)
            # Penalize picture captions ("《史记》记载..." / "壁画")
            if "记载" in txt or "壁画" in txt or "复原图" in txt:
                title_bonus -= 600
            book_bonus = 250 if b == preferred_book else (120 if b in ("二十五史", "史记", "资治通鉴", "中华成语典故") else 0)
            score = min(body_chars, 420) + title_bonus + book_bonus
            if best_candidate is None or score > best_candidate[0]:
                best_candidate = (score, b, start_lno)

        if best_candidate is not None:
            return (best_candidate[1], best_candidate[2])
        return None

    def _read_book_story_segment(self, book: str, start_line: int, title: str, target_chars: int = 310) -> tuple[str, int, bool]:
        """Read a clean, continuous multi-sentence story arc starting at start_line."""
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT line_no, text FROM book_passages WHERE book = ? AND line_no BETWEEN ? AND ? ORDER BY line_no ASC",
            (book, start_line, start_line + 18),
        ).fetchall()

        picked: list[str] = []
        total_len = 0
        last_lno = start_line
        for idx, (lno, txt) in enumerate(rows):
            # Stop if we hit the NEXT chapter/idiom header in the book!
            if idx >= 2 and any(marker in txt for marker in ("【词义】", "【用法】", "【出处】", "◎", "第", "【译文】")):
                if "【词义】" in txt or "◎" in txt or "【译文】" in txt:
                    return ("\n".join(picked), lno, True)
            if not self._is_clean_narrative_line(txt):
                continue
            clean = self._clean_line(txt, title if idx == 0 else "")
            if len(clean) < 10:
                continue
            if not clean.endswith(("。", "！", "？", "”", "’")):
                clean += "。"
            picked.append(clean)
            total_len += len(clean)
            last_lno = lno
            if total_len >= target_chars and len(picked) >= 3:
                break

        finished = (last_lno >= start_line + 15) or (len(picked) < 2)
        return ("\n".join(picked), last_lno + 1, finished)

    def _find_rag_fable_or_life_story(self, query_topic: str, genre: str) -> tuple[str, str, str] | None:
        """Pull a complete, clean fable / bedtime / life-wisdom story from CLUE-C3 or zh_commonsense_sft."""
        cur = self.conn.cursor()
        # Check if rag_chunks exists
        if not cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rag_chunks'").fetchone():
            return None

        def _clean_rag_title(raw_title: str, body: str) -> str:
            # Prefer quoted story title like 《巨人的花园》 if present in body
            qm = re.search(r"《([\u4e00-\u9fff]{2,12})》", body)
            if qm:
                return qm.group(1)
            t = raw_title.split("(")[0].strip()
            if not t or any(b in t for b in ("？", "?", "：", ":", "【", "原因", "根据", "Composition", "\n")) or len(t) > 16:
                first_clause = re.split(r"[，,。！？!?]+", body)[0].strip()
                t = first_clause[:14]
            return t

        def _is_good_rag_story(raw_title: str, txt: str) -> bool:
            if any(bad in txt for bad in ("男：", "女：", "问：", "NO", "Composition", "走婚", "乱伦", "根据下面")):
                return False
            if sum(1 for ch in txt if ord(ch) < 128 and ch.isalpha()) > 4:
                return False
            if any(bad in raw_title for bad in ("Composition", "根据下面", "走婚")):
                return False
            return True

        if genre in ("bedtime", "fable"):
            kws = [query_topic] if query_topic else ["寓言", "小熊", "狐狸", "兔子", "森林", "花园", "国王", "从前"]
            for kw in kws:
                rows = cur.execute(
                    "SELECT source, title, text FROM rag_chunks WHERE text LIKE ? AND LENGTH(text) BETWEEN 110 AND 360 "
                    "ORDER BY RANDOM() LIMIT 12",
                    (f"%{kw}%",),
                ).fetchall()
                for src, title, txt in rows:
                    if not _is_good_rag_story(title, txt):
                        continue
                    clean_t = _clean_rag_title(title, txt)
                    if clean_t not in self.told_titles and not txt.endswith(("？", "?")):
                        return (clean_t, "寓言与童话库", txt)

        if genre == "life" and not query_topic:
            # Pull a crisp complete life-wisdom story from CLUE-C3 (story cues: 有一天/从前/老师/老人/故事!)
            rows = cur.execute(
                "SELECT source, title, text FROM rag_chunks WHERE source = 'clue_c3' "
                "AND (text LIKE '%有一天%' OR text LIKE '%从前%' OR text LIKE '%哲理%' OR text LIKE '%老师%' OR text LIKE '%道理%') "
                "AND LENGTH(text) BETWEEN 140 AND 340 ORDER BY RANDOM() LIMIT 15"
            ).fetchall()
            for src, title, txt in rows:
                if not _is_good_rag_story(title, txt):
                    continue
                story_title = _clean_rag_title(title, txt)
                if story_title not in self.told_titles:
                    return (story_title, "CLUE-C3哲理故事", txt)

        if query_topic:
            # Topic-specific RAG story lookup (e.g. "讲个关于勇气的故事" / "讲个玻璃瓶装石头的 story")
            toks = [w.strip() for w in jieba.cut(query_topic) if len(w.strip()) >= 2]
            if toks:
                ph = ",".join("?" for _ in toks)
                rows = cur.execute(
                    f"SELECT c.source, c.title, c.text, COUNT(DISTINCT i.token) AS hn "
                    f"FROM rag_token_index i JOIN rag_chunks c ON c.id = i.chunk_id "
                    f"WHERE i.token IN ({ph}) AND LENGTH(c.text) BETWEEN 100 AND 380 "
                    f"GROUP BY c.id ORDER BY hn DESC, LENGTH(c.text) DESC LIMIT 10",
                    toks,
                ).fetchall()
                for src, title, txt, _ in rows:
                    if "男：" in txt or "女：" in txt:
                        continue
                    stitle = title.split("(")[0].strip()[:20] or query_topic
                    if stitle not in self.told_titles:
                        return (stitle, f"自控RAG[{src}]", txt)
        return None

    def _wrap_with_sense_organ(
        self,
        title: str,
        body: str,
        source_label: str,
        is_continue: bool,
        can_continue: bool,
        user_mood_vad: tuple[float, float, float],
    ) -> tuple[str, dict[str, Any]]:
        """Sculpt the story opening & closing reflection via Organ 3「感」force superposition!"""
        ev_force = self.sense_organ.measure_clause_force(title + " " + body)
        f_out = self.sense_organ.superpose_forces(ev_force, user_mood_vad)
        w, sharp, img = float(self.sense_organ.self_taste[0]), float(self.sense_organ.self_taste[1]), float(self.sense_organ.self_taste[2])

        # Opening controlled by 3D Taste Force
        if is_continue:
            if img >= 0.55:
                opener = f"话接上回，接着把《{title}》往下说——"
            elif sharp >= 0.60:
                opener = f"别急，接下来才是《{title}》真正见分晓的地方："
            else:
                opener = f"接着讲《{title}》后面的剧情："
        else:
            if img >= 0.55:
                opener = f"醒木一拍，今晚给你讲一段《{title}》："
            elif sharp >= 0.60:
                opener = f"来，咱直接拆一段够劲儿的——《{title}》："
            elif w >= 0.55:
                opener = f"好呀，那我给你娓娓讲一段《{title}》的故事吧："
            else:
                opener = f"为你讲述《{title}》："

        # Closing reflection driven by resultant sensory feel & taste
        feel = f_out.get("event_feel", "平稳叙事")
        if sharp >= 0.60:
            if feel == "高张力博弈/险局":
                closing = "这一步棋走得刀口舔血，差半寸就是满盘皆输。"
            elif feel == "势起翻盘/高光":
                closing = "真正的高手，靠的从不是蛮力，而是看准了别人没看透的那一步。"
            else:
                closing = "故事看着轻巧，背后藏的全是人性和分寸。"
        elif img >= 0.55:
            if feel == "高张力博弈/险局":
                closing = "读到这节骨眼上，隔着纸面都能听见心跳声。"
            elif feel == "势起翻盘/高光":
                closing = "一番起落下来，真叫人拍案叫绝。"
            else:
                closing = "短短一段戏，把世事人情写得活灵活现。"
        else:
            closing = "这段故事挺耐人寻味的。"

        next_hint = (
            "\n想听后面怎么发展直接说「接着讲」，想换个新的就说「再讲一个」！"
            if can_continue
            else "\n这段就讲到这儿啦！想换个新故事直接说「再讲一个」，或者咱直接聊聊故事里的人？"
        )
        full_text = f"{opener}\n\n{body}\n\n{closing}（出处：{source_label}）{next_hint}"
        return full_text, f_out

    def tell_story(
        self,
        question: str,
        user_mood_vad: tuple[float, float, float] = (0.0, 0.0, 0.0),
        is_continue: bool = False,
    ) -> dict[str, Any]:
        """Tell a fresh story or seamlessly continue the active story arc."""
        t0 = time.perf_counter()

        # 1. Seamless Continuation of Active Story ("接着讲" / "后来呢？")
        if is_continue and self.active_story is not None and self.active_story.kind == "book" and not self.active_story.finished:
            st = self.active_story
            body, next_lno, done = self._read_book_story_segment(st.book, st.next_line, st.title)
            if body:
                st.next_line = next_lno
                st.part_no += 1
                st.finished = done
                text, f_out = self._wrap_with_sense_organ(
                    st.title, body, f"《{st.book}》续段#{st.part_no}", is_continue=True, can_continue=not done, user_mood_vad=user_mood_vad
                )
                chars = [p for p in KNOWN_PERSONS if len(p) >= 2 and p in body][:5]
                return {
                    "ok": True,
                    "title": st.title,
                    "source": st.book,
                    "text": text,
                    "characters": chars,
                    "force": f_out,
                    "is_continue": True,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # 2. Parse requested genre or specific story topic
        q = question.strip()
        genre = "auto"
        if any(k in q for k in ("睡前", "童话", "哄睡", "轻松", "温暖")):
            genre = "bedtime"
        elif any(k in q for k in ("寓言",)):
            genre = "fable"
        elif any(k in q for k in ("哲理", "生活", "励志", "道理", "现代")):
            genre = "life"
        elif any(k in q for k in ("历史", "成语", "计谋", "三国", "楚汉", "战国", "古代")):
            genre = "history"

        # Extract specific named topic if provided (check known classics FIRST to avoid greedy regex eating "的"!)
        topic = ""
        for classic_t, _ in CLASSIC_STORY_POOL:
            if classic_t in q:
                topic = classic_t
                genre = "history"
                break
        if not topic:
            m = re.search(r"(?:讲|说|来)(?:一个|个|一段|段)?(?:关于)?([\u4e00-\u9fff]{2,8}?)(?:的故事|故事)", q)
            if m:
                cand_t = m.group(1).rstrip("的").strip()
                if cand_t not in {"历史", "成语", "睡前", "童话", "寓言", "哲理", "生活", "励志", "随便", "有趣", "好听", "简短", "计谋", "古代", "现代", "经典"}:
                    topic = cand_t

        # 3A. Route bedtime / fable / life-wisdom stories to SelfChunkedRAG (CLUE-C3 + zh_commonsense_sft!)
        if genre in ("bedtime", "fable", "life"):
            rag_hit = self._find_rag_fable_or_life_story(topic, genre)
            if rag_hit is not None:
                stitle, ssrc, sbody = rag_hit
                self.told_titles.add(stitle)
                self.active_story = ActiveStoryCursor(title=stitle, kind="rag", rag_source=ssrc, finished=True)
                text, f_out = self._wrap_with_sense_organ(
                    stitle, sbody, ssrc, is_continue=False, can_continue=False, user_mood_vad=user_mood_vad
                )
                return {
                    "ok": True,
                    "title": stitle,
                    "source": ssrc,
                    "text": text,
                    "characters": [],
                    "force": f_out,
                    "is_continue": False,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # 3B. Specific named topic -> search books FIRST, then fallback to RAG chunks!
        if topic:
            pref_book = dict(CLASSIC_STORY_POOL).get(topic, "")
            loc = self._find_book_story_start(topic, preferred_book=pref_book)
            if loc is not None:
                book, start_lno = loc
                body, next_lno, done = self._read_book_story_segment(book, start_lno, topic)
                if body:
                    self.told_titles.add(topic)
                    self.active_story = ActiveStoryCursor(
                        title=topic, kind="book", book=book, next_line=next_lno, part_no=1, finished=done
                    )
                    text, f_out = self._wrap_with_sense_organ(
                        topic, body, f"《{book}》L{start_lno}", is_continue=False, can_continue=not done, user_mood_vad=user_mood_vad
                    )
                    chars = [p for p in KNOWN_PERSONS if len(p) >= 2 and p in body][:5]
                    return {
                        "ok": True,
                        "title": topic,
                        "source": book,
                        "text": text,
                        "characters": chars,
                        "force": f_out,
                        "is_continue": False,
                        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
            # Fallback to RAG story search for non-book topics (e.g. "关于勇气的故事")
            rag_hit = self._find_rag_fable_or_life_story(topic, "life")
            if rag_hit is not None:
                stitle, ssrc, sbody = rag_hit
                self.told_titles.add(stitle)
                self.active_story = ActiveStoryCursor(title=stitle, kind="rag", rag_source=ssrc, finished=True)
                text, f_out = self._wrap_with_sense_organ(
                    stitle, sbody, ssrc, is_continue=False, can_continue=False, user_mood_vad=user_mood_vad
                )
                return {
                    "ok": True,
                    "title": stitle,
                    "source": ssrc,
                    "text": text,
                    "characters": [],
                    "force": f_out,
                    "is_continue": False,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # 3C. Open-ended "讲个故事 / 再讲一个 / 讲个历史故事" -> pick an un-told classic (or mix in life fable!)
        untold = [item for item in CLASSIC_STORY_POOL if item[0] not in self.told_titles]
        if not untold:
            self.told_titles.clear()
            untold = list(CLASSIC_STORY_POOL)
        random.shuffle(untold)
        for pick_title, pick_book in untold:
            loc = self._find_book_story_start(pick_title, preferred_book=pick_book)
            if loc is None:
                continue
            book, start_lno = loc
            body, next_lno, done = self._read_book_story_segment(book, start_lno, pick_title)
            if len(body) >= 120:
                self.told_titles.add(pick_title)
                self.active_story = ActiveStoryCursor(
                    title=pick_title, kind="book", book=book, next_line=next_lno, part_no=1, finished=done
                )
                text, f_out = self._wrap_with_sense_organ(
                    pick_title, body, f"《{book}》L{start_lno}", is_continue=False, can_continue=not done, user_mood_vad=user_mood_vad
                )
                chars = [p for p in KNOWN_PERSONS if len(p) >= 2 and p in body][:5]
                return {
                    "ok": True,
                    "title": pick_title,
                    "source": book,
                    "text": text,
                    "characters": chars,
                    "force": f_out,
                    "is_continue": False,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        return {"ok": False, "error": "暂未找到匹配的完整故事段落"}
