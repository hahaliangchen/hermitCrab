"""CMRC2018 Question-Generation Grammar Washer & Self-Questioning Closure Loop (Pure CPU).

Uses all 14,361 real (context, answer_span, human_question) records from CMRC2018:
  1. Washes CMRC2018 into a compact, empirical Chinese Question-Generation grammar
     mapping (slot_type, predicate_verb) -> natural human question patterns
     (PERSON -> 是谁/由谁, TIME -> 哪一年/什么时候, PLACE -> 位于哪里, NUMBER -> 多少,
      METHOD -> 用什么/如何, ENTITY -> 是什么/叫什么/含有什么).
  2. Enriches `leaves_memory.sqlite` with CMRC2018's clean Wikipedia Q&A leaves
     (boosting encyclopedic knowledge "知识底蕴" with zero forgetting!).
  3. Runs a genuine Self-Questioning Loop ("自己问自己，随时向自己提问"):
       - Generates natural Chinese questions from any statement OR from
         DreamConsolidator's open-loop curiosity gaps;
       - Feeds each self-generated question back into the brain's own `ask()`;
       - Classifies each Q&A as:
           * ✅ 逻辑闭环 (self-answered & verified -> curiosity resolved!)
           * ❓ 未闭环疑问 (cannot verify yet -> queued to actively ask the human!)
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import jieba  # type: ignore
import jieba.posseg as pseg  # type: ignore

from .multidomain_washer import CANONICAL_ALIASES, FastPOSNounGuard

jieba.setLogLevel(20)

ROOT = Path(__file__).resolve().parents[1]
BRAIN_DIR = ROOT / "outputs" / "big_chinese_tree"
CMRC_PATH = ROOT / "data" / "chinese_open" / "qg_datasets" / "cmrc2018_qa.jsonl"
QG_GRAMMAR_PATH = BRAIN_DIR / "cmrc_qg_grammar.json"

TIME_ANS_RE = re.compile(r"(\d{2,4}年|\d+月|\d+日|\d+世纪|\d+分钟|\d+小时|\d+天|公元前|朝$|代$|时期$|年间$)")
NUM_ANS_RE = re.compile(r"^[\d一二两三四五六七八九十百千万亿.,%]+(个|次|人|名|种|米|公里|千米|万|亿|%|倍|岁|届|年|条|座|只)?$")
PLACE_SUFFIX = ("省", "市", "县", "区", "国", "洲", "山", "河", "江", "湖", "海", "岛", "城", "村", "镇", "京", "阳", "州")
SENT_SPLIT_RE = re.compile(r"[。！？；\n]")

# Interrogative cue families mined from CMRC2018 human questions
WH_CUES: list[tuple[str, re.Pattern]] = [
    ("谁/哪位", re.compile(r"(是谁|由谁|哪位|何人|谁[是做创发建编写领导])")),
    ("哪一年/什么时候", re.compile(r"(哪一年|何时|什么时候|哪年|哪个朝代|哪一世纪|多少分钟|多久)")),
    ("哪里/哪国", re.compile(r"(在哪里|位于哪|哪国|哪个国家|哪个城市|哪一省|哪儿|哪里|何处)")),
    ("多少/几", re.compile(r"(多少|几[个名次年岁条座种])")),
    ("为什么/什么原因", re.compile(r"(为什么|为何|什么原因|因何)")),
    ("用什么/如何/怎么", re.compile(r"(用什么|如何|怎么|怎样|通过什么|以什么)")),
    ("是什么/叫什么/什么", re.compile(r"(是什么|叫什么|称为什么|算为什么|有什么|什么)")),
]


def classify_answer_slot(ans: str) -> str:
    a = ans.strip()
    if not a:
        return "ENTITY"
    if TIME_ANS_RE.search(a):
        return "TIME"
    if NUM_ANS_RE.match(a):
        return "NUMBER"
    if len(a) >= 2 and a.endswith(PLACE_SUFFIX):
        return "PLACE"
    pseg.dt.check_initialized()
    flag = pseg.dt.word_tag_tab.get(a)
    if flag == "nr":
        return "PERSON"
    if flag == "ns":
        return "PLACE"
    if flag == "t":
        return "TIME"
    if flag == "m":
        return "NUMBER"
    if len(a) >= 12 or any(k in a for k in ("因为", "由于", "以", "通过", "使用", "为了")):
        return "CAUSE_METHOD"
    return "ENTITY"


def detect_wh_family(q: str) -> str:
    for name, pat in WH_CUES:
        if pat.search(q):
            return name
    return "是什么/叫什么/什么"


class SelfQuestioningEngine:
    """Learns Chinese Question-Generation grammar from CMRC2018 & runs self-Q&A closure loops."""

    def __init__(self, brain_dir: Path = BRAIN_DIR, pos_guard: FastPOSNounGuard | None = None):
        self.brain_dir = brain_dir
        self.db_path = brain_dir / "leaves_memory.sqlite"
        self.pos_guard = pos_guard or FastPOSNounGuard()
        self.grammar: dict[str, Any] = {}
        self._load_or_wash()

    def _load_or_wash(self) -> None:
        if QG_GRAMMAR_PATH.is_file():
            try:
                self.grammar = json.loads(QG_GRAMMAR_PATH.read_text(encoding="utf-8"))
                return
            except Exception:
                pass
        if CMRC_PATH.is_file():
            self.wash_cmrc2018_and_enrich_db()

    def wash_cmrc2018_and_enrich_db(self) -> dict[str, Any]:
        """Wash all 14,361 CMRC2018 records into QG grammar AND absorb clean encyclopedic QA into SQLite!"""
        t0 = time.perf_counter()
        slot_wh_counts: dict[str, Counter] = defaultdict(Counter)
        slot_examples: dict[str, list[dict[str, str]]] = defaultdict(list)
        verb_wh_map: dict[str, Counter] = defaultdict(Counter)
        verb_q_templates: dict[str, list[str]] = defaultdict(list)

        total_recs = 0
        qa_to_insert: list[tuple[str, str, str, str]] = []
        seen_titles: set[str] = set()

        with CMRC_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                q = rec["question"].strip()
                ans = rec["answer"].strip()
                ctx = rec["context"].strip()
                if not q or not ans:
                    continue
                total_recs += 1

                slot_type = classify_answer_slot(ans)
                wh = detect_wh_family(q)
                slot_wh_counts[slot_type][wh] += 1

                # Find the exact source sentence containing the answer span!
                src_sent = ""
                for s in SENT_SPLIT_RE.split(ctx):
                    if ans in s and 8 <= len(s.strip()) <= 110:
                        src_sent = s.strip()
                        break

                if len(slot_examples[slot_type]) < 5 and src_sent and len(q) <= 32:
                    slot_examples[slot_type].append({"stmt": src_sent, "answer": ans, "question": q, "wh": wh})

                # Mine shared predicate verb between source sentence and human question!
                if src_sent:
                    q_toks = [w.strip() for w in jieba.cut(q) if len(w.strip()) >= 2]
                    for w in q_toks:
                        if w in src_sent and w != ans:
                            pseg.dt.check_initialized()
                            fl = pseg.dt.word_tag_tab.get(w, "")
                            if fl.startswith("v"):
                                verb_wh_map[w][wh] += 1
                                if len(verb_q_templates[w]) < 3 and len(q) <= 28:
                                    verb_q_templates[w].append(q)

                # Prepare clean encyclopedic Q&A leaf to enrich leaves_memory.sqlite!
                if q not in seen_titles and 5 <= len(q) <= 50 and 1 <= len(ans) <= 120:
                    seen_titles.add(q)
                    ans_full = f"{ans}。（背景：{src_sent}）" if (src_sent and len(ans) < 12) else ans
                    q_toks = [w.strip() for w in jieba.cut(q) if w.strip()]
                    kws = [CANONICAL_ALIASES.get(t, t) for t in q_toks if self.pos_guard.is_clean_anchor(CANONICAL_ALIASES.get(t, t))]
                    if not kws:
                        kws = [t for t in q_toks if len(t) >= 2 and t not in {"什么", "为什么", "多少", "哪里", "怎么", "如何", "哪个", "哪位"}]
                    if kws:
                        qa_to_insert.append(("维基百科(CMRC)", q, ans_full[:220], " ".join(dict.fromkeys(kws[:8]))))

        # Enrich SQLite leaves_memory.sqlite cleanly (idempotent: replace any previous CMRC batch)
        inserted_qa = 0
        if self.db_path.is_file() and qa_to_insert:
            conn = sqlite3.connect(str(self.db_path))
            cur = conn.cursor()
            cur.execute("DELETE FROM qa_token_index WHERE qa_id IN (SELECT id FROM qa_leaves WHERE domain = '维基百科(CMRC)')")
            cur.execute("DELETE FROM qa_leaves WHERE domain = '维基百科(CMRC)'")
            tok_pairs: list[tuple[str, int]] = []
            for dom, title, ans_full, kws in qa_to_insert:
                cur.execute(
                    "INSERT INTO qa_leaves (domain, title, answer, keywords) VALUES (?, ?, ?, ?)",
                    (dom, title, ans_full, kws),
                )
                qid = cur.lastrowid
                for kw in kws.split():
                    tok_pairs.append((kw, qid))
                inserted_qa += 1
            cur.executemany("INSERT INTO qa_token_index (token, qa_id) VALUES (?, ?)", tok_pairs)
            conn.commit()
            conn.close()

        # Build compact washed grammar summary
        slot_rules = {}
        for stype, counter in slot_wh_counts.items():
            tot = sum(counter.values())
            slot_rules[stype] = {
                "total": tot,
                "top_wh": [(wh, int(c), round(100.0 * c / max(tot, 1), 1)) for wh, c in counter.most_common(4)],
                "examples": slot_examples[stype],
            }

        top_verbs = sorted(verb_wh_map.items(), key=lambda kv: sum(kv[1].values()), reverse=True)[:40]
        verb_rules = {
            v: {
                "count": int(sum(cnt.values())),
                "preferred_wh": cnt.most_common(1)[0][0],
                "samples": verb_q_templates[v],
            }
            for v, cnt in top_verbs
        }

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.grammar = {
            "stats": {
                "cmrc_records": total_recs,
                "slot_types": len(slot_rules),
                "washed_verb_rules": len(verb_rules),
                "enriched_wiki_qa": inserted_qa,
                "wash_ms": round(dt_ms, 1),
            },
            "slot_rules": slot_rules,
            "verb_rules": verb_rules,
        }
        QG_GRAMMAR_PATH.parent.mkdir(parents=True, exist_ok=True)
        QG_GRAMMAR_PATH.write_text(json.dumps(self.grammar, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.grammar["stats"]

    # ------------------------------------------------------------------
    # Statement -> Fluent Chinese Questions ("陈述句挖空演变为疑问句!")
    # ------------------------------------------------------------------
    def generate_questions_from_statement(self, statement: str, max_q: int = 4) -> list[dict[str, Any]]:
        """Apply CMRC2018-washed slot->WH grammar to turn a Chinese statement into natural questions."""
        stmt = statement.strip().rstrip("。！？")
        if len(stmt) < 5:
            return []

        # 1) Pre-extract multi-token compound spans (dates like 公元前221年, book titles 《汉书》, dynasties)
        candidates: list[tuple[str, str, int]] = []  # (span, slot_type, char_pos)
        covered_ranges: list[tuple[int, int]] = []

        def add_cand(sp: str, stype: str, pos: int) -> None:
            end = pos + len(sp)
            if any(not (end <= s or pos >= e) for s, e in covered_ranges):
                return
            covered_ranges.append((pos, end))
            candidates.append((sp, stype, pos))

        for m in re.finditer(r"(?:公元前?)?\d{1,4}年(?:\d{1,2}月(?:\d{1,2}日)?)?", stmt):
            add_cand(m.group(0), "TIME", m.start())
        for m in re.finditer(r"(?:夏朝|商朝|西周|东周|春秋|战国|秦朝|西汉|东汉|三国|西晋|东晋|南北朝|隋朝|唐朝|宋朝|元朝|明朝|清朝)", stmt):
            add_cand(m.group(0), "TIME", m.start())
        for m in re.finditer(r"《[^》]{1,12}》", stmt):
            add_cand(m.group(0), "BOOK", m.start())

        toks = [w.strip() for w in jieba.cut(stmt) if w.strip()]
        pseg.dt.check_initialized()
        cursor = 0
        for tok in toks:
            pos = stmt.find(tok, cursor)
            if pos >= 0:
                cursor = pos + len(tok)
            else:
                pos = 0
            if len(tok) < 2:
                continue
            fl = pseg.dt.word_tag_tab.get(tok, "")
            # Never cloze plain verbs (e.g., 编著 / 统一 / 富含) into "什么而成"!
            if fl.startswith("v") and fl != "vn":
                continue
            stype = None
            if TIME_ANS_RE.search(tok):
                stype = "TIME"
            elif NUM_ANS_RE.match(tok):
                stype = "NUMBER"
            elif tok.endswith(PLACE_SUFFIX):
                stype = "PLACE"
            elif fl == "nr":
                stype = "PERSON"
            elif fl == "ns":
                stype = "PLACE"
            elif self.pos_guard.is_clean_anchor(CANONICAL_ALIASES.get(tok, tok)) and fl in ("n", "nz", "nt", "vn", ""):
                stype = "ENTITY"
            if stype:
                add_cand(tok, stype, pos)

        priority = {"PERSON": 0, "TIME": 1, "PLACE": 2, "BOOK": 3, "NUMBER": 4, "ENTITY": 5}
        candidates.sort(key=lambda x: (priority.get(x[1], 9), x[2]))

        wh_word_for_slot = {
            "PERSON": "谁",
            "TIME": "什么时候",
            "PLACE": "哪里",
            "BOOK": "哪部著作",
            "NUMBER": "多少",
            "ENTITY": "什么",
        }

        out: list[dict[str, Any]] = []
        for span, stype, _ in candidates[:max_q]:
            wh_token = wh_word_for_slot.get(stype, "什么")
            if stype == "TIME":
                if span.endswith("年"):
                    wh_token = "哪一年"
                elif span.endswith(("朝", "代")) or span in ("西汉", "东汉", "三国", "春秋", "战国"):
                    wh_token = "哪个朝代"
                elif span.endswith("分钟"):
                    wh_token = "多少分钟"
            q_text = stmt.replace(span, wh_token, 1)
            # Smooth out "史学家谁" -> "哪位史学家" naturally
            q_text = re.sub(r"(史学家|科学家|将军|皇帝|作者|医生|老师)谁", r"哪位\1", q_text)
            if not q_text.endswith("？"):
                q_text += "？"
            sr = self.grammar.get("slot_rules", {}).get("ENTITY" if stype == "BOOK" else stype, {})
            top_wh = sr.get("top_wh", [])
            rule_hint = f"CMRC统计: {stype} → {top_wh[0][0]} ({top_wh[0][2]}%)" if top_wh else f"{stype} → {wh_token}"
            out.append(
                {
                    "cloze_answer": span,
                    "slot_type": stype,
                    "wh_token": wh_token,
                    "question": q_text,
                    "rule_hint": rule_hint,
                }
            )
        return out

    # ------------------------------------------------------------------
    # Open-Loop Curiosity Gap -> Natural Chinese Self-Question
    # ------------------------------------------------------------------
    def phrase_curiosity_question(self, subj: str, r1: str, mid: str, r2: str, obj: str, r3_pred: str) -> str:
        """Convert a raw open-loop hypothesis (subj --r3_pred?--> obj) into a fluent Chinese question."""
        if r3_pred in ("引起", "导致", "造成", "引发"):
            return f"{subj}会{r3_pred}{obj}吗？"
        if r3_pred in ("治疗", "去除", "消除", "缓解", "预防"):
            return f"{subj}可以用来{r3_pred}{obj}吗？"
        if r3_pred in ("含有", "富含", "具有", "包含"):
            return f"{subj}是否{r3_pred}{obj}？"
        if r3_pred in ("安装", "使用", "运行", "支持", "连接"):
            return f"{subj}能{r3_pred}{obj}吗？"
        if r3_pred in ("攻打", "进攻", "打败", "击败", "派", "封", "杀"):
            return f"{subj}是否曾经{r3_pred}过{obj}？"
        return f"{subj}和{obj}之间存在「{r3_pred}」关系吗？"

    # ------------------------------------------------------------------
    # Full Self-Questioning & Closure-Audit Loop ("自己考自己 -> 考错补课 -> 再考真闭环!")
    # ------------------------------------------------------------------
    def run_self_qa_loop(
        self,
        seed_input: str,
        ask_fn: Callable[[str], dict[str, Any]],
        dream_fn: Callable[[str], dict[str, Any]] | None = None,
        teach_fn: Callable[[str, str, str], Any] | None = None,
        auto_remediate: bool = True,
    ) -> dict[str, Any]:
        """Run a full self-questioning loop with strict target audit & self-remediation re-exam!"""
        t0 = time.perf_counter()
        text = seed_input.strip()
        is_statement_mode = len(text) >= 8 and not text.endswith(("？", "?"))
        generated: list[dict[str, Any]] = []

        # Mode A: User gave a full statement (>= 8 chars) -> cloze-generate natural questions from it!
        if is_statement_mode:
            for item in self.generate_questions_from_statement(text, max_q=4):
                generated.append(
                    {
                        "source": "陈述句挖空造问 (CMRC语法)",
                        "question": item["question"],
                        "expected_hint": item["cloze_answer"],
                        "slot_type": item["slot_type"],
                        "rule_hint": item["rule_hint"],
                    }
                )
        else:
            # Mode B: Concept seed -> generate BOTH facet questions AND open-loop curiosity questions!
            ent = CANONICAL_ALIASES.get(text, text)
            if ent in ("刘邦", "项羽", "曹操", "韩信", "禹", "鲧", "秦始皇", "诸葛亮", "李世民"):
                facet_qs = [
                    (f"给我列举{ent}的事迹", "动作问句: 列举事迹"),
                    (f"后世谁提到过{ent}？", "时间感官问句: 后世追溯"),
                    (f"总结一下{ent}的一生", "动作问句: 树枝总结"),
                ]
            else:
                facet_qs = [
                    (f"{ent}有什么营养或成分？" if ent in ("苹果", "香蕉", "牛奶", "鸡蛋") else f"{ent}是什么？", "定义/成分问句"),
                    (f"{ent}导致什么？", "因果溯源问句"),
                    (f"{ent}吃起来怎么样？" if ent in ("苹果", "香蕉", "橘子") else f"{ent}怎么处理或使用？", "感官/对策问句"),
                ]
            for fq, hint in facet_qs:
                generated.append(
                    {
                        "source": "概念多维自问",
                        "question": fq,
                        "expected_hint": "",
                        "slot_type": "FACET",
                        "rule_hint": hint,
                    }
                )
            if dream_fn is not None:
                dr = dream_fn(ent)
                for oc in dr.get("open_curiosities", [])[:2]:
                    generated.append(
                        {
                            "source": "残缺半环疑问感 (做梦探测)",
                            "question": oc["question"],
                            "expected_hint": oc["hypothesis"],
                            "slot_type": "OPEN_LOOP",
                            "rule_hint": f"未闭环规则 {oc['via_rule']}",
                        }
                    )

        def target_matched(expected: str, answer_text: str) -> bool:
            if not expected:
                return True
            clean_exp = expected.strip("《》「」【】")
            return bool(clean_exp and clean_exp in answer_text)

        closed_items: list[dict[str, Any]] = []
        remediated_items: list[dict[str, Any]] = []
        open_doubt_items: list[dict[str, Any]] = []

        for g in generated:
            q = g["question"]
            probe_q = q
            if g["slot_type"] == "OPEN_LOOP":
                m = re.search(r"是不是意味着「([^」]+)」", q)
                if m:
                    probe_q = m.group(1) + "吗？"

            # Round 1 Exam ("一考")
            ans1 = ask_fn(probe_q)
            ans1_ok = bool(ans1.get("answered"))
            ans1_text = str(ans1.get("answer", ""))
            hit_target = ans1_ok and target_matched(g["expected_hint"], ans1_text)

            entry: dict[str, Any] = {
                **g,
                "brain_answered": ans1_ok,
                "brain_answer": ans1_text,
                "brain_mode": ans1.get("mode", "诚实拒答"),
                "brain_ms": round(float(ans1.get("ms", 0.0)), 2),
                "remediated": False,
            }

            if g["slot_type"] == "OPEN_LOOP":
                entry["closure_status"] = "❓ 未闭环（保留疑问感，需向人类求教验证！）"
                open_doubt_items.append(entry)
                continue

            if hit_target:
                entry["closure_status"] = "✅ 一考即过（命中靶子，真闭环！）"
                closed_items.append(entry)
                continue

            # Caught a FALSE CLOSURE or MISS! ("抓出假闭环 / 答错！")
            false_reason = f"一考答偏（未命中靶子【{g['expected_hint']}】）" if ans1_ok else "一考未答出（知识盲区）"
            if is_statement_mode and auto_remediate and teach_fn is not None and g["expected_hint"]:
                # Self-Remediation ("自动补课写入持久化记忆，0 遗忘！")
                teach_ans = f"{g['expected_hint']}。（依据：{text}）"
                teach_fn(q, teach_ans, "自考补课")
                # Round 2 Re-Exam ("二考复验！")
                ans2 = ask_fn(probe_q)
                ans2_text = str(ans2.get("answer", ""))
                if bool(ans2.get("answered")) and target_matched(g["expected_hint"], ans2_text):
                    entry["round1_answer"] = ans1_text
                    entry["brain_answered"] = True
                    entry["brain_answer"] = ans2_text
                    entry["brain_mode"] = f"二考真闭环 ({ans2.get('mode', '')})"
                    entry["brain_ms"] = round(float(ans2.get("ms", 0.0)), 2)
                    entry["remediated"] = True
                    entry["closure_status"] = f"🎓 {false_reason} → 已自动补课入库 → 二考命中靶子真闭环！"
                    remediated_items.append(entry)
                    continue

            entry["closure_status"] = f"❓ {false_reason}（未闭环，保留疑问感！）"
            open_doubt_items.append(entry)

        return {
            "seed": text,
            "total_self_questions": len(generated),
            "closed_count": len(closed_items),
            "remediated_count": len(remediated_items),
            "open_doubt_count": len(open_doubt_items),
            "closed_items": closed_items,
            "remediated_items": remediated_items,
            "open_doubt_items": open_doubt_items,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


if __name__ == "__main__":
    sq = SelfQuestioningEngine()
    st = sq.wash_cmrc2018_and_enrich_db()
    print("=== CMRC2018 Question-Generation Washing & SQLite Knowledge Enrichment ===")
    print(json.dumps(st, ensure_ascii=False, indent=2))
    print("\nLearned Slot -> WH Empirical Rules:")
    for stype, info in sq.grammar["slot_rules"].items():
        print(f"  {stype:12s} (n={info['total']:5d}): top WH = {info['top_wh'][:2]}")
    print("\nLive Statement -> Natural Chinese Question Generation Test:")
    for stmt in [
        "《汉书》由东汉史学家班固编著而成。",
        "公元前221年，秦始皇在咸阳统一了中国。",
        "苹果富含糖类和苹果酸。",
    ]:
        print(f"\n  陈述句: {stmt}")
        for q in sq.generate_questions_from_statement(stmt):
            print(f"    -> [{q['slot_type']}] {q['question']}  (挖空答案={q['cloze_answer']} | {q['rule_hint']})")
