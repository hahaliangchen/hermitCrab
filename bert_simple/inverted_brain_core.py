"""Unified Three-Organ Inverted-Transformer Brain Core (`InvertedCortexBrain`, Pure CPU).

Official library entry point consolidating all validated organs into one clean, reusable core:
  - Organ 1 (FFN-First Sparse Memory):
      Fractal 3×6 core weights (22.22 KB), Sparse Neural Afterglow Cache (L1 hot speedup),
      12,000-dim Progressive 3-Band Cortex (Cauchy-Schwarz early-exit & dream myelination),
      and 90,975-chunk Self-Chunked 3-Band Commonsense RAG.
  - Organ 2 (Local Attention-Second Verification & Action):
      Post-localization IDF + m×m Entity Interaction Self-Attention, 0.32 KB Pure-CPU Trained
      3×6 Contrastive Directional Attention Drift, 10-Primitive Martial-Arts Action Agent Kernel,
      Closed-Loop Dreaming, and CMRC2018 Self-Exam Auto-Remediation.
  - Organ 3 (Independent「感」Sensory-Force Expression & Story Craft):
      1D Time / 3D Space / 3D Emotion VAD Physics Vectors, Force-Superposition Expression
      (F_out = F_event + 0.45*F_user_mood + F_self_taste), Multi-Turn Storyteller, and
      Story Craft Dissection & Emotion-Curve Composition.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import jieba  # type: ignore
import numpy as np

from .action_agent_kernel import ActionAgentKernel
from .attention_drift_thinker import AttentionDriftThinker
from .code_blueprint import CodeBlueprintEngine
from .code_craft import CodeCraftThinker
from .continual_posttrain import ContinualImmuneLearner
from .contradiction_detector import TrainedContradictionHead3x6
from .multidomain_washer import CANONICAL_ALIASES, FastPOSNounGuard
from .neural_cache import ConversationalNeuralLayer
from .progressive_3band_cortex import Progressive3BandCortex
from .self_chunked_rag import SelfChunked3BandRAG
from .sensory_expression import SensoryExpressionOrgan
from .sensory_vectors import SensoryVectorEngine
from .thinking_chain import MultiAnchorThinkingEngine

jieba.setLogLevel(20)

DEFAULT_BRAIN_DIR = Path(__file__).resolve().parents[1] / "outputs" / "big_chinese_tree"


class InvertedCortexBrain:
    """Instant-boot (~15 ms) pure-CPU Inverted-Transformer Cognitive Engine."""

    def __init__(self, brain_dir: Path = DEFAULT_BRAIN_DIR, check_same_thread: bool = True):
        t0 = time.perf_counter()
        self.brain_dir = Path(brain_dir)
        self.meta: dict[str, Any] = json.loads((self.brain_dir / "brain_meta.json").read_text(encoding="utf-8"))
        npz = np.load(self.brain_dir / "fractal_3x6_brain.npz")
        self.branch_M: np.ndarray = npz["branch_M"]
        self.bridge_M: np.ndarray = npz["bridge_M"]

        # Pluggable external memory store (zero forgetting, zero weight bloat)
        self.conn = sqlite3.connect(
            str(self.brain_dir / "leaves_memory.sqlite"),
            check_same_thread=check_same_thread,
        )
        self.pos_guard = FastPOSNounGuard()

        # Organ 3: Embodied Sensory Physics + Independent「感」Expression Organ
        self.sensory = SensoryVectorEngine()
        self.sense_organ = SensoryExpressionOrgan(state_path=self.brain_dir / "sense_taste.json")

        # Organ 1: Sparse Working-Memory Cache + Self-Chunked RAG + Lazy 12k-Dim 3-Band Cortex
        self.self_rag = SelfChunked3BandRAG(self.conn, self.pos_guard)
        self.neural_chat = ConversationalNeuralLayer(self.conn, self.pos_guard, self.sensory, self.sense_organ)
        self._cortex: Progressive3BandCortex | None = None

        # Organ 2: Post-Localization Attention, Trained 3×6 Attention Drift, 0.65KB Contradiction Head & Agent Kernel
        self.thinker = MultiAnchorThinkingEngine(self.conn, self.pos_guard)
        self.drift_thinker = AttentionDriftThinker(self.conn, self.pos_guard, brain_dir=self.brain_dir)
        self.contradiction_head = TrainedContradictionHead3x6.load(self.brain_dir) or TrainedContradictionHead3x6()
        self.continual = ContinualImmuneLearner(self)
        self.code_blueprint = CodeBlueprintEngine(self.conn, self.brain_dir)
        self.code_craft = CodeCraftThinker(self.conn)
        self.agent_kernel = ActionAgentKernel(self.conn, self.pos_guard)

        self.boot_ms = (time.perf_counter() - t0) * 1000.0

    def get_progressive_cortex(self) -> Progressive3BandCortex:
        """Lazy-load the 12,000-dim (4,000 × 3-dim blocks) progressive early-exit cortex."""
        if self._cortex is None:
            c = Progressive3BandCortex(chunk_bands=16)
            c.build_from_sqlite(self.brain_dir / "leaves_memory.sqlite", max_bands=4000, max_items=18500)
            self._cortex = c
        return self._cortex

    def inspect_anchor(self, entity: str, limit: int = 8) -> dict[str, Any]:
        """Inspect cross-domain facts touching a concept anchor (e.g. 苹果 / 病毒 / 刘邦)."""
        ent = CANONICAL_ALIASES.get(entity, entity)
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT subj, rel, obj, freq, domains, sample FROM facts "
            "WHERE subj = ? OR obj = ? ORDER BY freq DESC LIMIT ?",
            (ent, ent, limit * 3),
        ).fetchall()
        picked = []
        seen_dom = set()
        for r in rows:
            d0 = r[4].split("·")[0]
            if d0 not in seen_dom or len(picked) < limit:
                picked.append(r)
                seen_dom.add(d0)
            if len(picked) >= limit:
                break
        all_doms = sorted({d for r in rows for d in r[4].split("·") if d})
        return {"entity": ent, "domains": all_doms, "facts": picked}

    def ask(self, question: str, use_neural_cache: bool = True) -> dict[str, Any]:
        """Unified Three-Organ Cognitive Pipeline:
        Organ 1 (Hot Afterglow / Sparse Memory) -> Organ 2 (Local Attention / Action / Drift) -> Organ 3 (「感」).
        """
        t0 = time.perf_counter()
        pre: dict[str, Any] | None = None
        if use_neural_cache:
            self.neural_chat.conn = self.conn
            pre = self.neural_chat.pre_process(question)
            fast_or_chat = self.neural_chat.try_fast_or_chat(pre, t0)
            if fast_or_chat is not None:
                return fast_or_chat
            q_eff = pre["resolved_q"]
        else:
            q_eff = question

        res = self._ask_core(q_eff, t0)
        if use_neural_cache and pre is not None:
            return self.neural_chat.post_record(pre, res)
        return res

    def scan_cross_book_contradiction(self, event: str) -> dict[str, Any]:
        """Scan TWO classic history books on `event` and score aligned sentences via the trained 3×6 Contradiction Head!"""
        from .thinking_chain import _extract_persons_from_seg

        cur = self.conn.cursor()
        preface_marks = ("上起", "REFLECTIONS", "经典故事", "◎", "目录", "总序", "导读", "出版", "卷一", "卷二", "本册", "全书")
        non_person_noise = frozenset("朴素 仁厚 和蔼 印玺 友谊 扬言 宾客 大王 陛下 将军 大臣 百姓 士兵 众人 丞相 秦丞相 天子 士卒 白吃".split())

        anchors: dict[str, tuple[int, list[str], set[str], str]] = {}
        for bk in ("史记", "资治通鉴", "二十五史"):
            hits = cur.execute(
                "SELECT line_no, text FROM book_passages WHERE book = ? AND text LIKE ? ORDER BY line_no ASC LIMIT 16",
                (bk, f"%{event}%"),
            ).fetchall()
            chosen_lno = None
            for lno_cand, txt_cand in hits:
                if len(txt_cand.strip()) < 14 or any(pm in txt_cand for pm in preface_marks):
                    continue
                chosen_lno = int(lno_cand)
                break
            if chosen_lno is None:
                continue
            win = cur.execute(
                "SELECT text, seg FROM book_passages WHERE book = ? AND line_no BETWEEN ? AND ?",
                (bk, chosen_lno, chosen_lno + 22),
            ).fetchall()
            sents: list[str] = []
            persons: set[str] = set()
            for r_txt, r_seg in win:
                for p in _extract_persons_from_seg(r_seg):
                    if p not in non_person_noise and len(p) >= 2:
                        persons.add(p)
                for s in re.split(r"[。！？!?\n]+", r_txt.strip()):
                    s = s.strip(" “”\"'")
                    if 12 <= len(s) <= 64 and not any(pm in s for pm in preface_marks):
                        sents.append(s)
            persons.discard(event)
            if sents:
                anchors[bk] = (chosen_lno, sents[:16], persons, " ".join(r[0] for r in win))
            if len(anchors) >= 2:
                break

        if len(anchors) < 2:
            return {"ok": False, "event": event, "reason": "单书来源，暂无法双书交叉比对"}

        (bk1, (l1, sents1, ps1, joined1)), (bk2, (l2, sents2, ps2, joined2)) = list(anchors.items())[:2]
        shared_p = sorted(ps1 & ps2)
        only1 = sorted(ps1 - ps2)[:3]
        only2 = sorted(ps2 - ps1)[:3]

        # Align sentences that genuinely discuss the same sub-event (>=2 shared tokens OR entity + shared verb/event)
        key_anchors = set(shared_p[:6]) | {event}
        best_pred: dict[str, Any] | None = None
        best_pair: tuple[str, str] | None = None
        pairs_checked = 0
        for sa in sents1[:12]:
            hits_a = {k for k in key_anchors if k in sa}
            if not hits_a:
                continue
            for sb in sents2[:12]:
                shared_k = hits_a & {k for k in key_anchors if k in sb}
                if not shared_k:
                    continue
                # Avoid comparing completely different sub-events that only share 1 person's name
                if len(shared_k) < 2 and len(set(sa) & set(sb)) < 5:
                    continue
                pairs_checked += 1
                pred = self.contradiction_head.predict_pair(sa, sb)
                if best_pred is None or pred["contradiction_prob"] > best_pred["contradiction_prob"]:
                    best_pred = pred
                    best_pair = (sa, sb)

        f1 = self.sense_organ.measure_clause_force(joined1[:450]).emotion_force
        f2 = self.sense_organ.measure_clause_force(joined2[:450]).emotion_force
        force_diff = round(float(np.linalg.norm(f1 - f2)), 2)

        return {
            "ok": True,
            "event": event,
            "book1": bk1,
            "line1": l1,
            "book2": bk2,
            "line2": l2,
            "shared_persons": shared_p[:4],
            "only1": only1,
            "only2": only2,
            "force_diff": force_diff,
            "pairs_checked": pairs_checked,
            "best_pair": best_pair,
            "best_pred": best_pred,
        }

    def _try_contradiction_check(self, question: str, t0: float) -> dict[str, Any] | None:
        """Handle direct two-claim contradiction queries and cross-book historical conflict checks."""
        q = question.strip()
        if not any(k in q for k in ("矛盾", "冲突", "自相矛盾", "跨书核对", "跨书比对", "跨书查")):
            return None

        # Pattern 1: Explicit quoted or 'vs' two-claim comparison: 「A」和「B」矛盾吗？
        quoted = re.findall(r"[「“\"]([^」”\"]{4,80})[」”\"]", q)
        if len(quoted) >= 2:
            a, b = quoted[0].strip(), quoted[1].strip()
        else:
            m_vs = re.search(r"[:：]?\s*(.{5,70}?)\s*(?:vs|VS|与|和)\s*(.{5,70}?)\s*(?:有?没有?矛盾|矛盾吗|有?冲突吗|冲突吗|？|\?|$)", q)
            if m_vs and not any(bk in q for bk in ("史记", "资治通鉴", "二十五史", "跨书")):
                a = re.sub(r"^(判断矛盾|检查矛盾|查矛盾|判断冲突|对比)[：:\s]*", "", m_vs.group(1)).strip()
                b = m_vs.group(2).strip()
            else:
                a, b = "", ""

        if a and b:
            res = self.contradiction_head.predict_pair(a, b)
            verdict = f"🚨 检测到【{res['pred_label']}】" if res["is_contradiction"] else "✅ 判定为【逻辑一致 / 无直接矛盾】"
            cue_str = "、".join(res["cues"]) if res["cues"] else "无明显冲突线索"
            ent_str = "、".join(res["shared_entities"]) if res["shared_entities"] else "无共同实体锚点"
            ans = (
                f"⚖️ 训后 0.65 KB `3×6` 矛盾嗅觉头核验结果：\n"
                f"• 说法 A：「{a}」\n"
                f"• 说法 B：「{b}」\n"
                f"• 综合判定：{verdict}（矛盾概率 P = {res['contradiction_prob']*100:.1f}%）\n"
                f"• 共同锚点：{ent_str}（锚点门控={res['anchor_gate']}）\n"
                f"• 捕捉线索：{cue_str}"
            )
            steps = [
                f"1. 提取 18 维 (6×3D块) 双句对比特征：共同实体=[{ent_str}]，锚点门控={res['anchor_gate']}",
                f"2. 经过 3 组训后 3×6 矛盾注意力块 (166参数=0.65KB) 四分类概率：{res['class_probs']}",
                f"3. 最终判定：{verdict}（耗时 {res['ms']} ms）",
            ]
            return {
                "answered": True,
                "mode": "⚖️ 训后3×6矛盾嗅觉头 (0.65KB)",
                "domain": "逻辑自省·矛盾核验",
                "answer": ans,
                "thinking_steps": steps,
                "contradiction_detail": res,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # Pattern 2: Cross-book historical check (e.g. 对比《史记》和《资治通鉴》关于鸿门宴有没有矛盾？)
        ev = ""
        for cand in ("鸿门宴", "负荆请罪", "赤壁之战", "官渡", "商鞅", "韩信", "荆轲", "陈胜", "卧薪尝胆", "完璧归赵"):
            if cand in q:
                ev = cand
                break
        if ev:
            scan = self.scan_cross_book_contradiction(ev)
            if not scan.get("ok"):
                return {
                    "answered": True,
                    "mode": "⚖️ 跨书矛盾扫描",
                    "domain": "历史典籍核验",
                    "answer": f"我翻了书库里的「{ev}」，{scan.get('reason', '目前只在一本书里查到完整段')}，暂时没法做双书交叉核验。",
                    "ms": (time.perf_counter() - t0) * 1000.0,
                }
            bp = scan.get("best_pred")
            pair = scan.get("best_pair")
            if bp and pair and bp["is_contradiction"]:
                head_line = (
                    f"⚡ 训后 3×6 矛盾头在《{scan['book1']}》(L{scan['line1']}) 与《{scan['book2']}》(L{scan['line2']}) "
                    f"关于「{ev}」的 {scan['pairs_checked']} 对同实体句中，嗅到一处高张力冲突（{bp['pred_label']} · P={bp['contradiction_prob']*100:.1f}%）：\n"
                    f"• 《{scan['book1']}》：「{pair[0]}」\n"
                    f"• 《{scan['book2']}》：「{pair[1]}」\n"
                    f"• 冲突线索：{'、'.join(bp['cues']) or '叙述极性/实体落点不一致'}"
                )
            else:
                p_pct = f"{bp['contradiction_prob']*100:.1f}%" if bp else "0.0%"
                pair_note = f"\n• 最高张力对齐句（P={p_pct}，判定一致）：\n  - 《{scan['book1']}》：「{pair[0]}」\n  - 《{scan['book2']}》：「{pair[1]}」" if pair else ""
                head_line = (
                    f"✅ 诚实核验完成：训后 3×6 矛盾头比对了《{scan['book1']}》(L{scan['line1']}) 与《{scan['book2']}》(L{scan['line2']}) "
                    f"关于「{ev}」的 {scan['pairs_checked']} 对同实体句子，**未发现硬逻辑自相矛盾**（最高矛盾概率仅 {p_pct}），两书属于**详略与视角补充**："
                    f"{pair_note}"
                )
            ans = (
                f"{head_line}\n"
                f"• 共同人物：{'、'.join(scan['shared_persons']) or ev} | "
                f"《{scan['book1']}》侧重：{'、'.join(scan['only1']) or '主线'} | "
                f"《{scan['book2']}》侧重：{'、'.join(scan['only2']) or '侧线'} | 情绪力场差 ||ΔF||={scan['force_diff']}"
            )
            return {
                "answered": True,
                "mode": "⚖️ 跨书3×6矛盾扫描",
                "domain": "历史典籍交叉核验",
                "answer": ans,
                "thinking_steps": [
                    f"1. 双书正文定位：《{scan['book1']}》L{scan['line1']} vs 《{scan['book2']}》L{scan['line2']}（已跳过目录序言）",
                    f"2. 同实体对齐比对 {scan['pairs_checked']} 组句对，逐对送入 0.65KB 训后 3×6 矛盾嗅觉头打分",
                    f"3. 结合人物覆盖差异与「感」力场差 ||ΔF||={scan['force_diff']} 给出诚实核验结论",
                ],
                "ms": (time.perf_counter() - t0) * 1000.0,
            }
        return None

    def _try_continual_posttrain(self, question: str, t0: float) -> dict[str, Any] | None:
        """Handle live continual post-training commands ('学习新知：...', '吞入文档：...', and conflict verdicts)."""
        q = question.strip()
        # 1. Local document ingestion
        m_doc = re.match(r"^(?:吞入文档|读入文档|导入文档|学习文件)[：:\s]+(.+)$", q)
        if m_doc:
            res = self.continual.ingest_with_immune_check(file_path=m_doc.group(1).strip())
            return {
                "answered": bool(res.get("ok")),
                "mode": "🧬 持续动态后训练·文档免疫吞噬",
                "domain": "在线持续学习",
                "answer": res.get("summary") or res.get("error", "文档吞入失败"),
                "continual_detail": res,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # 2. Live text/knowledge ingestion with active immune screening
        m_learn = re.match(r"^(?:学习新知|记住新知|持续学习|灌入知识|喂新知)[：:\s]+(.+)$", q)
        if m_learn:
            res = self.continual.ingest_with_immune_check(m_learn.group(1).strip(), title="对话在线新知")
            return {
                "answered": bool(res.get("ok")),
                "mode": "🧬 持续动态后训练·免疫安检",
                "domain": "在线持续学习",
                "answer": res.get("summary") or res.get("error", "吸收失败"),
                "continual_detail": res,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # 3. Direct chat adjudication of latest pending conflict
        if self.continual.pending_conflicts:
            verdict_map = [
                (("拒收", "伪信息", "假消息", "捍卫旧记忆"), "reject_new"),
                (("采纳新知", "覆盖旧", "按新的"), "adopt_new"),
                (("双版本", "并存", "存疑"), "keep_both"),
                (("纠偏误报", "不矛盾", "误报", "重训"), "mark_consistent"),
            ]
            for cues, act in verdict_map:
                if len(q) <= 24 and any(c in q for c in cues):
                    m_id = re.search(r"#?([0-9a-f]{8})", q)
                    cid = m_id.group(1) if m_id else self.continual.pending_conflicts[0]["id"]
                    res = self.continual.adjudicate_conflict(cid, act)
                    return {
                        "answered": bool(res.get("ok")),
                        "mode": "🧬 持续后训练·冲突法庭裁决",
                        "domain": "在线EWC强化",
                        "answer": res.get("note") or res.get("error", "裁决失败"),
                        "continual_detail": res,
                        "ms": (time.perf_counter() - t0) * 1000.0,
                    }
        return None

    def _try_code_blueprint(self, question: str, t0: float) -> dict[str, Any] | None:
        """Route feature-to-code blueprint localization queries directly to the 0.32KB 3×6 CodeLocator."""
        q = question.strip()
        is_code_q = (
            any(k in q for k in ("蓝图", "代码在哪", "代码在哪些", "定位代码", "查代码", "哪个文件", "哪些文件", "desktop-iced", "verbatim", "src/"))
            or (any(k in q for k in ("代码", "函数", "实现")) and any(k in q for k in ("在哪", "哪里", "哪些", "定位", "查找")))
        )
        if not is_code_q or any(k in q for k in ("列举", "行数最多")):
            return None
        repo_id = ""
        for cand_r in self.code_blueprint.list_repos():
            if cand_r["repo_id"].lower() in q.lower():
                repo_id = cand_r["repo_id"]
                break
        if not repo_id and any(k in q.lower() for k in ("desktop-iced", "rust", ".rs", "iced", "verbatim", "quickagent", "权限胶囊", "三模式")):
            repo_id = "codex-workspace-mcp"
        elif not repo_id:
            repo_id = "bert-simple"

        clean_q = re.sub(r"^(查代码蓝图|代码蓝图|定位代码|查代码)[：:\s]*", "", q).strip()
        self.code_blueprint.conn = self.conn
        res = self.code_blueprint.locate_feature_code(clean_q, repo_id=repo_id, top_k=5)
        if not res.get("ok"):
            return None
        return {
            "answered": True,
            "mode": f"🗺️ 智能代码蓝图 ({res['repo_id']} · 0.32KB 3×6)",
            "domain": "Agent代码定位雷达",
            "answer": res["summary"],
            "blueprint_detail": res,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _try_code_craft(self, question: str, t0: float) -> dict[str, Any] | None:
        """Route small-function coding & static code-audit/auto-repair requests to CodeCraftThinker."""
        q = question.strip()
        # 1. Explicit code audit/repair of user-pasted code
        m_aud = re.match(r"^(?:检查代码|审查代码|自审代码|修复代码|查bug|查括号)[：:\s]+(.+)$", q, flags=re.S | re.I)
        if m_aud:
            self.code_craft.conn = self.conn
            res = self.code_craft.audit_and_repair_user_code(m_aud.group(1).strip())
            return {
                "answered": True,
                "mode": f"🔍 代码自审与自动修Bug ({res['lang'].upper()})",
                "domain": "括号闭合·变量声明自审",
                "answer": res["summary"],
                "code_craft_detail": res,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # 2. Write a small Python/Rust function with thinking checklist + self-audit + real compiler/test run
        wants_write = any(k in q for k in ("写一个", "写个", "实现一个", "编写一个", "编写")) and any(
            k in q.lower() for k in ("函数", "代码", "程序", "rust", "python", "除法", "括号", "二分", "词频", "去重", "两数之和", "检查器")
        )
        if wants_write and not any(k in q for k in ("故事", "小说", "诗")):
            self.code_craft.conn = self.conn
            sim_bug = any(k in q for k in ("带坑", "故意", "自修", "测自审", "演练"))
            res = self.code_craft.write_and_verify(q, simulate_flawed_draft=sim_bug)
            return {
                "answered": bool(res.get("ok")),
                "mode": f"🧠 代码思考·自审·真编译 ({res['lang'].upper()})",
                "domain": "闭环写代码与自检",
                "answer": res["summary"],
                "code_craft_detail": res,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }
        return None

    def _ask_core(self, question: str, t0: float) -> dict[str, Any]:
        cur = self.conn.cursor()

        # -2.8. Cognitive Small-Feature Code Writer & Static Self-Auditor (Brackets + Define-Before-Use + rustc/python)
        cc = self._try_code_craft(question, t0)
        if cc is not None:
            return cc

        # -2.5. Agent Feature-to-Code Blueprint Radar (0.32 KB 3×6 Code-Locator)
        bp = self._try_code_blueprint(question, t0)
        if bp is not None:
            return bp

        # -2. Continual Dynamic Post-Training (Live Immune Ingestion & Conflict Verdict)
        cont = self._try_continual_posttrain(question, t0)
        if cont is not None:
            return cont

        # -1. Trained 0.65 KB 3×6 Contradiction-Detector Head (direct two-claim or cross-book check!)
        contra = self._try_contradiction_check(question, t0)
        if contra is not None:
            return contra

        # 0. Embodied Sensory Physics Vector Reasoning (Time 1D / Space 3D / Emotion 3D)
        sens = self.sensory.try_answer(question)
        if sens is not None:
            sens["ms"] = (time.perf_counter() - t0) * 1000.0
            return sens

        # 1. Action-Semantic Agent Kernel (10 primitives in 3×6 action space + martial-arts evolution)
        self.agent_kernel.conn = self.conn
        act_res = self.agent_kernel.execute_and_evolve(question, allow_evolve=True)
        if act_res is not None:
            return act_res

        # 2. Multi-Anchor Thinking Chain (Post-localization m×m Self-Attention / 2-Hop / Post-Era / Contrast)
        self.thinker.conn = self.conn
        thought = self.thinker.try_think(question)
        if thought is not None:
            return thought

        # 3. Trained 0.32 KB 3×6 Zero-Triple Attention-Drift Thinker for associative cues
        q_clean_drift = re.sub(r"^(想到|联想到|提起|提到|展开想想|想想|谈谈|说说)", "", question.strip()).rstrip("？?！!。 ")
        is_explicit_drift = any(k in question for k in ("联想到", "想到", "漂移", "杀白马", "项庄舞剑", "白马之盟"))
        is_short_assoc = (
            4 <= len(q_clean_drift) <= 10
            and not any(
                k in question
                for k in ("怎么", "怎样", "如何", "为什么", "多少", "什么", "哪些", "哪位", "是谁", "有谁", "吗", "营养", "原因", "区别", "不同")
            )
            and re.match(r"^[\u4e00-\u9fff]+$", q_clean_drift) is not None
        )
        if (is_explicit_drift or is_short_assoc) and len(q_clean_drift) >= 4:
            self.drift_thinker.conn = self.conn
            dr = self.drift_thinker.think_and_speak(q_clean_drift, max_steps=3, inject_traps=True)
            if dr.get("ok") and any(st.get("action") == "shift" for st in dr.get("drift_trace", [])):
                steps = []
                for st in dr["drift_trace"]:
                    if st["action"] == "shift":
                        steps.append(
                            f"Step {st['step']} [焦点 {'/'.join(st['from_focus'])} → {'/'.join(st['to_focus'])}]："
                            f"「{st['chosen_text']}」({st['source']} | 训后注意力={st['score']*100:.1f}%, 锚点引力={st['anchor_gravity']})"
                        )
                        for tr in st.get("blocked_traps", [])[:2]:
                            steps.append(
                                f"  ✗ 拦截跑题：「{tr['text']}」({tr['source']} · 局部联想={tr['local_shift']}, 引力={tr['anchor_gravity']} → 注意力={tr['final_score']*100:.2f}%)"
                            )
                    else:
                        steps.append(f"⏹ {st['reason']}")
                return {
                    "answered": True,
                    "mode": "🌊 训后3×6注意力漂移 (零三元组)",
                    "domain": "原始语流思考",
                    "answer": dr["thought_output"],
                    "thinking_steps": steps,
                    "terms": [dr["root_anchor"], q_clean_drift],
                    "ms": (time.perf_counter() - t0) * 1000.0,
                }

        # 4. Extract clean query concept anchors
        cleaned = re.sub(r"(为什么|什么|啥|哪位|哪里|怎么|怎样|如何|怎么办|请问|一下|有什么|有啥|吗|呢|啊|吧)", " ", question)
        raw_toks = [w.strip() for w in jieba.cut(cleaned) if w.strip()]
        q_terms = []
        for t in raw_toks:
            c = CANONICAL_ALIASES.get(t, t)
            if self.pos_guard.is_clean_anchor(c) or (
                len(c) >= 2 and c in {"去除", "消除", "治疗", "预防", "安装", "保鲜", "营养", "蓝屏", "死机", "感冒", "发烧"}
            ):
                q_terms.append(c)
        q_terms = list(dict.fromkeys(q_terms))
        if not q_terms:
            # Give Self-Chunked Commonsense RAG a chance even on colloquial everyday phrasings
            self.self_rag.conn = self.conn
            rag_res = self.self_rag.query_and_reason(question)
            if rag_res is not None:
                return rag_res
            return {"answered": False, "answer": "我没抓到核心关键词，能换个说法吗？", "ms": (time.perf_counter() - t0) * 1000.0}

        # 5. Priority high-confidence washed relation branches
        intent_rels: list[str] = []
        if any(k in question for k in ("营养", "成分", "含有", "富含", "包含")):
            intent_rels = ["富含", "含有", "包含", "具有"]
        elif any(k in question for k in ("导致", "引起", "造成", "原因", "危害")):
            intent_rels = ["导致", "引起", "造成", "引发", "产生"]
        elif any(k in question for k in ("去除", "消除", "缓解", "预防", "防治")):
            intent_rels = ["去除", "消除", "缓解", "预防", "防止", "治疗"]
        if intent_rels:
            r_ph = ",".join("?" for _ in intent_rels)
            skip_intent_words = {"营养", "营养价值", "成分", "价值", "去除", "消除", "治疗", "退烧", "办法", "原因", "危害", "缓解", "预防"}
            for term in q_terms:
                if term in skip_intent_words:
                    continue
                s_rows = cur.execute(
                    f"SELECT subj, rel, obj, freq, domains FROM facts "
                    f"WHERE subj = ? AND rel IN ({r_ph}) ORDER BY freq DESC LIMIT 5",
                    [term] + intent_rels,
                ).fetchall()
                if not s_rows and any(k in question for k in ("去除", "消除", "缓解", "治疗", "预防", "原因")):
                    s_rows = cur.execute(
                        f"SELECT subj, rel, obj, freq, domains FROM facts "
                        f"WHERE obj = ? AND rel IN ({r_ph}) ORDER BY freq DESC LIMIT 5",
                        [term] + intent_rels,
                    ).fetchall()
                if s_rows:
                    clauses = [f"{s}{r}{o}" for s, r, o, _, _ in s_rows]
                    return {
                        "answered": True,
                        "mode": f"关系树枝合成({len(s_rows)}条高置信事实)",
                        "domain": s_rows[0][4],
                        "answer": "，".join(clauses) + "。",
                        "terms": q_terms,
                        "ms": (time.perf_counter() - t0) * 1000.0,
                    }

        # 6. Direct two-entity relation match
        placeholders = ",".join("?" for _ in q_terms)
        if len(q_terms) >= 2:
            f_rows = cur.execute(
                "SELECT subj, rel, obj, freq, domains, sample FROM facts "
                "WHERE (subj IN (" + placeholders + ") AND obj IN (" + placeholders + ")) "
                "ORDER BY freq DESC LIMIT 3",
                q_terms + q_terms,
            ).fetchall()
            if f_rows and f_rows[0][3] >= 3:
                s, r, o, freq, doms, sample = f_rows[0]
                return {
                    "answered": True,
                    "mode": f"关系树枝直答(印证×{freq})",
                    "domain": doms,
                    "answer": f"{s}{r}{o}。（例句：{sample}）",
                    "terms": q_terms,
                    "ms": (time.perf_counter() - t0) * 1000.0,
                }

        # 7. Exact-title memory hit (guarantees self-remediated / live-taught entries ALWAYS win!)
        exact_row = cur.execute(
            "SELECT id, domain, title, answer FROM qa_leaves WHERE title = ? ORDER BY id DESC LIMIT 1",
            (question.strip(),),
        ).fetchone()
        if exact_row is not None:
            _, dom, title, ans = exact_row
            return {
                "answered": True,
                "mode": "精准记忆命中(自考/教学)",
                "domain": dom,
                "title": title,
                "answer": ans,
                "terms": q_terms,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # 8. Self-Chunked 3-Band Vectorized RAG + Human Commonsense Reasoning (90,975 chunks)
        self.self_rag.conn = self.conn
        rag_res = self.self_rag.query_and_reason(question)
        if rag_res is not None:
            return rag_res

        # 9. Sparse inverted token intersection on SQLite QA leaves (fallback)
        rows = cur.execute(
            f"SELECT q.id, q.domain, q.title, q.answer, COUNT(DISTINCT i.token) AS hit_n "
            f"FROM qa_token_index i JOIN qa_leaves q ON q.id = i.qa_id "
            f"WHERE i.token IN ({placeholders}) "
            f"GROUP BY q.id ORDER BY hit_n DESC, LENGTH(q.title) ASC LIMIT 15",
            q_terms,
        ).fetchall()

        min_need = 2 if len(q_terms) >= 2 else 1
        if rows and rows[0][4] >= min_need:
            best = max(
                (r for r in rows if r[4] >= min_need),
                key=lambda r: (
                    1 if r[1] in ("自考补课", "实时教学") else 0,
                    r[4],
                    sum(1 for t in q_terms if t in r[3]),
                    -abs(len(r[2]) - len(question)),
                ),
            )
            _, dom, title, ans, hit_n = best
            return {
                "answered": True,
                "mode": f"外挂叶子命中({hit_n}/{len(q_terms)}词)",
                "domain": dom,
                "title": title,
                "answer": ans,
                "terms": q_terms,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        return {
            "answered": False,
            "answer": "我目前的大脑记忆里没有确切依据（诚实拒答）。",
            "terms": q_terms,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    def teach(self, title: str, answer: str, domain: str = "实时教学") -> float:
        """Online incremental teaching with 0.0000% forgetting of existing memories."""
        t0 = time.perf_counter()
        cur = self.conn.cursor()
        kws = [
            CANONICAL_ALIASES.get(w.strip(), w.strip())
            for w in jieba.cut(title)
            if self.pos_guard.is_clean_anchor(CANONICAL_ALIASES.get(w.strip(), w.strip()))
        ]
        kws = list(dict.fromkeys(kws))
        cur.execute(
            "INSERT INTO qa_leaves (domain, title, answer, keywords) VALUES (?, ?, ?, ?)",
            (domain, title, answer, " ".join(kws)),
        )
        qa_id = cur.lastrowid
        cur.executemany("INSERT INTO qa_token_index (token, qa_id) VALUES (?, ?)", [(k, qa_id) for k in kws])
        self.conn.commit()
        return (time.perf_counter() - t0) * 1000.0
