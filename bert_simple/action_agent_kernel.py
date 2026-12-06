"""Action-Semantic Agent Kernel (Pure CPU, 3x6 Action-Word Space + Martial-Arts Self-Evolution).

Philosophy ("习武三阶段：记套路 -> 省冗余招 -> 临敌换招"):
  - Actions ARE first-class words living inside the same sparse 3x6 vector space
    as entities and relations (`Dynamic3x6Engine`), NOT alien hardcoded DSLs.
  - 10 atomic Action Primitives (元动作原语) operate on a unified `WorkState`:
      1. LOCATE     (定位)   : fetch initial facts/passages from internal brain
      2. TOOL_ACT   (外调)   : invoke safe read-only local workspace tools (files/LOC/grep)
      3. EXPAND     (扩窗)   : broaden via aliases / narrative window / 3x6 bridges
      4. FILTER     (筛选)   : gate by era/time/domain/person/keyword fence
      5. GROUP      (归类)   : deduplicate & cluster concrete leaves into parent 3x6 branches
      6. DIFF       (对比)   : compute intersection & difference between two anchor sets
      7. SORT       (排序)   : order items by chronology / frequency / line count / score
      8. LIST       (列举)   : render concrete leaf items as a structured numbered list
      9. SUMMARIZE  (总结)   : lift concrete leaves up to high-level branch themes in 2-3 lines
     10. VERIFY     (验证)   : score goal satisfaction (coverage, conciseness, non-empty);
                             triggers self-evolution (prune no-op moves OR swap final move
                             e.g. LIST -> SUMMARIZE / insert EXPAND when score improves!).
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jieba  # type: ignore

from .dynamic_3x6_engine import Dynamic3x6Engine
from .multidomain_washer import CANONICAL_ALIASES, FastPOSNounGuard
from .sensory_expression import extract_contextual_clause
from .thinking_chain import DYNASTY_INFO, ENTITY_ERA, REVERSE_ALIASES, _extract_persons_from_seg

jieba.setLogLevel(20)

ROOT = Path(__file__).resolve().parents[1]
BRAIN_DIR = ROOT / "outputs" / "big_chinese_tree"
PLAYBOOK_PATH = BRAIN_DIR / "action_playbooks.json"

# 10 Fundamental Action Primitives ("10 个基础剑招")
ACTION_PRIMITIVES: dict[str, dict[str, Any]] = {
    "LOCATE": {"cn": "定位", "desc": "按核心锚点从内部书库/关系树枝捞取初始集合"},
    "TOOL_ACT": {"cn": "外调", "desc": "调用外部本地安全工具（扫描目录/统计代码行数/搜索模块）"},
    "EXPAND": {"cn": "扩窗", "desc": "按别名/叙事上下文窗口/3×6 桥向外扩展线索"},
    "FILTER": {"cn": "筛选", "desc": "按时间朝代/领域/人物属性/关键词围栏过滤噪声"},
    "GROUP": {"cn": "归类", "desc": "按所属 3×6 树枝或主题去重合并统计"},
    "DIFF": {"cn": "对比", "desc": "对两个锚点集合求交集（共同点）与差集（找不同）"},
    "SORT": {"cn": "排序", "desc": "按时间顺序、印证频次或文件大小/行数排序截断"},
    "LIST": {"cn": "列举", "desc": "停留在叶子层，分条清晰列举具体事迹或文件清单"},
    "SUMMARIZE": {"cn": "总结", "desc": "把具体叶子向上收束到树枝层，凝练成高度概括的总结"},
    "VERIFY": {"cn": "验证", "desc": "校验结果是否闭环达标；不达标则触发省招/换招进化"},
}

# Seed "Sword Forms" (初始标准剑谱) — dynamically evolved & persisted to action_playbooks.json!
DEFAULT_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "list_deeds": {
        "name": "列举事迹剑谱",
        "cues": ["列举", "列出", "盘点", "事迹", "经历", "做过什么", "干过什么", "哪些事", "举几个", "有哪些事迹", "生平事迹"],
        "moves": ["LOCATE", "EXPAND", "FILTER", "GROUP", "SORT", "LIST", "VERIFY"],
        "domain": "internal",
        "wins": 1,
        "evolutions": [],
    },
    "summarize_life": {
        "name": "总结概括剑谱",
        "cues": ["总结", "概括", "简述", "梳理", "一生", "简介", "一句话说说", "大概讲了啥", "主要做了什么", "评价一下"],
        "moves": ["LOCATE", "FILTER", "GROUP", "SORT", "SUMMARIZE", "VERIFY"],
        "domain": "internal",
        "wins": 1,
        "evolutions": [],
    },
    "post_era_mentions": {
        "name": "跨朝代后世追溯剑谱",
        "cues": ["后世", "后人", "提到", "提及", "评价过", "谈起", "后来谁"],
        "moves": ["LOCATE", "FILTER", "GROUP", "SORT", "LIST", "VERIFY"],
        "domain": "internal",
        "wins": 1,
        "evolutions": [],
    },
    "contrast_diff": {
        "name": "双锚对比拆招剑谱",
        "cues": ["对比", "比较", "区别", "不同", "差异", "相比", "各自特点"],
        "moves": ["LOCATE", "DIFF", "SUMMARIZE", "VERIFY"],
        "domain": "internal",
        "wins": 1,
        "evolutions": [],
    },
    "agent_list_files": {
        "name": "Agent代码扫描列举剑谱",
        "cues": ["文件", "代码", "py", "行数", "最大", "目录", "项目", "源码", "模块", "统计", "扫描", "bert-simple"],
        "moves": ["TOOL_ACT", "FILTER", "SORT", "LIST", "VERIFY"],
        "domain": "external_agent",
        "wins": 1,
        "evolutions": [],
    },
    "agent_summarize_repo": {
        "name": "Agent架构模块总结剑谱",
        "cues": ["总结", "概括", "架构", "核心模块", "目录结构", "有哪些模块", "项目结构", "bert-simple"],
        "moves": ["TOOL_ACT", "GROUP", "SORT", "SUMMARIZE", "VERIFY"],
        "domain": "external_agent",
        "wins": 1,
        "evolutions": [],
    },
}


@dataclass
class WorkState:
    """Unified mutable blackboard passed through every Action Primitive (State_t -> State_{t+1})."""

    query: str
    playbook_key: str
    anchors: list[str] = field(default_factory=list)
    top_k: int = 8
    filter_hint: str = ""  # e.g. "post_era", "py_only", "deeds"
    items: list[dict[str, Any]] = field(default_factory=list)
    secondary_items: list[dict[str, Any]] = field(default_factory=list)  # for DIFF
    groups: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    diff_result: dict[str, Any] = field(default_factory=dict)
    rendered_text: str = ""
    verify_score: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)

    def snapshot_sig(self) -> tuple[int, int, int, int]:
        return (len(self.items), len(self.secondary_items), len(self.groups), len(self.rendered_text))


class ActionAgentKernel:
    """Pure-CPU 3x6 Action-Word Router + 10-Primitive Executor + Martial-Arts Self-Evolution."""

    def __init__(self, conn: sqlite3.Connection, pos_guard: FastPOSNounGuard, workspace_root: Path = ROOT):
        self.conn = conn
        self.pos_guard = pos_guard
        self.workspace_root = workspace_root
        self.playbooks: dict[str, dict[str, Any]] = {}
        self.action_3x6 = Dynamic3x6Engine(k_slice=6, seed=777)

        self._load_or_init_playbooks()
        self._build_3x6_action_space()

    def _load_or_init_playbooks(self) -> None:
        if PLAYBOOK_PATH.is_file():
            try:
                loaded = json.loads(PLAYBOOK_PATH.read_text(encoding="utf-8"))
                # Merge with defaults so newly added playbooks appear cleanly
                self.playbooks = {k: dict(v) for k, v in DEFAULT_PLAYBOOKS.items()}
                for k, v in loaded.items():
                    if k in self.playbooks:
                        self.playbooks[k].update(v)
                    else:
                        self.playbooks[k] = v
                return
            except Exception:
                pass
        self.playbooks = {k: dict(v) for k, v in DEFAULT_PLAYBOOKS.items()}
        self._save_playbooks()

    def _save_playbooks(self) -> None:
        PLAYBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
        PLAYBOOK_PATH.write_text(json.dumps(self.playbooks, ensure_ascii=False, indent=2), encoding="utf-8")

    def _build_3x6_action_space(self) -> None:
        """Register every playbook & action word inside a genuine 3x6 sparse vector space!"""
        self.action_3x6 = Dynamic3x6Engine(k_slice=6, seed=777)
        for key, pb in self.playbooks.items():
            # Action words + move names live as first-class sparse 3x6 neurons!
            toks = list(pb["cues"]) + [ACTION_PRIMITIVES[m]["cn"] for m in pb["moves"] if m in ACTION_PRIMITIVES]
            self.action_3x6.add_space(
                kind="playbook",
                name=key,
                tokens=toks,
                provenance=pb["name"],
                payload={"playbook_key": key, "domain": pb["domain"]},
            )
        # Apply V-conflict overlap erasure ("找不同/去成分") between sibling playbooks!
        by_name = {sp.name: sp for sp in self.action_3x6.spaces}
        for a_name, b_name in [("agent_list_files", "agent_summarize_repo"), ("list_deeds", "summarize_life")]:
            if a_name in by_name and b_name in by_name:
                sp_a, sp_b = by_name[a_name], by_name[b_name]
                shared = sp_a.members & sp_b.members
                if shared:
                    self.action_3x6.erase_overlap(sp_a.space_id, shared)
                    self.action_3x6.erase_overlap(sp_b.space_id, shared)

    # ------------------------------------------------------------------
    # 3x6 Action Intent Recognition ("听懂要出哪套剑法")
    # ------------------------------------------------------------------
    def route_playbook(self, query: str) -> tuple[str | None, float, list[str]]:
        """Score query against the 3x6 Action-Word space (zero rigid single-keyword if/else)."""
        # Extract cue tokens using jieba + direct substring check against registered action neurons
        vocab = self.action_3x6.word_neurons.keys()
        matched_cues: list[str] = []
        for w in vocab:
            if w in query:
                matched_cues.append(w)
        for tok in jieba.cut(query):
            t = tok.strip()
            if t in vocab and t not in matched_cues:
                matched_cues.append(t)

        if not matched_cues:
            return None, 0.0, []

        # Distinguish external code-agent queries vs internal knowledge queries cleanly
        is_code_query = any(k in query.lower() for k in ("文件", "代码", ".py", "py", "行数", "目录", "项目", "源码", "模块", "bert-simple"))

        def domain_bonus(sp) -> float:
            dom = sp.payload.get("domain", "internal")
            if is_code_query and dom == "external_agent":
                return 1.6
            if not is_code_query and dom == "external_agent":
                return 0.1
            return 1.0

        hits = self.action_3x6.recall_waves(matched_cues, top_k=3, min_confidence=0.15, space_bonus=domain_bonus)
        if not hits:
            return None, 0.0, matched_cues

        best = hits[0]
        pb_key = best.payload["playbook_key"]
        # Require strong action intent signal (don't hijack plain factual questions like "蓝屏死机原因")
        if best.score < 0.28 and len(best.matched_terms) < 2:
            return None, best.score, matched_cues
        # Explicit tie-break between LIST vs SUMMARIZE when user clearly asks one
        if pb_key in ("list_deeds", "summarize_life"):
            if any(k in query for k in ("总结", "概括", "简述", "梳理", "一句话", "评价")):
                pb_key = "summarize_life"
            elif any(k in query for k in ("列举", "列出", "盘点", "事迹", "举几个")):
                pb_key = "list_deeds"
        if pb_key in ("agent_list_files", "agent_summarize_repo"):
            if any(k in query for k in ("总结", "概括", "核心模块", "架构", "目录结构")):
                pb_key = "agent_summarize_repo"
            elif any(k in query for k in ("列举", "列出", "最大", "最多", "行数", "前")):
                pb_key = "agent_list_files"
        return pb_key, round(best.score, 4), matched_cues

    def _parse_top_k(self, query: str, default: int = 6) -> int:
        m = re.search(r"(?:前|最多|最大|列出|列举|举)?\s*([0-9一二两三四五六七八九十]+)\s*(?:个|条|件|位|项)", query)
        if m:
            s = m.group(1)
            cn = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
            val = cn.get(s) if s in cn else int(s) if s.isdigit() else default
            return max(1, min(15, val))
        return default

    def _extract_target_anchors(self, query: str) -> list[str]:
        found: list[str] = []
        # Check known historical figures first (longest match)
        for name in sorted(ENTITY_ERA.keys(), key=len, reverse=True):
            if name in query:
                c = CANONICAL_ALIASES.get(name, name)
                if c not in found:
                    found.append(c)
        if found:
            return found[:2]
        # General noun anchors via System-1 POS guard
        stop_act = {"列举", "列出", "盘点", "总结", "概括", "简述", "梳理", "事迹", "经历", "一生", "主要", "一下", "给我", "帮我", "对比", "比较", "区别", "不同", "文件", "代码", "行数", "模块", "项目", "目录", "核心"}
        for tok in jieba.cut(query):
            t = tok.strip()
            if not t or t in stop_act:
                continue
            c = CANONICAL_ALIASES.get(t, t)
            if self.pos_guard.is_clean_anchor(c) and c not in found:
                found.append(c)
        return found[:2]

    # ------------------------------------------------------------------
    # The 10 Atomic Action Primitives (each: WorkState -> WorkState)
    # ------------------------------------------------------------------
    def _exec_move(self, move: str, st: WorkState) -> str:
        if move == "LOCATE":
            return self._op_locate(st)
        if move == "TOOL_ACT":
            return self._op_tool_act(st)
        if move == "EXPAND":
            return self._op_expand(st)
        if move == "FILTER":
            return self._op_filter(st)
        if move == "GROUP":
            return self._op_group(st)
        if move == "DIFF":
            return self._op_diff(st)
        if move == "SORT":
            return self._op_sort(st)
        if move == "LIST":
            return self._op_list(st)
        if move == "SUMMARIZE":
            return self._op_summarize(st)
        if move == "VERIFY":
            return self._op_verify(st)
        return f"未知动作 {move}"

    def _op_locate(self, st: WorkState) -> str:
        cur = self.conn.cursor()
        if not st.anchors:
            return "未提取到锚点实体"
        ent = st.anchors[0]
        # Pull high-confidence facts where ent is subject or object
        f_rows = cur.execute(
            "SELECT subj, rel, obj, freq, domains, sample FROM facts "
            "WHERE subj = ? OR obj = ? ORDER BY freq DESC LIMIT 60",
            (ent, ent),
        ).fetchall()
        st.items = [
            {
                "kind": "fact",
                "subj": s,
                "rel": r,
                "obj": o,
                "freq": freq,
                "domains": doms,
                "text": extract_contextual_clause(s, r, o, sample),
                "sample": sample,
                "role": 0 if s == ent else 1,
                "score": freq * (1.2 if s == ent else 0.9),
            }
            for s, r, o, freq, doms, sample in f_rows
        ]
        # If contrasting two entities, locate secondary anchor too!
        if len(st.anchors) >= 2 and st.playbook_key == "contrast_diff":
            ent2 = st.anchors[1]
            f_rows2 = cur.execute(
                "SELECT subj, rel, obj, freq, domains, sample FROM facts "
                "WHERE subj = ? OR obj = ? ORDER BY freq DESC LIMIT 40",
                (ent2, ent2),
            ).fetchall()
            st.secondary_items = [
                {"kind": "fact", "subj": s, "rel": r, "obj": o, "freq": freq, "domains": doms, "text": extract_contextual_clause(s, r, o, sample), "sample": sample}
                for s, r, o, freq, doms, sample in f_rows2
            ]
            return f"双锚定位：[{ent}] 捞出 {len(st.items)} 条事实，[{ent2}] 捞出 {len(st.secondary_items)} 条事实"
        return f"定位锚点 [{ent}]：从关系树枝捞出 {len(st.items)} 条高置信事实"

    def _op_tool_act(self, st: WorkState) -> str:
        """Safe read-only local workspace Agent tool: scans bert-simple source files & docstrings!"""
        items: list[dict[str, Any]] = []
        scan_dirs = [self.workspace_root / "bert_simple", self.workspace_root / "examples"]
        for d in scan_dirs:
            if not d.is_dir():
                continue
            for fp in sorted(d.glob("*.py")):
                try:
                    raw = fp.read_text(encoding="utf-8", errors="ignore")
                    lines = raw.splitlines()
                    n_lines = len(lines)
                    # Extract first clean docstring line as module summary!
                    doc = ""
                    for ln in lines[:6]:
                        s = ln.strip().strip('"').strip("'").strip()
                        if len(s) >= 6 and not s.startswith("#"):
                            doc = s[:75]
                            break
                    rel_path = f"{d.name}/{fp.name}"
                    items.append(
                        {
                            "kind": "file",
                            "name": rel_path,
                            "dir": d.name,
                            "lines": n_lines,
                            "kb": round(fp.stat().st_size / 1024.0, 1),
                            "doc": doc or "(无模块说明)",
                            "text": f"{rel_path} ({n_lines} 行, {round(fp.stat().st_size / 1024.0, 1)} KB) — {doc}",
                            "score": float(n_lines),
                        }
                    )
                except Exception:
                    continue
        st.items = items
        return f"外调只读文件工具：扫描 bert-simple/ 与 examples/，共发现 {len(items)} 个 Python 源码模块"

    def _op_expand(self, st: WorkState) -> str:
        """Expand with rich chronicle passages from book_passages when listing historical deeds!"""
        if not st.anchors or (st.items and st.items[0].get("kind") == "file"):
            return "无需扩窗（当前为外部文件集合，0 变化）"
        ent = st.anchors[0]
        aliases = REVERSE_ALIASES.get(ent, [ent])
        cur = self.conn.cursor()

        # Check if we already have rich chronicle passages; if not, pull canonical historical deeds from 史记/二十五史/资治通鉴
        like_sql = " OR ".join("text LIKE ?" for _ in aliases[:3])
        params = [f"%{a}%" for a in aliases[:3]]
        rows = cur.execute(
            f"SELECT book, line_no, era_order, text FROM book_passages "
            f"WHERE book IN ('史记', '二十五史', '资治通鉴') AND ({like_sql}) "
            f"AND LENGTH(text) BETWEEN 18 AND 95 LIMIT 40",
            params,
        ).fetchall()

        added = 0
        # Keep key deed sentences containing concrete milestone verbs!
        deed_verbs = ("封", "立", "攻打", "进攻", "打败", "击败", "建立", "称帝", "起兵", "斩", "杀", "派", "任命", "鸿门宴", "垓下", "入关", "约法三章", "统一", "变法")
        seen_txt = {it.get("sample", "") for it in st.items}
        for book, lno, era_ord, txt in rows:
            if any(v in txt for v in deed_verbs) and txt not in seen_txt:
                seen_txt.add(txt)
                st.items.append(
                    {
                        "kind": "deed_passage",
                        "book": book,
                        "line_no": lno,
                        "era": era_ord,
                        "rel": "史书事迹",
                        "domains": "历史",
                        "text": f"{txt}（《{book}》L{lno}）",
                        "sample": txt,
                        "score": 6.0 if book == "史记" else 4.5,
                    }
                )
                added += 1
                if added >= 12:
                    break
        return f"扩窗检索《史记/二十五史/资治通鉴》：补充 {added} 条原书关键事迹段落"

    def _op_filter(self, st: WorkState) -> str:
        before = len(st.items)
        if not st.items:
            return "集合为空，跳过筛选"

        # 1) External code-file filter (e.g. "只看核心模块" or keyword filter)
        if st.items[0].get("kind") == "file":
            if "核心" in st.query or "引擎" in st.query:
                filtered = [x for x in st.items if x["dir"] == "bert_simple"]
                if filtered:
                    st.items = filtered
                    return f"目录围栏筛选：仅保留核心库 bert_simple/ ({before} → {len(st.items)} 个文件)"
            return f"文件围栏核验通过：保留全部 {len(st.items)} 个 .py 文件（无冗余过滤）"

        # 2) Post-era chronological filter
        if st.playbook_key == "post_era_mentions" and st.anchors and st.anchors[0] in ENTITY_ERA:
            target = st.anchors[0]
            base_era, base_name = ENTITY_ERA[target]
            aliases = REVERSE_ALIASES.get(target, [target])
            cur = self.conn.cursor()
            like_sql = " OR ".join("text LIKE ?" for _ in aliases)
            rows = cur.execute(
                f"SELECT book, line_no, era_order, era_name, text, seg FROM book_passages "
                f"WHERE era_order > ? AND ({like_sql}) ORDER BY era_order ASC LIMIT 80",
                [base_era] + [f"%{a}%" for a in aliases],
            ).fetchall()
            hits = []
            seen_p = set()
            for book, lno, eo, en, txt, seg in rows:
                ctx = cur.execute(
                    "SELECT seg FROM book_passages WHERE book = ? AND line_no BETWEEN ? AND ?",
                    (book, max(1, lno - 2), lno + 1),
                ).fetchall()
                for p in _extract_persons_from_seg(" ".join(r[0] for r in ctx)):
                    pe = ENTITY_ERA.get(p)
                    if p != target and pe and pe[0] > base_era and p not in seen_p:
                        seen_p.add(p)
                        hits.append(
                            {
                                "kind": "post_era",
                                "person": p,
                                "era": pe[0],
                                "era_name": pe[1],
                                "rel": f"{pe[1]}提及",
                                "text": f"{p}（{pe[1]}，{book}:L{lno}）：「{txt[:55]}…」",
                                "score": float(20 - pe[0]),
                            }
                        )
            st.items = hits
            return f"时间感官围栏（朝代 > {base_name}）：精准筛出 {len(hits)} 位后世人物提及证据"

        # 3) Historical domain fence: strip noisy game/ad entries (e.g. "刘邦利用活动" from mobile games!)
        ent = st.anchors[0] if st.anchors else ""
        if ent in ENTITY_ERA:
            clean = [
                it
                for it in st.items
                if any(d in str(it.get("domains", "")) for d in ("历史", "人文社会", "科学教育", "成语", "策略", "兵法"))
                and not any(bad in str(it.get("text", "")) for bad in ("活动", "充值", "皮肤", "出装", "技能", "英雄", "王者"))
            ]
            if clean:
                st.items = clean
                return f"领域围栏清洗（保留历史/人文，剔除游戏/水帖噪声）：{before} → {len(st.items)} 条"
        return f"围栏检验通过（{before} → {len(st.items)} 条）"

    def _op_group(self, st: WorkState) -> str:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        deduped: list[dict[str, Any]] = []
        seen_text: set[str] = set()
        for it in st.items:
            t = it.get("text", "")
            if t in seen_text:
                continue
            seen_text.add(t)
            deduped.append(it)
            if it.get("kind") == "file":
                gkey = "核心引擎库 (bert_simple/)" if it.get("dir") == "bert_simple" else "实验与工具脚本 (examples/)"
            elif it.get("kind") == "deed_passage":
                gkey = "史书原典事迹"
            else:
                gkey = f"关系树枝【{it.get('rel', '其他')}】"
            groups[gkey].append(it)
        st.items = deduped
        st.groups = dict(groups)
        return f"去重并按树枝/目录归类：收敛为 {len(st.groups)} 个主题组（共 {len(st.items)} 条独立条目）"

    def _op_diff(self, st: WorkState) -> str:
        if len(st.anchors) < 2:
            return "仅有 1 个锚点，无法执行双锚对比"
        a, b = st.anchors[0], st.anchors[1]
        set_a = {f"{x['rel']}→{x['obj']}" if x.get("subj") == a else f"被{x.get('subj')}{x.get('rel')}" for x in st.items[:10] if x.get("kind") == "fact"}
        set_b = {f"{x['rel']}→{x['obj']}" if x.get("subj") == b else f"被{x.get('subj')}{x.get('rel')}" for x in st.secondary_items[:10] if x.get("kind") == "fact"}
        st.diff_result = {
            "a": a,
            "b": b,
            "shared": sorted(set_a & set_b)[:5],
            "only_a": [x["text"] for x in st.items[:4]],
            "only_b": [x["text"] for x in st.secondary_items[:4]],
        }
        return f"双锚求交求差：[{a}] 与 [{b}] 共同特征 {len(st.diff_result['shared'])} 项，各自独有特征已分离"

    def _op_sort(self, st: WorkState) -> str:
        if not st.items:
            return "空集跳过排序"
        if st.items[0].get("kind") == "file":
            st.items.sort(key=lambda x: x.get("lines", 0), reverse=True)
            return f"按代码行数降序排列（Top 1: {st.items[0]['name']} = {st.items[0]['lines']} 行）"
        if st.items[0].get("kind") == "post_era":
            st.items.sort(key=lambda x: x.get("era", 99))
            return "按历史朝代先后升序排列"
        # For deeds/facts: prioritize rich chronicle deeds + high-frequency core facts!
        st.items.sort(key=lambda x: (1 if x.get("kind") == "deed_passage" else 0, x.get("score", 0.0)), reverse=True)
        return f"按事迹代表性与印证权重降序排序（保留 Top {st.top_k}）"

    def _op_list(self, st: WorkState) -> str:
        if not st.items:
            st.rendered_text = ""
            return "无条目可列举"
        picked = st.items[: st.top_k]
        header = f"为你列举与「{' / '.join(st.anchors) or 'bert-simple'}」相关的前 {len(picked)} 项："
        lines = [header] + [f"{i}. {it['text']}" for i, it in enumerate(picked, 1)]
        st.rendered_text = "\n".join(lines)
        return f"以【列举 (LIST)】招式输出 {len(picked)} 条分点清单"

    def _op_summarize(self, st: WorkState) -> str:
        if st.diff_result:
            d = st.diff_result
            parts = []
            if d["shared"]:
                parts.append(f"【共同点】{'、'.join(d['shared'])}")
            parts.append(f"【{d['a']} 独有脉络】{'；'.join(d['only_a'][:3]) or '暂无'}")
            parts.append(f"【{d['b']} 独有脉络】{'；'.join(d['only_b'][:3]) or '暂无'}")
            st.rendered_text = "\n".join(parts)
            return "以【总结 (SUMMARIZE)】招式收敛双锚对比结论"

        if not st.groups and st.items:
            self._op_group(st)
        if not st.groups:
            st.rendered_text = ""
            return "无归类树枝可总结"

        # Lift concrete leaves up to high-level group themes!
        target_name = st.anchors[0] if st.anchors else "bert-simple"
        sorted_groups = sorted(st.groups.items(), key=lambda kv: len(kv[1]), reverse=True)
        if st.items and st.items[0].get("kind") == "file":
            total_lines = sum(x.get("lines", 0) for x in st.items)
            top_files = "、".join(f"{x['name']}({x['lines']}行)" for x in sorted(st.items, key=lambda z: z["lines"], reverse=True)[:4])
            group_brief = "；".join(f"{g} 共 {len(vs)} 个文件" for g, vs in sorted_groups)
            st.rendered_text = (
                f"【总结】bert-simple 当前共包含 {len(st.items)} 个 Python 源码文件（合计 {total_lines:,} 行）："
                f"{group_brief}。核心大模块集中在：{top_files}。"
            )
            return "以【总结 (SUMMARIZE)】招式向上收束项目整体架构"

        # Summarize historical/general entity by lifting to its top branches!
        branch_briefs = []
        for gname, gitems in sorted_groups[:4]:
            sample_objs = "、".join(dict.fromkeys(it.get("obj") or it.get("text", "")[:18] for it in gitems[:3]))
            branch_briefs.append(f"{gname}({len(gitems)}条，如：{sample_objs})")
        st.rendered_text = f"【总结】关于「{target_name}」，系统从 {len(st.items)} 条高置信记录中向上收束出 {len(sorted_groups)} 大主脉络：\n" + "\n".join(
            f"· {b}" for b in branch_briefs
        )
        return f"以【总结 (SUMMARIZE)】招式将 {len(st.items)} 条叶子收束为 {min(4, len(sorted_groups))} 条高层主干"

    def _op_verify(self, st: WorkState) -> str:
        """Score satisfaction (0.0 ~ 1.0) on non-emptiness, anchor coverage, and conciseness."""
        if not st.rendered_text.strip():
            st.verify_score = 0.0
            return "验算得分 0.00（结果为空，未闭环！）"
        score = 0.55
        if len(st.items) >= 3 or st.diff_result:
            score += 0.20
        if st.anchors and any(a in st.rendered_text for a in st.anchors):
            score += 0.15
        # Reward concise readable length (40..650 chars)
        L = len(st.rendered_text)
        if 40 <= L <= 650:
            score += 0.10
        elif L > 900:
            score -= 0.10
        st.verify_score = round(max(0.0, min(1.0, score)), 3)
        return f"闭环验算得分 = {st.verify_score:.2f}（条目={len(st.items)}，字数={L}）"

    # ------------------------------------------------------------------
    # Execute a Sword Form + Martial-Arts Evolution ("省冗余招 & 临敌换招!")
    # ------------------------------------------------------------------
    def _run_sequence(self, query: str, pb_key: str, moves: list[str], anchors: list[str], top_k: int) -> WorkState:
        st = WorkState(query=query, playbook_key=pb_key, anchors=anchors, top_k=top_k)
        for idx, mv in enumerate(moves, 1):
            before_sig = st.snapshot_sig()
            t0 = time.perf_counter()
            detail = self._exec_move(mv, st)
            after_sig = st.snapshot_sig()
            noop = (before_sig == after_sig) and mv not in ("SORT", "VERIFY")
            st.trace.append(
                {
                    "step": idx,
                    "move": mv,
                    "cn": ACTION_PRIMITIVES[mv]["cn"],
                    "detail": detail,
                    "noop": noop,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            )
        return st

    def execute_and_evolve(self, query: str, *, allow_evolve: bool = True) -> dict[str, Any] | None:
        """Route via 3x6 Action Space -> Execute Playbook -> Auto-Prune No-Op Moves & Try Move-Swap!"""
        t0 = time.perf_counter()
        pb_key, route_score, matched_cues = self.route_playbook(query)
        if pb_key is None:
            return None

        pb = self.playbooks[pb_key]
        anchors = self._extract_target_anchors(query)
        if pb["domain"] == "internal" and not anchors:
            return None
        top_k = self._parse_top_k(query, default=6)
        orig_moves = list(pb["moves"])

        # 1) Practice current sword form!
        st = self._run_sequence(query, pb_key, orig_moves, anchors, top_k)
        evolution_notes: list[str] = []

        # 2) Martial-Arts Stage 2: Detect redundant no-op moves ("发现部分招式可以省略!")
        if allow_evolve and st.verify_score >= 0.75:
            noops = [tr["move"] for tr in st.trace if tr["noop"]]
            if noops and len(orig_moves) > 4:
                pruned_moves = [m for m in orig_moves if m not in noops]
                st_pruned = self._run_sequence(query, pb_key, pruned_moves, anchors, top_k)
                if st_pruned.verify_score >= st.verify_score:
                    evolution_notes.append(
                        f"✂️ 实战省招进化：发现冗余招式 {noops} 前后状态零变化，省略后验算仍为 {st_pruned.verify_score:.2f} → 剑谱精简为 {'→'.join(pruned_moves)}"
                    )
                    st = st_pruned
                    pb["moves"] = pruned_moves
                    pb["wins"] = int(pb.get("wins", 1)) + 1
                    pb.setdefault("evolutions", []).append(evolution_notes[-1])
                    self._save_playbooks()

        # 3) Martial-Arts Stage 3: Live Move-Swap ("最后一步上挑换成直刺效果更好 / 空集自动补扩窗!")
        if allow_evolve and st.verify_score < 0.85:
            alt_moves = None
            swap_desc = ""
            if len(st.items) == 0 and "EXPAND" not in st.trace and pb["domain"] == "internal":
                alt_moves = ["LOCATE", "EXPAND", "FILTER", "GROUP", "SORT", "LIST", "VERIFY"]
                swap_desc = "LOCATE 结果为空 → 自动插入【扩窗 EXPAND】补救"
            elif "LIST" in orig_moves and len(st.rendered_text) > 700:
                alt_moves = ["SUMMARIZE" if m == "LIST" else m for m in orig_moves]
                swap_desc = "末招「列举(上挑)」过长发散 → 尝试换成「总结(直刺)」"
            if alt_moves:
                st_alt = self._run_sequence(query, pb_key, alt_moves, anchors, top_k)
                if st_alt.verify_score > st.verify_score:
                    evolution_notes.append(
                        f"⚔️ 临敌换招进化：{swap_desc}，验算分 {st.verify_score:.2f} → {st_alt.verify_score:.2f}（更优，已采纳新招！）"
                    )
                    st = st_alt
                    pb["moves"] = alt_moves
                    pb["wins"] = int(pb.get("wins", 1)) + 1
                    pb.setdefault("evolutions", []).append(evolution_notes[-1])
                    self._save_playbooks()

        if st.verify_score <= 0.0:
            return None

        thinking_steps = [
            f"0. 3×6 动作意图识别：命中【{pb['name']}】(score={route_score}, 触发词={matched_cues[:4]}) | 招式序列={' → '.join(ACTION_PRIMITIVES[m]['cn'] for m in pb['moves'])}"
        ] + [
            f"{tr['step']}. [{tr['cn']} {tr['move']}] {tr['detail']}" + (" (零变化可省)" if tr["noop"] else "")
            for tr in st.trace
        ] + evolution_notes

        return {
            "answered": True,
            "mode": f"动作 Agent · {pb['name']} (验算={st.verify_score:.2f})",
            "domain": "外部代码Agent" if pb["domain"] == "external_agent" else "内部大脑动作管线",
            "playbook_key": pb_key,
            "moves": pb["moves"],
            "trace": st.trace,
            "evolutions": evolution_notes,
            "answer": st.rendered_text,
            "thinking_steps": thinking_steps,
            "terms": anchors or matched_cues[:3],
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
