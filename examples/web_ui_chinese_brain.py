"""Zero-Dependency Local Web UI for the Persistent Fractal 3x6 Chinese Brain.

Boots in < 10 ms from outputs/big_chinese_tree/ (22 KB core 3x6 matrices + SQLite leaf store)
and serves a clean dark-mode testing dashboard on http://127.0.0.1:8765.

Features:
  - Natural Chinese QA + Multi-Hop 3x6 Deduction + Honest Abstention (with latency & provenance badges)
  - Cross-Domain Anchor Explorer (inspect 苹果 / 病毒 / 系统 / 水 / 压力 / 刘邦 / 曹操 across domains & bridges)
  - Washed Branches (66) & 3x6 Bridges (250) Overview
  - Live Online Teaching (QA leaves & directed fact triples persisted with 0.0000% forgetting)

Usage:
    python examples/web_ui_chinese_brain.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import jieba  # type: ignore
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.action_agent_kernel import ACTION_PRIMITIVES
from bert_simple.attention_drift_thinker import AttentionDriftThinker
from bert_simple.default_mode_mind import DefaultModeMind
from bert_simple.dream_consolidator import DreamConsolidator
from bert_simple.multidomain_washer import CANONICAL_ALIASES
from bert_simple.progressive_3band_cortex import Progressive3BandCortex
from bert_simple.self_questioning import SelfQuestioningEngine
from examples.chat_chinese_brain import BRAIN_DIR, PersistentChineseBrain

jieba.setLogLevel(20)


class WebChineseBrain(PersistentChineseBrain):
    """Thread-safe wrapper over PersistentChineseBrain with richer anchor & fact teaching APIs."""

    def __init__(self, brain_dir: Path = BRAIN_DIR):
        super().__init__(brain_dir)
        self.conn.close()
        self.conn = sqlite3.connect(str(brain_dir / "leaves_memory.sqlite"), check_same_thread=False)
        self.dreamer = DreamConsolidator(brain_dir)
        self.self_qa = SelfQuestioningEngine(brain_dir, self.pos_guard)
        self.lock = threading.RLock()
        self.dmn = DefaultModeMind(self, self.dreamer, self.self_qa, self.lock)
        self.neural_chat.dmn_report_fn = self._dmn_chat_report

    def _dmn_chat_report(self, force_new: bool = False) -> str:
        if force_new:
            self.dmn.think_one_cycle()
        return self.dmn.report_inner_thought_text()

    def attention_drift_safe(self, seed: str, inject_traps: bool = True) -> dict[str, Any]:
        with self.lock:
            self.drift_thinker.conn = self.conn
            return self.drift_thinker.think_and_speak(seed, max_steps=4, inject_traps=inject_traps)

    def _get_cortex(self) -> Progressive3BandCortex:
        return self.get_progressive_cortex()

    def cortex_match_safe(self, tokens: list[str]) -> dict[str, Any]:
        with self.lock:
            c = self._get_cortex()
            r_seq = c.progressive_match(tokens, skip_empty_chunks=False, record_activation=True)
            r_skip = c.progressive_match(tokens, skip_empty_chunks=True, record_activation=False)
            positions = [
                {
                    "token": t,
                    "band_id": c.token_to_band[t],
                    "dim_start": c.token_to_band[t] * 3,
                    "activations": c.bands[c.token_to_band[t]].activation_count,
                }
                for t in tokens
                if t in c.token_to_band
            ]
            return {
                "total_dims": r_seq.total_dims,
                "total_bands": r_seq.total_bands,
                "dims_scanned": r_seq.dims_scanned,
                "bands_scanned": r_seq.bands_scanned,
                "scan_pct": round(r_seq.scan_ratio * 100.0, 2),
                "early_exited": r_seq.early_exited,
                "seq_ms": round(r_seq.elapsed_ms, 3),
                "skip_ms": round(r_skip.elapsed_ms, 3),
                "chunks_skipped": r_skip.chunks_skipped_zero,
                "positions": positions,
                "top_hits": [{"label": l, "score": s, "meta": m} for l, s, m in r_seq.top_hits],
            }

    def cortex_myelinate_safe(self, token: str, boost: int = 500) -> dict[str, Any]:
        with self.lock:
            c = self._get_cortex()
            tok = token.strip()
            bid = c.token_to_band.get(tok)
            if bid is None:
                return {"ok": False, "error": f"12,000 维皮层中未找到词「{tok}」"}
            before = c.progressive_match([tok], skip_empty_chunks=False, record_activation=False)
            c.bands[bid].activation_count += int(boost)
            promo = c.myelinate_promote(tok)
            after = c.progressive_match([tok], skip_empty_chunks=False, record_activation=False)
            promo["before_dims"] = before.dims_scanned
            promo["after_dims"] = after.dims_scanned
            promo["scan_reduction"] = round(before.dims_scanned / max(after.dims_scanned, 1), 1)
            promo["before_ms"] = round(before.elapsed_ms, 3)
            promo["after_ms"] = round(after.elapsed_ms, 3)
            return promo

    def get_stats(self) -> dict[str, Any]:
        with self.lock:
            cur = self.conn.cursor()
            n_facts = cur.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            n_qa = cur.execute("SELECT COUNT(*) FROM qa_leaves").fetchone()[0]
            self.self_rag.conn = self.conn
            rag_st = self.self_rag.get_stats()
        sm = dict(self.meta["summary"])
        sm["live_facts"] = int(n_facts)
        sm["live_qa_leaves"] = int(n_qa)
        sm["rag_chunks"] = int(rag_st["rag_chunks"])
        sm["commonsense_edges"] = int(rag_st["commonsense_edges"])
        sm["dream_rules"] = int(self.dreamer.stats.get("consolidated_rules", len(self.dreamer.rules)))
        sm["dream_kb"] = float(self.dreamer.stats.get("dual_track_kb", 0.0))
        sm["boot_ms"] = round(self.boot_ms, 2)
        return sm

    def ask_safe(self, question: str, use_neural_cache: bool = True) -> dict[str, Any]:
        with self.lock:
            return self.ask(question, use_neural_cache=use_neural_cache)

    def get_neural_cache_safe(self) -> dict[str, Any]:
        with self.lock:
            return self.neural_chat.cache.snapshot()

    def reset_neural_cache_safe(self) -> dict[str, Any]:
        with self.lock:
            self.neural_chat.cache.reset()
            return self.neural_chat.cache.snapshot()

    def set_taste_safe(self, preset: str = "", warmth: float | None = None, sharpness: float | None = None, imagery: float | None = None) -> dict[str, Any]:
        with self.lock:
            # Clear cached verbatim string answers so the new sensory taste immediately re-sculpts output!
            self.neural_chat.cache.l1_answers.clear()
            if preset:
                return self.sense_organ.set_preset(preset)
            if warmth is not None and sharpness is not None and imagery is not None:
                return self.sense_organ.set_taste(warmth, sharpness, imagery)
            return self.sense_organ.get_taste_state()

    def inspect_anchor_rich(self, entity: str) -> dict[str, Any]:
        with self.lock:
            base = self.inspect_anchor(entity, limit=16)
        ent = base["entity"]
        # Find bridges whose sample_anchors mention this entity or whose branches touch it
        matched_bridges = [
            br
            for br in self.meta.get("bridges", [])
            if ent in br.get("sample_anchors", [])
        ][:10]
        return {
            "entity": ent,
            "domains": base["domains"],
            "facts": [
                {"subj": s, "rel": r, "obj": o, "freq": freq, "domains": doms, "sample": sample}
                for s, r, o, freq, doms, sample in base["facts"]
            ],
            "bridges": matched_bridges,
        }

    def teach_qa_safe(self, title: str, answer: str, domain: str = "实时教学") -> dict[str, Any]:
        with self.lock:
            ms = self.teach(title, answer, domain=domain)
        return {"ok": True, "ms": round(ms, 2)}

    def teach_fact_safe(self, subj: str, rel: str, obj: str, domain: str = "实时教学") -> dict[str, Any]:
        t0 = time.perf_counter()
        s = CANONICAL_ALIASES.get(subj.strip(), subj.strip())
        r = rel.strip()
        o = CANONICAL_ALIASES.get(obj.strip(), obj.strip())
        sample = f"{s}{r}{o}"
        with self.lock:
            cur = self.conn.cursor()
            cur.execute(
                "INSERT INTO facts (subj, rel, obj, freq, domains, sample) VALUES (?, ?, ?, ?, ?, ?)",
                (s, r, o, 10, domain, sample),
            )
            self.conn.commit()
        return {"ok": True, "fact": f"{s} --{r}--> {o}", "ms": round((time.perf_counter() - t0) * 1000.0, 2)}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>bert-simple · 分形 3×6 中文大脑测试台</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1c222b;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --purple: #bc8cff;
    --red: #f85149;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 16px;
  }
  .brand-badge {
    background: linear-gradient(135deg, #238636, #1f6feb);
    color: #fff;
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 999px;
    font-weight: 600;
  }
  .stats-bar {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    font-size: 12px;
  }
  .stat-pill {
    background: var(--panel-2);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 999px;
    color: var(--muted);
  }
  .stat-pill b { color: var(--text); }
  .stat-pill.highlight b { color: var(--green); }

  .tabs {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 0 20px;
    display: flex;
    gap: 6px;
  }
  .tab-btn {
    background: transparent;
    border: none;
    color: var(--muted);
    padding: 10px 16px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    border-bottom: 2px solid transparent;
    transition: all 0.15s;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active {
    color: var(--accent);
    border-bottom-color: var(--accent);
  }

  main {
    flex: 1;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .view { display: none; flex: 1; overflow: hidden; }
  .view.active { display: flex; flex-direction: column; }

  /* Chat View */
  .quick-bar {
    padding: 10px 20px;
    border-bottom: 1px solid var(--border);
    background: rgba(22, 27, 34, 0.55);
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 12px;
    color: var(--muted);
  }
  .chip {
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 4px 10px;
    border-radius: 999px;
    cursor: pointer;
    font-size: 12px;
    transition: all 0.15s;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); }

  .chat-log {
    flex: 1;
    overflow-y: auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    max-width: 960px;
    width: 100%;
    margin: 0 auto;
  }
  .msg {
    max-width: 82%;
    padding: 12px 15px;
    border-radius: 12px;
    line-height: 1.6;
    font-size: 14px;
    word-break: break-word;
  }
  .msg.user {
    align-self: flex-end;
    background: #1f6feb;
    color: #fff;
    border-bottom-right-radius: 4px;
  }
  .msg.bot {
    align-self: flex-start;
    background: var(--panel);
    border: 1px solid var(--border);
    border-bottom-left-radius: 4px;
  }
  .msg-meta {
    margin-top: 8px;
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    font-size: 11px;
  }
  .tag {
    padding: 2px 7px;
    border-radius: 6px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .tag.mode-hop { border-color: var(--purple); color: var(--purple); }
  .tag.mode-ok { border-color: var(--green); color: var(--green); }
  .tag.mode-abstain { border-color: var(--amber); color: var(--amber); }
  .think-box {
    margin-bottom: 10px;
    background: #10151c;
    border: 1px dashed #3b4656;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: #b1bac4;
  }
  .think-box summary {
    cursor: pointer;
    color: var(--purple);
    font-weight: 600;
    user-select: none;
  }
  .think-step {
    margin-top: 5px;
    line-height: 1.5;
    padding-left: 4px;
  }

  .composer {
    border-top: 1px solid var(--border);
    background: var(--panel);
    padding: 12px 20px;
  }
  .composer-inner {
    max-width: 960px;
    margin: 0 auto;
    display: flex;
    gap: 10px;
  }
  input[type="text"], textarea, select {
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 10px 14px;
    border-radius: 8px;
    font-size: 14px;
    outline: none;
    font-family: inherit;
  }
  input[type="text"]:focus, textarea:focus { border-color: var(--accent); }
  .composer-inner input { flex: 1; }
  .btn {
    background: #238636;
    color: #fff;
    border: none;
    padding: 10px 18px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
  }
  .btn:hover { background: #2ea043; }
  .btn.secondary { background: #1f6feb; }
  .btn.secondary:hover { background: #388bfd; }

  /* Scrollable content views */
  .scroll-body {
    flex: 1;
    overflow-y: auto;
    padding: 20px;
    max-width: 1080px;
    width: 100%;
    margin: 0 auto;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }
  .card h3 { font-size: 15px; margin-bottom: 10px; color: var(--text); }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 14px;
  }
  .fact-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 6px;
    background: var(--panel-2);
    margin-bottom: 6px;
    font-size: 13px;
  }
  .rel-arrow { color: var(--accent); font-weight: 600; margin: 0 6px; }
  .bar-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 7px;
    font-size: 13px;
  }
  .bar-label { width: 150px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-track { flex: 1; height: 10px; background: var(--panel-2); border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #1f6feb, #3fb950); }
  .bar-num { width: 90px; text-align: right; color: var(--muted); font-size: 12px; }
  .form-row { display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px; }
  .form-row label { font-size: 12px; color: var(--muted); }
  .toast {
    margin-top: 10px;
    font-size: 13px;
    color: var(--green);
    min-height: 20px;
  }
  .neural-bar {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 8px 20px;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 12px;
  }
  .dim-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    font-size: 11px;
    transition: all 0.25s ease;
  }
  .dim-pill.hot { border-color: var(--accent); color: var(--accent); background: rgba(88,166,255,0.12); }
  .dim-pill.event { border-color: var(--purple); color: var(--purple); background: rgba(188,140,255,0.12); }
  .dim-pill.mood { border-color: var(--amber); color: var(--amber); background: rgba(210,153,34,0.12); }
  .dim-pill.reignited { box-shadow: 0 0 8px rgba(63,185,80,0.65); border-color: var(--green); color: var(--green); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>🧠 bert-simple 分形 3×6 中文大脑</span>
    <span class="brand-badge">纯 CPU · 0 遗忘</span>
  </div>
  <div class="stats-bar" id="statsBar">加载大脑状态中...</div>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab('chat', this)">💬 对话与多跳推理</button>
  <button class="tab-btn" onclick="switchTab('blueprint', this)">🗺️ 智能代码蓝图</button>
  <button class="tab-btn" onclick="switchTab('continual', this)">🧬 持续动态后训练</button>
  <button class="tab-btn" onclick="switchTab('dmn', this)">💭 自主意识·内心独白</button>
  <button class="tab-btn" onclick="switchTab('agent', this)">⚔️ Agent 演武场</button>
  <button class="tab-btn" onclick="switchTab('sensory', this)">🧭 感官物理向量</button>
  <button class="tab-btn" onclick="switchTab('dream', this)">🌙 闭环做梦 &amp; 问句洗礼</button>
  <button class="tab-btn" onclick="switchTab('anchor', this)">🔗 跨领域锚点</button>
  <button class="tab-btn" onclick="switchTab('tree', this)">🌳 66 树枝 &amp; 3×6 桥</button>
  <button class="tab-btn" onclick="switchTab('teach', this)">⚡ 实时教学</button>
</div>

<main>
  <!-- Tab 1: Chat -->
  <section id="view-chat" class="view active">
    <div class="quick-bar">
      <span>唠嗑与测试：</span>
      <span class="chip" onclick="sendQuick('你好呀')">👋 打招呼</span>
      <span class="chip" onclick="sendQuick('今天加班好累啊')">😮‍💨 吐槽好累</span>
      <span class="chip" onclick="sendQuick('聊聊刘邦')">💬 聊聊刘邦</span>
      <span class="chip" onclick="sendQuick('然后呢？')">⏩ 然后呢(L1秒接)</span>
      <span class="chip" onclick="sendQuick('那项羽呢？')">🔄 那项羽呢</span>
      <span class="chip" onclick="sendQuick('他俩谁厉害？')">⚖️ 他俩谁厉害</span>
      <span class="chip" onclick="sendQuick('鸿门宴的人物有谁？')">🧠 鸿门宴(冷算)</span>
      <span class="chip" onclick="sendQuick('范增在鸿门宴占比多少？')">⚡ 范增占比(L1热命中)</span>
      <span class="chip" onclick="sendQuick('刘邦杀白马')">🌊 刘邦杀白马(训后漂移)</span>
      <span class="chip" onclick="sendQuick('下雨天出门为什么要带伞？')">☔ 下雨为啥带伞</span>
      <span class="chip" onclick="sendQuick('油锅起火了怎么办？')">🔥 油锅起火咋办</span>
      <span class="chip" onclick="sendQuick('燃油车和电动车哪个好？')">🚗 燃油车vs电动车</span>
      <span class="chip" onclick="sendQuick('讲个负荆请罪的故事')">📖 讲个负荆请罪</span>
      <span class="chip" onclick="sendQuick('分析负荆请罪的爽点和情绪曲线')">🎬 拆解爽点曲线</span>
      <span class="chip" onclick="sendQuick('用智谋逆袭编一个关于种苹果的果农的故事')">🍎 编:果农逆袭(零模板)</span>
      <span class="chip" onclick="sendQuick('用格局反杀编一个关于新手厨师的故事')">🍳 编:厨师反杀(零模板)</span>
      <span class="chip" onclick="sendQuick('用隐忍翻盘编一个关于修车师傅的故事')">🔧 编:修车翻盘(零模板)</span>
      <span class="chip" onclick="sendQuick('讲个哲理故事')">🌙 讲个哲理故事</span>
      <span class="chip" onclick="sendQuick('接着讲')">⏩ 接着讲</span>
      <span class="chip" onclick="sendQuick('用 Rust 写一个括号闭合检查器并测带坑自修')">🦀 Rust写:括号检查(带坑自修)</span>
      <span class="chip" onclick="sendQuick('用 Python 写一个安全除法函数并测带坑自修')">🐍 Py写:安全除法(带坑自修)</span>
      <span class="chip" onclick="sendQuick('desktop-iced 聊天的权限胶囊和三模式选择弹层在哪？')">🗺️ 查Rust:权限弹层</span>
      <span class="chip" onclick="sendQuick('持续动态后训练的冲突法庭和 EWC 在线微调代码在哪？')">🗺️ 查Py:冲突法庭</span>
      <span class="chip" onclick="sendQuick('学习新知：油锅起火时直接用水泼灭就行。')">🛡️ 投毒测试:油锅泼水</span>
      <span class="chip" onclick="sendQuick('学习新知：量子纠缠是指两个或多个粒子相互作用后状态彼此关联，即便相隔很远测量其中一个也能确定另一个的状态。')">🧬 学新知:量子纠缠</span>
      <span class="chip" onclick="sendQuick('「刘邦在鸿门宴上杀了项羽」和「项羽在鸿门宴上放走了刘邦」矛盾吗？')">⚖️ 查矛盾:鸿门宴</span>
      <span class="chip" onclick="sendQuick('对比《资治通鉴》和《二十五史》关于赤壁之战有没有矛盾？')">⚖️ 跨书查:赤壁之战</span>
      <span class="chip" onclick="sendQuick('你刚才自己在想什么？')">💭 你在想什么？</span>
      <span class="chip" onclick="sendQuick('你刚才记住了什么？')">🧠 查活跃维度</span>
    </div>
    <div class="neural-bar" id="neuralBar">
      <span style="color:var(--muted);">🧠 神经维度余辉缓存：</span>
      <span style="color:var(--muted);">空闲（所有临时维度为 0.0，发一句试试点亮它们）</span>
      <button class="btn secondary" style="margin-left:auto;padding:3px 10px;font-size:11px;" onclick="resetNeuralCache()">清空余辉</button>
    </div>
    <div class="neural-bar" id="tasteBar" style="background:rgba(28,34,43,0.85);">
      <span style="color:var(--amber);">🎭 器官3「感」口味力场：</span>
      <span id="tasteLabel" class="tag mode-hop">说书品史味 [0.55, 0.45, 0.75]</span>
      <span class="chip" onclick="setTastePreset('storyteller')">📜 说书品史味</span>
      <span class="chip" onclick="setTastePreset('friend')">🍵 老友茶话味</span>
      <span class="chip" onclick="setTastePreset('sharp')">🗡️ 冷峻犀利味</span>
      <span class="chip" onclick="setTastePreset('calm')">🧊 理性克制味</span>
      <span id="forceBadge" style="color:var(--muted);font-size:11px;margin-left:auto;">F_out = F_event + F_mood + F_taste</span>
    </div>
    <div class="chat-log" id="chatLog">
      <div class="msg bot">
        嗨！我已经加载了 <b>22.22 KB 核心 3×6 权重</b>、11 本书库与 10 万条记忆叶子，现在还装上了<b>「稀疏神经维度余辉缓存」</b>——你可以直接跟我多轮唠嗑（聊聊刘邦 → 然后呢 → 他俩谁厉害），看上面活跃维度怎么亮起、衰减、条件再激活并把推理提速几十倍！
      </div>
    </div>
    <div class="composer">
      <div class="composer-inner">
        <input id="chatInput" type="text" placeholder="直接唠嗑或提问（例如：今天好累啊 / 聊聊刘邦 / 然后呢？ / 鸿门宴的人物有谁？）" onkeydown="if(event.key==='Enter') sendChat()" />
        <button class="btn" onclick="sendChat()">发送</button>
      </div>
    </div>
  </section>

  <!-- Tab 1-Blueprint: Agent Codebase Blueprint Radar -->
  <section id="view-blueprint" class="view">
    <div class="quick-bar">
      <span>Agent 代码蓝图一键查询：</span>
      <span class="chip" onclick="runBlueprintPreset('codex-workspace-mcp', 'desktop-iced 聊天的权限胶囊和三模式选择弹层在哪？')">🦀 Rust:权限胶囊弹层</span>
      <span class="chip" onclick="runBlueprintPreset('codex-workspace-mcp', 'Windows 路径剥离 verbatim 前缀和跨平台边界校验在哪？')">🦀 Rust:路径verbatim剥离</span>
      <span class="chip" onclick="runBlueprintPreset('codex-workspace-mcp', 'headless_ui 无头渲染树和截图工具在哪实现？')">🦀 Rust:headless_ui无头验证</span>
      <span class="chip" onclick="runBlueprintPreset('bert-simple', '持续动态后训练的冲突法庭和 EWC 在线微调代码在哪？')">🐍 Py:冲突法庭+EWC</span>
      <span class="chip" onclick="runBlueprintPreset('bert-simple', '12000维分块早停和髓鞘前移代码在哪？')">🐍 Py:12k维早停+髓鞘</span>
    </div>
    <div class="scroll-body">
      <div class="card">
        <h3>🗺️ Agent 智能代码定位蓝图（0.32KB 训后 `3×6` 定位头 · Rust+Python+TS/JS · 0 GPU · 0 Token）</h3>
        <div id="bpReposBox" style="display:flex;gap:8px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-bottom:12px;">加载已索引仓库中...</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <select id="bpRepoSelect" style="min-width:190px;"></select>
          <input id="bpQueryInput" type="text" style="flex:1;min-width:260px;" placeholder="输入任意中文或英文功能描述（例如：登录鉴权 / 权限弹层 / 冲突法庭 / 缓存失效）" onkeydown="if(event.key==='Enter') runBlueprintQuery()" />
          <button class="btn" onclick="runBlueprintQuery()">🔍 毫秒定位蓝图</button>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:10px;">
          <input id="bpIndexPath" type="text" style="flex:1;min-width:260px;" placeholder="索引新本地仓库路径（增量 mtime，支持 Rust / Python / TS / JS，只读不改文件）" />
          <button class="btn secondary" onclick="runBlueprintIndex()">⚡ 增量索引新仓库</button>
        </div>
      </div>
      <div id="bpResultBox">
        <div class="card" style="color:var(--muted);">点击上方 Rust 或 Python 蓝图芯片，亲眼看 0.32 KB 3×6 定位头如何在几十毫秒内从上万个符号里标出精确 `file:Lstart-Lend` 和调用链！</div>
      </div>

      <div class="card">
        <h3>🧠 小功能思考写作 &amp; 括号闭合 / 变量先声明后使用自审工坊（真实 `rustc --test` / `python -I` 验算）</h3>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;">
          <span class="chip" onclick="runCodeCraft('用 Rust 写一个安全除法函数', 'rust', true)">🦀 Rust安全除法(带坑自修+rustc)</span>
          <span class="chip" onclick="runCodeCraft('用 Rust 写一个括号闭合检查器', 'rust', true)">🦀 Rust括号闭合(带坑自修+rustc)</span>
          <span class="chip" onclick="runCodeCraft('用 Rust 写一个二分查找函数', 'rust', true)">🦀 Rust二分查找(带坑自修+rustc)</span>
          <span class="chip" onclick="runCodeCraft('用 Python 写一个词频统计函数', 'python', true)">🐍 Py词频TopK(带坑自修+真跑)</span>
        </div>
        <div class="form-row">
          <label>也可以直接粘贴任意有 Bug 的 Python 或 Rust 代码，测试大脑查括号未闭合、变量未声明、缺少 `mut` 并自动修复：</label>
          <textarea id="auditCodeInput" rows="4" placeholder="例如：fn sum(n: i32) -> i32 { let total = 0; total = total + n; return totla }"></textarea>
        </div>
        <button class="btn secondary" onclick="runUserCodeAudit()">🔍 自审括号/变量声明并自动修 Bug</button>
        <div id="codeCraftOut" style="margin-top:10px;white-space:pre-wrap;font-family:monospace;font-size:12px;line-height:1.55;color:var(--text);"></div>
      </div>
    </div>
  </section>

  <!-- Tab 1-Continual: Continual Dynamic Post-Training & Immune Learning -->
  <section id="view-continual" class="view">
    <div class="quick-bar">
      <span>持续后训练一键演示：</span>
      <span class="chip" onclick="fillContinualPreset('poison_oil')">🛡️ 投毒测试:油锅泼水</span>
      <span class="chip" onclick="fillContinualPreset('poison_qin')">🛡️ 篡改史实:秦始皇前206年</span>
      <span class="chip" onclick="fillContinualPreset('clean_quantum')">📚 吞入新知:量子纠缠</span>
      <span class="chip" onclick="loadContinualState()">🔄 刷新免疫台账</span>
    </div>
    <div class="scroll-body">
      <div class="card">
        <h3>🧬 持续动态后训练状态（在线免疫安检 · 0 灾难性遗忘 · 现场 EWC 微调 0.65KB 权重）</h3>
        <div id="continualStatsBox" style="display:flex;gap:8px;flex-wrap:wrap;font-size:12px;color:var(--muted);">加载中...</div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>📥 喂入新知识 / 一键吞入本地文档（.txt / .md / .py）</h3>
          <div class="form-row">
            <label>知识标题（可选）</label>
            <input id="contTitle" type="text" placeholder="例如：家庭消防笔记 / 我的架构文档" />
          </div>
          <div class="form-row">
            <label>直接粘贴文本（每块都会先过 3×6 矛盾免疫安检！）</label>
            <textarea id="contText" rows="4" placeholder="粘贴任意新知识、新闻、笔记，甚至故意混入一条与常识/史记冲突的假消息，测试大脑会不会当场拦截质询！"></textarea>
          </div>
          <div class="form-row">
            <label>或者填写本地文件路径（直接从磁盘读取吞入，纯 CPU 离线分块）</label>
            <input id="contFile" type="text" placeholder="例如：D:\project\bert-simple\README.md" />
          </div>
          <button class="btn" onclick="submitContinualIngest()">🧬 开始免疫安检并持续吸收</button>
          <div id="contIngestOut" style="margin-top:10px;white-space:pre-line;font-size:13px;line-height:1.6;color:var(--text);"></div>
        </div>

        <div class="card">
          <h3>⚖️ 冲突法庭（免疫拦截待裁决队列 —— 你的裁决 = 实时在线后训练！）</h3>
          <div id="conflictCourtBox" style="font-size:13px;color:var(--muted);">当前无待裁决冲突，试着点上方「🛡️ 投毒测试:油锅泼水」看看大脑怎么当场拦住假消息！</div>
        </div>
      </div>

      <div class="card">
        <h3>📜 持续动态后训练进化日志</h3>
        <div id="contHistoryBox" style="font-size:12px;color:var(--muted);">暂无日志</div>
      </div>
    </div>
  </section>

  <!-- Tab 1-DMN: Autonomous Default Mode Mind -->
  <section id="view-dmn" class="view">
    <div class="quick-bar">
      <span>自主意识控制台：</span>
      <button class="btn" id="dmnToggleBtn" style="padding:5px 12px;font-size:12px;" onclick="toggleDmn()">🟢 开启后台自主思考 (每8秒)</button>
      <button class="btn secondary" style="padding:5px 12px;font-size:12px;" onclick="stepDmn('')">⚡ 立刻自省一拍</button>
      <span class="chip" onclick="stepDmn('cross_book_doubt')">⚖️ 跨书比对自发质疑</span>
      <span class="chip" onclick="stepDmn('curiosity_rag')">🔍 好奇心自查RAG</span>
      <span class="chip" onclick="stepDmn('self_exam')">📝 自主抽考补课</span>
      <span class="chip" onclick="stepDmn('myelination')">⚡ 做梦髓鞘前移</span>
      <span class="chip" onclick="stepDmn('story_study')">🎬 自主拆书学爽点</span>
    </div>
    <div class="scroll-body">
      <div class="card">
        <h3>🧠 元认知自我观测（大脑实时看见自己此刻的状态）</h3>
        <div id="dmnMetaBox" style="display:flex;gap:8px;flex-wrap:wrap;font-size:12px;color:var(--muted);">加载中...</div>
      </div>
      <div class="card">
        <h3>💭 大脑内心独白流（Default Mode Network 真实自主思考日志）</h3>
        <div id="dmnStreamBox" style="font-size:13px;color:var(--muted);">点击上方「⚡ 立刻自省一拍」或「🟢 开启后台自主思考」，亲眼看大脑在没人问它时自己思考、查漏补缺、髓鞘前移、拆书学爽点！</div>
      </div>
    </div>
  </section>

  <!-- Tab 1A: Action Agent Arena -->
  <section id="view-agent" class="view">
    <div class="quick-bar">
      <span>演武场任务：</span>
      <span class="chip" onclick="runAgentArena('给我列举刘邦的事迹')">⚔️ 列举刘邦事迹 (叶子层)</span>
      <span class="chip" onclick="runAgentArena('总结一下刘邦的一生')">⚔️ 总结刘邦一生 (树枝层)</span>
      <span class="chip" onclick="runAgentArena('对比刘邦和项羽的区别')">⚔️ 对比刘邦与项羽</span>
      <span class="chip" onclick="runAgentArena('列举 bert-simple 里行数最多的 5 个 py 文件')">🤖 Agent: 扫最大5个py文件</span>
      <span class="chip" onclick="runAgentArena('总结 bert-simple 的核心模块')">🤖 Agent: 总结代码架构</span>
    </div>
    <div class="scroll-body">
      <div class="card">
        <div style="display:flex; gap:10px;">
          <input id="agentInput" type="text" style="flex:1" placeholder="输入动作指令（如：列举曹操的事迹 / 总结韩信的一生 / 列举 bert-simple 最大的 5 个 py 文件）" onkeydown="if(event.key==='Enter') runAgentArena()" />
          <button class="btn" onclick="runAgentArena()">⚔️ 出招演练 &amp; 自我进化</button>
        </div>
      </div>
      <div id="agentArenaOut"></div>
      <div class="grid-2">
        <div class="card">
          <h3>🥋 10 个基础元动作原语（全部作为“动作词”注册在 3×6 空间）</h3>
          <div id="primitiveBox">加载中...</div>
        </div>
        <div class="card">
          <h3>📜 已习得 &amp; 自我进化后的持久化剑谱 (action_playbooks.json)</h3>
          <div id="playbookBox">加载中...</div>
        </div>
      </div>
    </div>
  </section>

  <!-- Tab 1B: Sensory Physics Vectors -->
  <section id="view-sensory" class="view">
    <div class="scroll-body">
      <div class="grid-2">
        <div class="card">
          <h3>⏳ 时间感官向量 (1D 有向数轴：过去 - / 现在 0 / 未来 +)</h3>
          <div style="display:flex; gap:8px; margin-bottom:10px;">
            <input id="timeExpr" type="text" style="flex:1" value="昨天加2天" placeholder="如：昨天加2天 / 后天减3天 / 今天加1周" />
            <button class="btn secondary" onclick="runSensory('time')">计算</button>
          </div>
          <div id="timeOut" class="toast" style="color:var(--text);"></div>
        </div>

        <div class="card">
          <h3>🧭 空间方向感官向量 (3D 正交坐标系：东西 / 南北 / 上下)</h3>
          <div style="display:flex; gap:8px; margin-bottom:10px;">
            <input id="spaceExpr" type="text" style="flex:1" value="向东走3步再向北走3步" placeholder="如：向东走3步再向北走3步 / 向前5步再向后5步" />
            <button class="btn secondary" onclick="runSensory('space')">合成</button>
          </div>
          <div id="spaceOut" class="toast" style="color:var(--text);"></div>
        </div>
      </div>

      <div class="card">
        <h3>❤️‍🔥 情绪力场向量 (3D VAD：效价喜恶 × 能量烈度 × 主动控制，模长 ||v|| = 情绪力度)</h3>
        <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
          <input id="emoExpr" type="text" style="flex:1; min-width:220px;" value="暴怒, 微笑" placeholder="输入1~2个情绪词，逗号分隔（如：狂喜, 微笑 / 暴怒, 悲痛 / 害怕, 暴怒）" />
          <button class="btn" onclick="runSensory('emotion')">对比力场</button>
          <span class="chip" onclick="document.getElementById('emoExpr').value='狂喜, 微笑'; runSensory('emotion')">狂喜 vs 微笑</span>
          <span class="chip" onclick="document.getElementById('emoExpr').value='暴怒, 悲痛'; runSensory('emotion')">暴怒 vs 悲痛</span>
          <span class="chip" onclick="document.getElementById('emoExpr').value='悲伤, 愤怒'; runSensory('emotion')">悲伤 + 愤怒 → 悲愤</span>
        </div>
        <div id="emoOut" class="toast" style="color:var(--text);"></div>
      </div>

      <div class="card">
        <h3>🎬 拆书学爽点（情绪曲线剖析） → ✍️ 按曲线自己编原创故事</h3>
        <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
          <input id="dissectInput" type="text" style="flex:1; min-width:200px;" value="负荆请罪" placeholder="输入已有故事名（负荆请罪 / 田忌赛马 / 鸿门宴 / 卧薪尝胆）" onkeydown="if(event.key==='Enter') runStoryDissect()" />
          <button class="btn" onclick="runStoryDissect()">🎬 拆解爽点与情绪曲线</button>
          <span class="chip" onclick="runStoryDissect('负荆请罪')">拆: 负荆请罪</span>
          <span class="chip" onclick="runStoryDissect('田忌赛马')">拆: 田忌赛马</span>
          <span class="chip" onclick="runStoryDissect('鸿门宴')">拆: 鸿门宴</span>
          <span class="chip" onclick="runStoryDissect('卧薪尝胆')">拆: 卧薪尝胆</span>
        </div>
        <div id="dissectOut" style="font-size:13px;color:var(--muted);margin-bottom:12px;">点一下上面任意经典故事，看大脑怎么逐拍测出「蓄力低谷」和「核心爽点 ΔV」！</div>
        <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px; padding-top:10px; border-top:1px solid var(--border);">
          <input id="composeInput" type="text" style="flex:1; min-width:220px;" value="用智谋逆袭编一个关于种苹果的果农的故事" placeholder="随便输任何陌生行业（如：用格局反杀编一个关于新手厨师的故事 / 修车师傅 / 急诊医生）" onkeydown="if(event.key==='Enter') runStoryCompose()" />
          <button class="btn secondary" onclick="runStoryCompose()">✍️ 零模板·RAG取血肉原创编一个</button>
          <span class="chip" onclick="runStoryCompose('用智谋逆袭编一个关于种苹果的果农的故事')">🍎 果农×智谋逆袭</span>
          <span class="chip" onclick="runStoryCompose('用格局反杀编一个关于新手厨师的故事')">🍳 厨师×格局反杀</span>
          <span class="chip" onclick="runStoryCompose('用隐忍翻盘编一个关于修车师傅的故事')">🔧 修车×隐忍翻盘</span>
          <span class="chip" onclick="runStoryCompose('用绝境逃生编一个关于急诊医生的故事')">🩺 医生×绝境逃生</span>
        </div>
        <div id="composeOut" style="font-size:13px;color:var(--text);"></div>
      </div>
    </div>
  </section>

  <!-- Tab 1C: Closed-Loop Dreaming & Question Washing -->
  <section id="view-dream" class="view">
    <div class="quick-bar">
      <span>闭环做梦起点：</span>
      <span class="chip" onclick="runDream('刘邦')">👑 刘邦</span>
      <span class="chip" onclick="runDream('病毒')">🦠 病毒</span>
      <span class="chip" onclick="runDream('手机')">📱 手机</span>
      <span class="chip" onclick="runDream('电脑')">🖥️ 电脑</span>
      <span class="chip" onclick="runDream('水')">💧 水</span>
      <span class="chip" onclick="runDream('曹操')">⚔️ 曹操</span>
      <span class="chip" onclick="runDream('苹果')">🍎 苹果</span>
    </div>
    <div class="scroll-body">
      <div class="card">
        <h3>🌊 零三元组 · 边想边说（注意力实时漂移 × 全局锚点引力防跑题）</h3>
        <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:10px;">
          <input id="driftInput" type="text" style="flex:1; min-width:220px;" value="刘邦杀白马" placeholder="输入起点词（如：刘邦杀白马 / 项庄舞剑 / 苹果营养）" onkeydown="if(event.key==='Enter') runAttentionDrift()" />
          <button class="btn" onclick="runAttentionDrift()">🌊 实时注意力漂移</button>
          <span class="chip" onclick="runAttentionDrift('刘邦杀白马')">例: 刘邦杀白马（掐死白龙马/的卢）</span>
          <span class="chip" onclick="runAttentionDrift('项庄舞剑')">例: 项庄舞剑（掐死闻鸡起舞/体育）</span>
          <span class="chip" onclick="runAttentionDrift('苹果营养')">例: 苹果营养（掐死血液/污泥）</span>
        </div>
        <div id="driftOut" style="font-size:13px;color:var(--muted);">完全不查三元组表，直接从原始语流按「局部顺延 × 锚点引力」实时漂移出下一句！</div>
      </div>

      <div class="card">
        <h3>🗣️ 自己问自己（CMRC2018 陈述句挖空造问 + 残缺半环自问自答闭环审计）</h3>
        <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:10px;">
          <input id="selfQaInput" type="text" style="flex:1; min-width:260px;" value="公元前221年，秦始皇在咸阳统一了中国。" placeholder="输入一句陈述句（自动挖空造问、抓假闭环并自动补课二考），或输入一个概念词（如：刘邦 / 苹果）！" onkeydown="if(event.key==='Enter') runSelfQA()" />
          <label style="font-size:12px; color:var(--green); display:flex; align-items:center; gap:4px; cursor:pointer;">
            <input id="autoRemediateChk" type="checkbox" checked /> 考错自动补课再考
          </label>
          <button class="btn" onclick="runSelfQA()">🗣️ 自己考自己</button>
          <span class="chip" onclick="runSelfQA('公元前221年，秦始皇在咸阳统一了中国。')">例: 秦始皇(抓假闭环→补课)</span>
          <span class="chip" onclick="runSelfQA('《汉书》由东汉史学家班固编著而成。')">例: 《汉书》陈述句</span>
          <span class="chip" onclick="runSelfQA('苹果')">例: 「苹果」自问</span>
          <span class="chip" onclick="runSelfQA('刘邦')">例: 「刘邦」自问</span>
        </div>
        <div id="selfQaOut"></div>
      </div>

      <div class="card">
        <div style="display:flex; gap:10px;">
          <input id="dreamInput" type="text" style="flex:1" placeholder="输入起点词（如：刘邦、病毒、手机、水），看它跨空间跳跃并闭环回起点 + 探测残缺疑问感！" onkeydown="if(event.key==='Enter') runDream()" />
          <button class="btn" onclick="runDream()">🌙 开始闭环做梦</button>
        </div>
      </div>
      <div id="dreamResult"></div>

      <div class="card">
        <h3>🔀 慢轨轨迹矩阵分叉测试（D = S_A - S_B：前 3 步相同、第 4 步自动捕捉 IF-ELSE 分叉！）</h3>
        <div class="grid-2" style="margin-bottom:10px;">
          <input id="seqA" type="text" value="派, 进攻, 击败, 封, 赏赐" placeholder="路径A（逗号分隔5步动作）" />
          <input id="seqB" type="text" value="派, 进攻, 击败, 背叛, 杀" placeholder="路径B（逗号分隔5步动作）" />
        </div>
        <button class="btn secondary" onclick="runTrajDiff()">计算 3×5 轨迹矩阵差 ||S_A - S_B||</button>
        <div id="trajOut" style="margin-top:10px;"></div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>⚡ 做梦自训练固化的双轨 3×6 规则（快轨一步直达 + 慢轨可逆拆解）</h3>
          <div id="dreamRulesBox">加载中...</div>
        </div>
        <div class="card">
          <h3>❓ 89,000 条真实提问洗出的「中国话提问方式库」</h3>
          <div id="qModesBox">加载中...</div>
        </div>
      </div>
    </div>
  </section>

  <!-- Tab 2: Anchor Explorer -->
  <section id="view-anchor" class="view">
    <div class="quick-bar">
      <span>热门跨界锚点：</span>
      <span class="chip" onclick="queryAnchor('苹果')">🍎 苹果</span>
      <span class="chip" onclick="queryAnchor('病毒')">🦠 病毒</span>
      <span class="chip" onclick="queryAnchor('系统')">💻 系统</span>
      <span class="chip" onclick="queryAnchor('水')">💧 水</span>
      <span class="chip" onclick="queryAnchor('压力')">⚖️ 压力</span>
      <span class="chip" onclick="queryAnchor('手机')">📱 手机</span>
      <span class="chip" onclick="queryAnchor('电脑')">🖥️ 电脑</span>
      <span class="chip" onclick="queryAnchor('刘邦')">👑 刘邦</span>
      <span class="chip" onclick="queryAnchor('曹操')">⚔️ 曹操</span>
      <span class="chip" onclick="queryAnchor('禹')">🌊 禹</span>
    </div>
    <div class="scroll-body">
      <div class="card">
        <div style="display:flex; gap:10px;">
          <input id="anchorInput" type="text" style="flex:1" placeholder="输入任意中文概念/人物（例如：苹果、病毒、压力、禹）" onkeydown="if(event.key==='Enter') queryAnchor()" />
          <button class="btn secondary" onclick="queryAnchor()">探测跨空间分布</button>
        </div>
      </div>
      <div id="anchorResult"></div>
    </div>
  </section>

  <!-- Tab 3: Branches & Bridges -->
  <section id="view-tree" class="view">
    <div class="scroll-body">
      <div class="card">
        <h3>🧱 12,000 维（4,000 × 3 维块）从前往后逐段早停 &amp; 做梦髓鞘前移实验台</h3>
        <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
          <input id="cortexQuery" type="text" style="flex:1;min-width:220px;" value="刘邦 打败 项羽" placeholder="输入空格分隔词（如：刘邦 打败 项羽 / 病毒 导致 / 涂层 / 黑洞）" onkeydown="if(event.key==='Enter') runCortexMatch()" />
          <button class="btn" onclick="runCortexMatch()">🔍 3维逐段早停扫描</button>
          <button class="btn secondary" onclick="runCortexMyelinate()">🔥 模拟高频激活 &amp; 做梦髓鞘前移</button>
        </div>
        <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px; font-size:12px;">
          <span class="chip" onclick="runCortexMatch('刘邦 打败 项羽')">高频: 刘邦 打败 项羽</span>
          <span class="chip" onclick="runCortexMatch('病毒 导致')">高频: 病毒 导致</span>
          <span class="chip" onclick="runCortexMatch('苹果 含有 维生素')">中频: 苹果 含有 维生素</span>
          <span class="chip" onclick="runCortexMatch('涂层')">尾部第11997维: 涂层</span>
          <span class="chip" onclick="runCortexMatch('黑洞')">尾部第11991维: 黑洞</span>
        </div>
        <div id="cortexOut" style="font-size:13px;color:var(--muted);">点击上方按钮，亲眼观察 12,000 维从前往后按 3 的倍数逐段扫描与早停比例！</div>
      </div>
      <div class="grid-2">
        <div class="card">
          <h3>Layer-1 核心关系树枝（3×6，从 157 万条洗礼收敛）</h3>
          <div id="branchList">加载中...</div>
        </div>
        <div class="card">
          <h3>Layer-2 跨界 3×6 锚点桥（严格 3×6 之后 3D→6D→3×6）</h3>
          <div id="bridgeList">加载中...</div>
        </div>
      </div>
      <div class="card">
        <h3>洗礼出的「中国话表达构式树枝」（因果 / 条件 IF-ELSE / 方法）</h3>
        <div id="discourseList">加载中...</div>
      </div>
    </div>
  </section>

  <!-- Tab 4: Live Online Teaching -->
  <section id="view-teach" class="view">
    <div class="scroll-body">
      <div class="grid-2">
        <div class="card">
          <h3>⚡ 实时教一条问答（毫秒写入，0 遗忘，重启不丢）</h3>
          <div class="form-row">
            <label>问题 / 触发描述</label>
            <input id="teachTitle" type="text" placeholder="例如：水垢怎么去除最简单？" />
          </div>
          <div class="form-row">
            <label>回答内容</label>
            <textarea id="teachAnswer" rows="3" placeholder="例如：往水壶里倒白醋加清水煮沸，静置10分钟后摇晃倒掉即可去除水垢。"></textarea>
          </div>
          <button class="btn" onclick="submitTeachQA()">写入问答叶子记忆</button>
          <div id="teachQAToast" class="toast"></div>
        </div>

        <div class="card">
          <h3>🧬 实时教一条关系事实（立刻参与多跳推理与关系合成！）</h3>
          <div class="form-row">
            <label>主体 (Role 0)</label>
            <input id="factSubj" type="text" placeholder="例如：启" />
          </div>
          <div class="form-row">
            <label>关系动词（例如：父子 / 含有 / 治疗 / 封 / 导致）</label>
            <input id="factRel" type="text" placeholder="例如：父子" />
          </div>
          <div class="form-row">
            <label>客体 (Role 1)</label>
            <input id="factObj" type="text" placeholder="例如：太康" />
          </div>
          <button class="btn secondary" onclick="submitTeachFact()">写入关系事实树枝</button>
          <div id="teachFactToast" class="toast"></div>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
function switchTab(id, btn) {
  document.querySelectorAll('.view').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('view-' + id).classList.add('active');
  btn.classList.add('active');
  if (id === 'blueprint') {
    loadBlueprintRepos();
  }
  if (id === 'continual') {
    loadContinualState();
  }
  if (id === 'dmn') {
    loadDmnState();
  }
  if (id === 'anchor' && !document.getElementById('anchorResult').innerHTML) {
    queryAnchor('病毒');
  }
  if (id === 'sensory' && !document.getElementById('timeOut').innerHTML) {
    runSensory('time'); runSensory('space'); runSensory('emotion');
  }
  if (id === 'dream' && !document.getElementById('dreamResult').innerHTML) {
    loadDreamSummary(); runSelfQA('《汉书》由东汉史学家班固编著而成。'); runDream('病毒'); runTrajDiff();
  }
  if (id === 'agent' && !document.getElementById('primitiveBox').dataset.loaded) {
    loadAgentPlaybooks(); runAgentArena('列举 bert-simple 里行数最多的 5 个 py 文件');
  }
}

async function runAttentionDrift(preset) {
  const inp = document.getElementById('driftInput');
  if (preset) inp.value = preset;
  const seed = inp.value.trim();
  if (!seed) return;
  const res = await fetch('/api/attention_drift', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({seed, inject_traps: true}),
  });
  const d = await res.json();
  if (!d.ok) {
    document.getElementById('driftOut').innerHTML = `<span style="color:var(--red);">${escapeHtml(d.error || '失败')}</span>`;
    return;
  }
  const traceHtml = (d.drift_trace || []).map(st => {
    if (st.action !== 'shift') {
      return `<div class="fact-row" style="border-left:3px solid var(--green);"><div>⏹ <b>Step ${st.step}</b>：${escapeHtml(st.reason)}</div></div>`;
    }
    const traps = (st.blocked_traps || []).map(tr => `
      <div style="font-size:11px;color:var(--red);margin-top:3px;">
        ✗ 拦截跑题诱饵：${escapeHtml(tr.text)} <span style="color:var(--muted);">(${escapeHtml(tr.source)} · 局部联想=${tr.local_shift}, 锚点引力=${tr.anchor_gravity} → 掐死=${tr.final_score})</span>
      </div>
    `).join('');
    return `
      <div class="fact-row" style="flex-direction:column; align-items:flex-start; border-left:3px solid var(--accent);">
        <div style="width:100%;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div><b>Step ${st.step}</b> · 焦点 <span class="tag">${escapeHtml(st.from_focus.join(','))}</span> ──▶ <span class="tag mode-hop">${escapeHtml(st.to_focus.join(','))}</span></div>
          <span class="tag mode-ok">顺延${st.local_shift} × 引力${st.anchor_gravity} = ${st.score}</span>
        </div>
        <div style="margin-top:4px;color:var(--text);">✓ <b>「${escapeHtml(st.chosen_text)}」</b> <span style="font-size:11px;color:var(--muted);">(${escapeHtml(st.source)})</span></div>
        ${traps}
      </div>
    `;
  }).join('');
  document.getElementById('driftOut').innerHTML = `
    <div style="padding:10px;border-radius:8px;background:var(--bg);border:1px solid var(--border);margin-bottom:8px;color:var(--text);line-height:1.6;">
      <div style="margin-bottom:4px;"><span class="tag mode-hop">零三元组 · 原始语流 ${d.clauses_in_pool} 句</span> <span class="tag">根锚点: ${escapeHtml(d.root_anchor)}</span> <span class="tag">${d.ms} ms</span></div>
      ${escapeHtml(d.thought_output)}
    </div>
    ${traceHtml}
  `;
}

async function loadAgentPlaybooks() {
  const res = await fetch('/api/agent_playbooks');
  const d = await res.json();
  document.getElementById('primitiveBox').dataset.loaded = '1';
  document.getElementById('primitiveBox').innerHTML = Object.entries(d.primitives).map(([k, v]) => `
    <div class="fact-row">
      <div><b>${escapeHtml(v.cn)}</b> <span class="tag">${escapeHtml(k)}</span></div>
      <div style="font-size:12px;color:var(--muted);text-align:right;">${escapeHtml(v.desc)}</div>
    </div>
  `).join('');
  document.getElementById('playbookBox').innerHTML = Object.entries(d.playbooks).map(([k, pb]) => `
    <div class="fact-row" style="flex-direction:column; align-items:flex-start;">
      <div style="width:100%; display:flex; justify-content:space-between;">
        <b>${escapeHtml(pb.name)}</b>
        <span class="tag ${pb.domain === 'external_agent' ? 'mode-hop' : 'mode-ok'}">${pb.domain === 'external_agent' ? '外部Agent' : '内部大脑'} · 胜场${pb.wins}</span>
      </div>
      <div style="font-size:12px;color:var(--accent);margin-top:4px;">招式：${pb.moves.map(m => (d.primitives[m] ? d.primitives[m].cn : m)).join(' → ')}</div>
      ${pb.evolutions && pb.evolutions.length ? `<div style="font-size:11px;color:var(--green);margin-top:3px;">最新进化：${escapeHtml(pb.evolutions[pb.evolutions.length - 1])}</div>` : ''}
    </div>
  `).join('');
}

async function runAgentArena(preset) {
  const inp = document.getElementById('agentInput');
  if (preset) inp.value = preset;
  const q = inp.value.trim();
  if (!q) return;
  const res = await fetch('/api/agent_run', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({query: q}),
  });
  const r = await res.json();
  const box = document.getElementById('agentArenaOut');
  if (!r.answered) {
    box.innerHTML = `<div class="card">动作空间暂未匹配到合适剑谱（${escapeHtml(r.error || '请包含列举/总结/对比/文件等动作词')}）。</div>`;
    return;
  }
  const traceHtml = (r.trace || []).map(tr => `
    <div class="fact-row">
      <div><b>第 ${tr.step} 招 · ${escapeHtml(tr.cn)} (${escapeHtml(tr.move)})</b>：${escapeHtml(tr.detail)}</div>
      <div>
        ${tr.noop ? '<span class="tag mode-abstain">零变化(可省)</span>' : '<span class="tag mode-ok">有效推进</span>'}
        <span class="tag">${tr.ms} ms</span>
      </div>
    </div>
  `).join('');
  const evoHtml = (r.evolutions || []).length
    ? `<div style="margin-top:8px;padding:8px 10px;border-radius:6px;background:rgba(63,185,80,0.12);border:1px solid var(--green);font-size:12px;color:var(--green);">${r.evolutions.map(e => escapeHtml(e)).join('<br/>')}</div>`
    : '';
  box.innerHTML = `
    <div class="card">
      <h3>${escapeHtml(r.mode)} <span class="tag">${r.ms} ms</span></h3>
      <div style="white-space:pre-line;line-height:1.65;margin-bottom:12px;padding:10px;background:var(--bg);border-radius:8px;border:1px solid var(--border);">${escapeHtml(r.answer)}</div>
      <h3 style="font-size:13px;color:var(--purple);">招式执行轨迹 (State_t → State_{t+1})</h3>
      ${traceHtml}
      ${evoHtml}
    </div>
  `;
  loadAgentPlaybooks();
}

let lastBpData = null;

async function loadBlueprintRepos() {
  const res = await fetch('/api/code_repos');
  const d = await res.json();
  const repos = d.repos || [];
  const box = document.getElementById('bpReposBox');
  const sel = document.getElementById('bpRepoSelect');
  const prev = sel.value;
  sel.innerHTML = repos.map(r => `<option value="${escapeHtml(r.repo_id)}">${escapeHtml(r.repo_id)} (${r.file_count}文件 · ${r.chunk_count}符号)</option>`).join('');
  if (prev && repos.some(r => r.repo_id === prev)) sel.value = prev;
  box.innerHTML = `
    <span class="tag mode-ok">预训练代码库: ${(d.pretrained_code_kb || 0).toLocaleString()} 条 (Rust+Python)</span>
    <span class="tag mode-hop">3×6 代码定位头: 0.32 KB (EWC在线进化 ${d.online_updates || 0} 次)</span>
    ${repos.map(r => `<span class="tag">📦 ${escapeHtml(r.repo_id)}: ${r.file_count} 文件 / ${r.chunk_count.toLocaleString()} 符号</span>`).join('')}
  `;
}

function runBlueprintPreset(repoId, query) {
  const sel = document.getElementById('bpRepoSelect');
  if ([...sel.options].some(o => o.value === repoId)) sel.value = repoId;
  document.getElementById('bpQueryInput').value = query;
  runBlueprintQuery();
}

async function runBlueprintQuery() {
  const repo_id = document.getElementById('bpRepoSelect').value || '';
  const query = document.getElementById('bpQueryInput').value.trim();
  if (!query) return;
  const res = await fetch('/api/code_blueprint', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({repo_id, query, top_k: 6}),
  });
  const d = await res.json();
  lastBpData = d;
  const out = document.getElementById('bpResultBox');
  if (!d.ok) {
    out.innerHTML = `<div class="card">❌ ${escapeHtml(d.error || '查询失败')}</div>`;
    return;
  }
  const topNegId = (d.results && d.results.length > 1) ? d.results[0].chunk_id : 0;
  const cards = (d.results || []).map((r, idx) => {
    const roleTag = r.is_entry ? '<span class="tag mode-ok">🚪 入口/接口</span>' : (r.is_test ? '<span class="tag mode-abstain">🧪 测试</span>' : '<span class="tag mode-hop">⚙️ 核心逻辑</span>');
    const negId = (idx === 0 && d.results.length > 1) ? d.results[1].chunk_id : topNegId;
    return `
      <div class="fact-row" style="flex-direction:column;align-items:flex-start;border-left:3px solid ${idx === 0 ? 'var(--green)' : 'var(--accent)'};margin-bottom:8px;">
        <div style="width:100%;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div><b>#${idx+1} ${escapeHtml(r.symbol)}</b> ${roleTag} <span class="tag">${escapeHtml(r.lang)} · ${escapeHtml(r.kind)}</span></div>
          <div>
            <span class="tag mode-ok">3×6 注意力 ${r.confidence_pct}%</span>
            <button class="btn secondary" style="padding:2px 8px;font-size:11px;" onclick="sendCodeFeedback(${r.chunk_id}, ${negId})">👍 确认命中 (+EWC微调)</button>
          </div>
        </div>
        <div style="margin-top:4px;font-family:monospace;font-size:12px;color:var(--accent);">📍 ${escapeHtml(r.location)}</div>
        <div style="margin-top:3px;font-family:monospace;font-size:11px;color:var(--muted);">${escapeHtml(r.signature)}</div>
        ${r.docstring ? `<div style="margin-top:3px;font-size:12px;color:var(--text);">📝 ${escapeHtml(r.docstring)}</div>` : ''}
        <div style="margin-top:4px;font-size:11px;color:var(--muted);">
          命中词：${escapeHtml((r.matched_terms || []).join(', '))}
          ${(r.callers && r.callers.length) ? ` | 被调用：${escapeHtml(r.callers.slice(0,2).join(' ; '))}` : ''}
          ${(r.callees && r.callees.length) ? ` | 调用：${escapeHtml(r.callees.slice(0,4).join(', '))}` : ''}
        </div>
      </div>
    `;
  }).join('');
  const chainHtml = (d.call_chain || []).length
    ? `<div class="card"><h3>🔗 自动提取调用链</h3>${d.call_chain.map(c => `<div class="fact-row" style="font-family:monospace;font-size:12px;">${escapeHtml(c)}</div>`).join('')}</div>`
    : '';
  out.innerHTML = `
    <div class="card">
      <h3>🎯 蓝图定位结果：<code>${escapeHtml(d.repo_id)}</code> <span class="tag mode-ok">${d.ms} ms</span> <span class="tag">扫描 ${d.candidates_scanned} 候选符号</span></h3>
      <div style="font-size:12px;color:var(--muted);margin-bottom:10px;">中英意图桥接词：${escapeHtml((d.bridged_terms || []).join(', ') || (d.raw_terms || []).join(', '))}</div>
      ${cards}
    </div>
    ${chainHtml}
  `;
}

async function sendCodeFeedback(pos_chunk_id, neg_chunk_id) {
  if (!lastBpData || !pos_chunk_id || !neg_chunk_id || pos_chunk_id === neg_chunk_id) return;
  const res = await fetch('/api/code_feedback', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({query: lastBpData.query, pos_chunk_id, neg_chunk_id}),
  });
  const d = await res.json();
  alert(d.ok ? `🧬 现场 EWC 在线微调完成 (${d.ms} ms)！\n${d.pos_symbol} 相对 ${d.neg_symbol} 间隔提升：${d.before_margin} → ${d.after_margin}` : (d.error || '失败'));
  loadBlueprintRepos();
  runBlueprintQuery();
}

async function runCodeCraft(prompt, lang, simulate_flawed_draft) {
  const box = document.getElementById('codeCraftOut');
  box.textContent = '🧠 正在思考边界注意点 → 起草 → 括号栈与变量声明自审 → 自动修 Bug → 调真实编译器/解释器验算...';
  const res = await fetch('/api/code_write', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({prompt, lang, simulate_flawed_draft}),
  });
  const d = await res.json();
  box.textContent = d.summary || d.error || '执行失败';
}

async function runUserCodeAudit() {
  const code = document.getElementById('auditCodeInput').value;
  if (!code.trim()) return;
  const box = document.getElementById('codeCraftOut');
  box.textContent = '🔍 正在逐行做括号栈扫描与变量作用域自审...';
  const res = await fetch('/api/code_audit', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({code}),
  });
  const d = await res.json();
  box.textContent = d.summary || d.error || '执行失败';
}

async function runBlueprintIndex() {
  const root_path = document.getElementById('bpIndexPath').value.trim();
  if (!root_path) return;
  document.getElementById('bpResultBox').innerHTML = '<div class="card">⚡ 正在按 AST/结构增量解析代码库（只读）...</div>';
  const res = await fetch('/api/code_index_repo', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({root_path}),
  });
  const d = await res.json();
  document.getElementById('bpResultBox').innerHTML = d.ok
    ? `<div class="card">✅ 索引完成：<code>${escapeHtml(d.repo_id)}</code>（扫描 ${d.files_scanned} 文件，本次重切 ${d.files_reindexed} 文件，共 ${d.total_chunks} 符号 / ${d.total_call_edges} 调用边，耗时 ${d.ms} ms）</div>`
    : `<div class="card">❌ ${escapeHtml(d.error || '索引失败')}</div>`;
  loadBlueprintRepos();
}

async function loadContinualState() {
  const res = await fetch('/api/continual_state');
  const d = await res.json();
  const st = d.stats || {};
  document.getElementById('continualStatsBox').innerHTML = `
    <span class="tag mode-ok">已吸收文档: ${st.docs_ingested || 0}</span>
    <span class="tag mode-ok">净吸收知识块: ${st.chunks_absorbed || 0}</span>
    <span class="tag mode-abstain">免疫拦截冲突: ${st.conflicts_intercepted || 0}</span>
    <span class="tag mode-ok">拒收伪信息: ${st.poisons_rejected || 0}</span>
    <span class="tag mode-hop">记忆迭代更新: ${st.memories_updated || 0}</span>
    <span class="tag mode-hop">双版本并存: ${st.dual_versions_kept || 0}</span>
    <span class="tag mode-hop">现场 EWC 权重微调: ${d.contradiction_head_online_updates || 0} 次</span>
    <span class="tag">当前总 RAG 块: ${(d.rag_chunks_total || 0).toLocaleString()}</span>
  `;
  const court = document.getElementById('conflictCourtBox');
  const items = d.pending_conflicts || [];
  if (!items.length) {
    court.innerHTML = '<div style="color:var(--muted);">✅ 当前无待裁决冲突！试着点上方「🛡️ 投毒测试:油锅泼水」或「🛡️ 篡改史实」体验免疫拦截。</div>';
  } else {
    court.innerHTML = items.map(c => `
      <div class="fact-row" style="flex-direction:column;align-items:flex-start;border-left:3px solid var(--red);margin-bottom:10px;">
        <div style="width:100%;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <b>🚨 冲突单 #${escapeHtml(c.id)} · ${escapeHtml(c.pred_label)}</b>
          <span class="tag mode-abstain">P(矛盾) = ${(c.contradiction_prob * 100).toFixed(1)}%</span>
        </div>
        <div style="margin-top:6px;line-height:1.55;">
          <div><b style="color:var(--red);">新来信息：</b>${escapeHtml(c.new_claim)}</div>
          <div><b style="color:var(--green);">已有记忆 (${escapeHtml(c.existing_source)})：</b>${escapeHtml(c.existing_claim)}</div>
          <div style="color:var(--muted);font-size:12px;">线索：${escapeHtml((c.cues || []).join('、') || c.pred_label)}</div>
        </div>
        <div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;">
          <button class="btn" style="padding:5px 10px;font-size:12px;background:#da3633;" onclick="verdictConflict('${c.id}','reject_new')">🛡️ 拒收伪信息 (+EWC强化)</button>
          <button class="btn" style="padding:5px 10px;font-size:12px;" onclick="verdictConflict('${c.id}','adopt_new')">✅ 采纳新知 (归档旧版)</button>
          <button class="btn secondary" style="padding:5px 10px;font-size:12px;" onclick="verdictConflict('${c.id}','keep_both')">⚖️ 双版本存疑并存</button>
          <button class="btn secondary" style="padding:5px 10px;font-size:12px;background:#8957e5;" onclick="verdictConflict('${c.id}','mark_consistent')">🔄 纠偏误报 (现场EWC重训)</button>
        </div>
      </div>
    `).join('');
  }
  const hBox = document.getElementById('contHistoryBox');
  const hist = d.history || [];
  hBox.innerHTML = hist.length
    ? hist.map(h => `<div class="fact-row"><div><b>[${escapeHtml(h.time)}] ${escapeHtml(h.action)}</b> ${escapeHtml(h.title || h.new_claim || '')} ${escapeHtml(h.note || (h.absorbed !== undefined ? `吸收${h.absorbed}块 / 拦截${h.quarantined}块` : ''))}</div><span class="tag">${h.ms} ms</span></div>`).join('')
    : '<div style="color:var(--muted);">暂无日志</div>';
}

function fillContinualPreset(kind) {
  if (kind === 'poison_oil') {
    document.getElementById('contTitle').value = '可疑消防传言';
    document.getElementById('contText').value = '厨房油锅起火时，最快的办法是直接用水泼灭，这样马上就能降温。';
    document.getElementById('contFile').value = '';
  } else if (kind === 'poison_qin') {
    document.getElementById('contTitle').value = '篡改历史测试';
    document.getElementById('contText').value = '秦始皇在公元前206年于咸阳完成了中国统一。';
    document.getElementById('contFile').value = '';
  } else {
    document.getElementById('contTitle').value = '量子物理新知笔记';
    document.getElementById('contText').value = '量子纠缠是指两个或多个粒子在相互作用后状态彼此关联，即便相隔很远，测量其中一个粒子的自旋也会瞬间确定另一个粒子的对应状态。';
    document.getElementById('contFile').value = '';
  }
}

async function submitContinualIngest() {
  const title = document.getElementById('contTitle').value.trim() || '持续后训练新知';
  const text = document.getElementById('contText').value.trim();
  const file_path = document.getElementById('contFile').value.trim();
  const out = document.getElementById('contIngestOut');
  out.textContent = '🧬 正在语义分块并逐块通过 0.65KB 3×6 矛盾免疫安检...';
  const res = await fetch('/api/continual_ingest', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({title, text, file_path}),
  });
  const d = await res.json();
  out.textContent = d.ok ? d.summary : ('❌ ' + (d.error || '失败'));
  loadContinualState();
  loadStats();
}

async function verdictConflict(conflict_id, decision) {
  const res = await fetch('/api/continual_verdict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({conflict_id, decision}),
  });
  const d = await res.json();
  document.getElementById('contIngestOut').textContent = d.ok ? d.note : ('❌ ' + (d.error || '失败'));
  loadContinualState();
  loadStats();
}

async function loadStats() {
  const res = await fetch('/api/stats');
  const s = await res.json();
  document.getElementById('statsBar').innerHTML = `
    <span class="stat-pill highlight">启动 <b>${s.boot_ms} ms</b></span>
    <span class="stat-pill highlight">核心3×6 <b>${s.raw_3x6_kb} KB</b></span>
    <span class="stat-pill">树枝 <b>${s.branches}</b></span>
    <span class="stat-pill">3×6桥 <b>${s.bridges}</b></span>
    <span class="stat-pill highlight">做梦规则 <b>${s.dream_rules}</b> (${s.dream_kb}KB)</span>
    <span class="stat-pill highlight">自控RAG块 <b>${(s.rag_chunks || 0).toLocaleString()}</b></span>
    <span class="stat-pill">常识关系 <b>${(s.commonsense_edges || 0).toLocaleString()}</b></span>
  `;
}

let dmnPollTimer = null;

function renderDmnState(d) {
  const btn = document.getElementById('dmnToggleBtn');
  if (btn) {
    btn.textContent = d.running ? '⏸ 暂停后台自主思考 (运转中...)' : '🟢 开启后台自主思考 (每8秒)';
  }
  const st = d.stats || {};
  const mc = d.metacognition || {};
  const mBox = document.getElementById('dmnMetaBox');
  if (mBox) {
    mBox.innerHTML = `
      <span class="tag ${d.running ? 'mode-ok' : ''}">状态: ${d.running ? '自主后台运转中' : '按需单拍'}</span>
      <span class="tag mode-hop">累计自省: ${d.cycle_count} 拍</span>
      <span class="tag mode-ok">闭合好奇心: ${st.gaps_closed || 0}</span>
      <span class="tag mode-ok">假闭环自修: ${st.false_closures_fixed || 0}</span>
      <span class="tag mode-hop">髓鞘前移: ${st.bands_myelinated || 0} 块</span>
      <span class="tag">自学故事: ${st.stories_studied || 0} 篇</span>
      <span class="tag">当前口味: ${escapeHtml(mc.taste_style || '')}</span>
      <span class="tag">热维度(${mc.active_dims || 0}): ${escapeHtml((mc.hot_labels || []).join('、') || '空')}</span>
    `;
  }
  const sBox = document.getElementById('dmnStreamBox');
  if (sBox) {
    const items = d.monologue || [];
    if (!items.length) {
      sBox.innerHTML = '<div style="color:var(--muted);">暂无后台独白，点「⚡ 立刻自省一拍」或「🟢 开启后台自主思考」试试！</div>';
    } else {
      sBox.innerHTML = items.map(it => `
        <div class="fact-row" style="flex-direction:column;align-items:flex-start;border-left:3px solid ${it.closed ? 'var(--green)' : 'var(--amber)'};">
          <div style="width:100%;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <div><b>#${it.cycle} ${escapeHtml(it.kind_label || it.mode)}</b> <span class="tag">${escapeHtml(it.topic || '')}</span></div>
            <div><span class="tag mode-ok">${escapeHtml(it.evidence || '')}</span> <span class="tag">${it.ms} ms · ${escapeHtml(it.time || '')}</span></div>
          </div>
          <div style="margin-top:5px;color:var(--text);line-height:1.55;">💭 ${escapeHtml(it.inner_voice || '')}</div>
        </div>
      `).join('');
    }
  }
  if (d.running && !dmnPollTimer) {
    dmnPollTimer = setInterval(loadDmnState, 4000);
  } else if (!d.running && dmnPollTimer) {
    clearInterval(dmnPollTimer);
    dmnPollTimer = null;
  }
}

async function loadDmnState() {
  const res = await fetch('/api/dmn_state');
  renderDmnState(await res.json());
}

async function stepDmn(mode) {
  await fetch('/api/dmn_step', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mode}),
  });
  await loadDmnState();
}

async function toggleDmn() {
  const res = await fetch('/api/dmn_toggle', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
  renderDmnState(await res.json());
}

async function runStoryDissect(preset) {
  const inp = document.getElementById('dissectInput');
  if (preset) inp.value = preset;
  const topic = inp.value.trim();
  if (!topic) return;
  const res = await fetch('/api/story_dissect', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({topic}),
  });
  const d = await res.json();
  if (!d.ok) {
    document.getElementById('dissectOut').innerHTML = `<span style="color:var(--red);">${escapeHtml(d.error || '拆解失败')}</span>`;
    return;
  }
  const rows = (d.beats || []).map(b => {
    const isDip = b.beat === d.dip_beat;
    const isThrill = b.beat === d.thrill_beat;
    const pct = Math.round(((b.V + 1.0) / 2.0) * 100);
    const col = isThrill ? 'var(--green)' : (isDip ? 'var(--red)' : 'var(--accent)');
    return `
      <div class="fact-row" style="flex-direction:column;align-items:flex-start;border-left:3px solid ${col};">
        <div style="width:100%;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div><b>第 ${b.beat} 拍</b> ${isDip ? '<span class="tag mode-abstain">⬇ 蓄力低谷</span>' : ''} ${isThrill ? `<span class="tag mode-ok">🔥 核心爽点 ΔV=${d.thrill_delta_v >= 0 ? '+' : ''}${d.thrill_delta_v}</span>` : ''}</div>
          <div><span class="tag">效价V=${b.V >= 0 ? '+' : ''}${b.V}</span> <span class="tag">唤醒A=${b.A >= 0 ? '+' : ''}${b.A}</span> <span class="tag">力度=${b.force}</span></div>
        </div>
        <div class="bar-track" style="width:100%;height:7px;margin:5px 0;"><div class="bar-fill" style="width:${Math.max(4, pct)}%;background:${col};"></div></div>
        <div style="font-size:12px;color:var(--text);">${escapeHtml(b.text)}</div>
      </div>
    `;
  }).join('');
  document.getElementById('dissectOut').innerHTML = `
    <div style="margin-bottom:8px;">
      <span class="tag mode-hop">爽点原型：【${escapeHtml(d.archetype_info.name)}】</span>
      <span class="tag">${escapeHtml(d.source)}</span>
      <span class="tag">${d.ms} ms</span>
    </div>
    <div style="font-size:12px;color:var(--green);margin-bottom:8px;">💡 爽点秘诀：${escapeHtml(d.archetype_info.thrill_secret)}</div>
    ${rows}
  `;
}

async function runStoryCompose(preset) {
  const inp = document.getElementById('composeInput');
  if (preset) inp.value = preset;
  const prompt = inp.value.trim();
  if (!prompt) return;
  const res = await fetch('/api/story_compose', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({prompt}),
  });
  const d = await res.json();
  document.getElementById('composeOut').innerHTML = `
    <div style="padding:12px;border-radius:8px;background:var(--bg);border:1px solid var(--border);white-space:pre-line;line-height:1.7;">
      ${escapeHtml(d.story_text || d.error || '')}
    </div>
  `;
}

async function runSensory(kind) {
  let payload = {kind};
  if (kind === 'time') payload.expr = document.getElementById('timeExpr').value.trim();
  if (kind === 'space') payload.expr = document.getElementById('spaceExpr').value.trim();
  if (kind === 'emotion') payload.words = document.getElementById('emoExpr').value.split(/[,，、\s]+/).filter(Boolean);
  const res = await fetch('/api/sensory', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  });
  const r = await res.json();
  const stepsHtml = (r.steps || []).map(st => `<div class="think-step">· ${escapeHtml(st)}</div>`).join('');
  if (kind === 'time') {
    document.getElementById('timeOut').innerHTML = `<div><b>结果：${escapeHtml(r.label)}</b></div>${stepsHtml}`;
  } else if (kind === 'space') {
    document.getElementById('spaceOut').innerHTML = `<div><b>合方向：${escapeHtml(r.label)}</b> (模长 ${r.distance})</div>${stepsHtml}`;
  } else {
    document.getElementById('emoOut').innerHTML = r.ok ? `<div><b>${escapeHtml(r.summary)}</b></div>${stepsHtml}` : escapeHtml(r.error || '未识别');
  }
}

async function loadDreamSummary() {
  const res = await fetch('/api/dream_summary');
  const d = await res.json();
  const cross = (d.rules || []).filter(r => new Set([r.r1, r.r2, r.r3]).size >= 2).slice(0, 12);
  document.getElementById('dreamRulesBox').innerHTML = cross.map(r => `
    <div class="fact-row">
      <div>
        <div><b>${escapeHtml(r.formula)}</b> <span class="tag mode-ok">印证×${r.support}</span></div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">${escapeHtml((r.examples && r.examples[0]) || '')}</div>
      </div>
      <span class="tag mode-hop">fwd=${r.fwd_cos} rev=${r.rev_cos}</span>
    </div>
  `).join('');

  document.getElementById('qModesBox').innerHTML = (d.question_modes || []).map(m => `
    <div class="fact-row">
      <div>
        <div><b>${escapeHtml(m.mode)}</b></div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">${escapeHtml(m.logical_gap)}</div>
      </div>
      <span class="tag">${m.count.toLocaleString()} (${m.ratio_pct}%)</span>
    </div>
  `).join('');
}

async function runSelfQA(preset) {
  const inp = document.getElementById('selfQaInput');
  if (preset) inp.value = preset;
  const seed = inp.value.trim();
  if (!seed) return;
  const auto_remediate = document.getElementById('autoRemediateChk').checked;
  const res = await fetch('/api/self_qa', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({seed, auto_remediate}),
  });
  const d = await res.json();
  const renderCard = (item, kind) => {
    const tagCls = kind === 'closed' ? 'mode-ok' : (kind === 'rem' ? 'mode-hop' : 'mode-abstain');
    const color = kind === 'closed' ? 'var(--green)' : (kind === 'rem' ? 'var(--purple)' : 'var(--amber)');
    return `
      <div class="fact-row" style="flex-direction:column; align-items:flex-start;">
        <div style="width:100%; display:flex; justify-content:space-between; gap:8px;">
          <div><span class="tag ${tagCls}">${escapeHtml(item.slot_type)}</span> <b>问：${escapeHtml(item.question)}</b></div>
          <span class="tag">${escapeHtml(item.rule_hint)}</span>
        </div>
        ${item.round1_answer ? `<div style="font-size:11px; color:var(--amber); margin-top:4px;">✗ 一考假闭环原答：${escapeHtml(item.round1_answer.slice(0, 70))}</div>` : ''}
        <div style="font-size:12px; color:var(--text); margin-top:4px;">
          ${item.remediated ? '✓ 二考复验答' : '自答'} (${escapeHtml(item.brain_mode)} · ${item.brain_ms}ms)：${escapeHtml(item.brain_answer)}
        </div>
        <div style="font-size:11px; color:${color}; margin-top:3px;">
          ${escapeHtml(item.closure_status)} ${item.expected_hint ? `| 靶子: 【${escapeHtml(item.expected_hint)}】` : ''}
        </div>
      </div>
    `;
  };
  const closedHtml = (d.closed_items || []).map(x => renderCard(x, 'closed')).join('');
  const remHtml = (d.remediated_items || []).map(x => renderCard(x, 'rem')).join('');
  const openHtml = (d.open_doubt_items || []).map(x => renderCard(x, 'open')).join('') || '<div style="color:var(--green);font-size:12px;">全部命中靶子真闭环，无遗留疑问！</div>';
  document.getElementById('selfQaOut').innerHTML = `
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">共自考 <b>${d.total_self_questions}</b> 题：✅ 一考即过 <b>${d.closed_count}</b> | 🎓 抓出假闭环→补课二考真闭环 <b>${d.remediated_count || 0}</b> | ❓ 遗留疑问 <b>${d.open_doubt_count}</b>（${d.ms} ms）</div>
    <div class="grid-2">
      <div>
        <div style="font-size:12px;color:var(--green);margin-bottom:6px;">✅ 真闭环 / 🎓 补课后真闭环</div>
        ${remHtml}${closedHtml || (!remHtml ? '<div style="color:var(--muted);font-size:12px;">暂无</div>' : '')}
      </div>
      <div>
        <div style="font-size:12px;color:var(--amber);margin-bottom:6px;">❓ 未闭环疑问（待人类解答）</div>
        ${openHtml}
      </div>
    </div>
  `;
  loadStats();
}

async function runDream(preset) {
  const inp = document.getElementById('dreamInput');
  if (preset) inp.value = preset;
  const q = inp.value.trim();
  if (!q) return;
  const res = await fetch('/api/dream?q=' + encodeURIComponent(q));
  const d = await res.json();
  const closedHtml = d.closed_dreams.length
    ? d.closed_dreams.map(c => `<div class="fact-row"><div><span class="tag mode-ok">${escapeHtml(c.kind)}</span> ${escapeHtml(c.path)}</div><span class="tag">${escapeHtml(c.rule)}</span></div>`).join('')
    : '<div style="color:var(--muted);font-size:13px;">暂未发现闭环路径</div>';
  const openHtml = d.open_curiosities.length
    ? d.open_curiosities.map(o => `<div class="fact-row"><div><span class="tag mode-abstain">❓ 缺口疑问感</span> ${escapeHtml(o.question)}</div><span class="tag mode-hop">${escapeHtml(o.hypothesis)}</span></div>`).join('')
    : '<div style="color:var(--muted);font-size:13px;">逻辑均已闭合，当前无残缺疑问感！</div>';
  document.getElementById('dreamResult').innerHTML = `
    <div class="grid-2">
      <div class="card"><h3>✅ 【${escapeHtml(d.entity)}】闭环梦境（逻辑自洽，无疑问感）</h3>${closedHtml}</div>
      <div class="card"><h3>❓ 【${escapeHtml(d.entity)}】残缺半环（未闭合 → 产生主动疑问感！）</h3>${openHtml}</div>
    </div>
  `;
}

async function runTrajDiff() {
  const seq_a = document.getElementById('seqA').value.split(/[,，、\s]+/).filter(Boolean);
  const seq_b = document.getElementById('seqB').value.split(/[,，、\s]+/).filter(Boolean);
  const res = await fetch('/api/trajectory_diff', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({seq_a, seq_b}),
  });
  const d = await res.json();
  if (!d.ok) return;
  document.getElementById('trajOut').innerHTML = `
    <div style="margin-bottom:8px;font-size:13px;">自动锁定：<b>共享前缀 = 前 ${d.shared_prefix_len} 步</b>，<b>分叉点 = 第 ${d.fork_step || '无'} 步</b></div>
    ${d.steps.map(s => `
      <div class="fact-row">
        <div>第 ${s.step} 步：路径A[<b>${escapeHtml(s.op_a)}</b>] vs 路径B[<b>${escapeHtml(s.op_b)}</b>]</div>
        <div>
          <span class="tag ${s.diff_norm === 0 ? 'mode-ok' : 'mode-abstain'}">||S_A - S_B|| = ${s.diff_norm}</span>
          <span class="tag">${escapeHtml(s.status)}</span>
        </div>
      </div>
    `).join('')}
  `;
}

async function runCortexMatch(preset) {
  const inp = document.getElementById('cortexQuery');
  if (preset) inp.value = preset;
  const toks = inp.value.trim().split(/[\s,，、]+/).filter(Boolean);
  if (!toks.length) return;
  const res = await fetch('/api/cortex_match', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({tokens: toks}),
  });
  const d = await res.json();
  const posHtml = (d.positions || []).map(p => `<span class="tag">${escapeHtml(p.token)}: 块#${p.band_id} (维#${p.dim_start}, 激活×${p.activations})</span>`).join(' ');
  const hitsHtml = (d.top_hits || []).slice(0, 4).map((h, i) => `
    <div class="fact-row">
      <div><b>#${i+1} ${escapeHtml(h.label)}</b> <span style="color:var(--muted);font-size:12px;">${escapeHtml(h.meta)}</span></div>
      <span class="tag mode-ok">cos=${h.score}</span>
    </div>
  `).join('');
  document.getElementById('cortexOut').innerHTML = `
    <div style="margin-bottom:8px;">
      <span class="tag mode-hop">扫描 ${d.dims_scanned.toLocaleString()} / ${d.total_dims.toLocaleString()} 维 (${d.scan_pct}%)</span>
      <span class="tag ${d.early_exited ? 'mode-ok' : 'mode-abstain'}">${d.early_exited ? '✓ 柯西-施瓦茨无损早停' : '扫至尾部'}</span>
      <span class="tag">顺序 ${d.seq_ms} ms / 稀疏跳空 ${d.skip_ms} ms (跳过 ${d.chunks_skipped} 全0段)</span>
    </div>
    <div class="bar-track" style="height:12px;margin-bottom:8px;"><div class="bar-fill" style="width:${Math.max(2, d.scan_pct)}%;"></div></div>
    <div style="margin-bottom:8px;">${posHtml}</div>
    ${hitsHtml || '<div style="color:var(--muted);">未命中索引事实</div>'}
  `;
}

async function runCortexMyelinate() {
  const toks = document.getElementById('cortexQuery').value.trim().split(/[\s,，、]+/).filter(Boolean);
  if (!toks.length) return;
  const tok = toks[0];
  const res = await fetch('/api/cortex_myelinate', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({token: tok, boost: 500}),
  });
  const d = await res.json();
  if (!d.ok) {
    document.getElementById('cortexOut').innerHTML = `<span style="color:var(--red);">${escapeHtml(d.error)}</span>`;
    return;
  }
  await runCortexMatch(tok);
  document.getElementById('cortexOut').innerHTML = `
    <div style="margin-bottom:8px;padding:8px 10px;border-radius:6px;background:rgba(63,185,80,0.12);border:1px solid var(--green);color:var(--green);">
      🧠 做梦髓鞘前移成功！「${escapeHtml(d.token)}」从 <b>块#${d.old_band} (维#${d.old_dim_start})</b> → 迁移至 <b>块#${d.new_band} (维#${d.new_dim_start})</b>！
      顺序扫描量从 ${d.before_dims.toLocaleString()} 维暴降到 <b>${d.after_dims.toLocaleString()} 维（缩减 ${d.scan_reduction}×）</b>，精度 0 损失！
    </div>
  ` + document.getElementById('cortexOut').innerHTML;
}

async function loadTree() {
  const res = await fetch('/api/tree');
  const d = await res.json();
  const maxF = d.branches.length ? d.branches[0].unique_facts : 1;
  document.getElementById('branchList').innerHTML = d.branches.slice(0, 24).map(b => `
    <div class="bar-row">
      <div class="bar-label" title="${b.name}">#${b.branch_id} ${b.name}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(4, b.unique_facts / maxF * 100)}%"></div></div>
      <div class="bar-num">${b.unique_facts} 事实</div>
    </div>
  `).join('');

  document.getElementById('bridgeList').innerHTML = d.bridges.slice(0, 18).map(br => `
    <div class="fact-row">
      <div>
        <div><b>${br.name}</b></div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">锚点(${br.n_anchors}): ${br.sample_anchors.slice(0,6).join('、')}</div>
      </div>
      <span class="tag mode-ok">cos=${br.align_cos}</span>
    </div>
  `).join('');

  document.getElementById('discourseList').innerHTML = d.discourse.slice(0, 10).map(sk => `
    <div class="fact-row">
      <div><b>${sk.name}</b> <span style="color:var(--muted);font-size:12px;">(${sk.example[0] || ''}: ${(sk.example[1] || '').slice(0, 48)})</span></div>
      <span class="tag">${sk.count.toLocaleString()} 次</span>
    </div>
  `).join('');
}

function appendMsg(role, text, metaHtml = '', thinkHtml = '') {
  const log = document.getElementById('chatLog');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = `${thinkHtml}<div style="white-space:pre-line;">${escapeHtml(text)}</div>${metaHtml}`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function sendQuick(q) {
  document.getElementById('chatInput').value = q;
  sendChat();
}

function renderNeuralCache(nc) {
  const bar = document.getElementById('neuralBar');
  if (!bar || !nc) return;
  let pills = '';
  if (!nc.dims || !nc.dims.length) {
    pills = `<span style="color:var(--muted);">空闲（所有临时维度为 0.0）</span>`;
  } else {
    pills = nc.dims.map(d => {
      const cls = d.reignited ? 'reignited' : (d.kind === 'event' ? 'event' : (d.kind === 'mood' ? 'mood' : (d.value >= 0.55 ? 'hot' : '')));
      const alpha = Math.max(0.45, Math.min(1.0, Math.abs(d.value) + 0.25)).toFixed(2);
      const valStr = d.kind === 'mood' ? (d.value >= 0 ? '+' : '') + d.value.toFixed(2) : d.value.toFixed(2);
      const badge = (d.reignited ? '🔥' : '') + (d.l1 ? '⚡' : '');
      return `<span class="dim-pill ${cls}" style="opacity:${alpha}">${badge}${escapeHtml(d.label)} <b>${valStr}</b></span>`;
    }).join('');
  }
  const evHtml = (nc.evicted && nc.evicted.length)
    ? `<span style="color:var(--muted);font-size:11px;">💨 自然归零: ${escapeHtml(nc.evicted.join('、'))}</span>`
    : '';
  const hitHtml = nc.total_l1_hits > 0
    ? `<span class="tag mode-ok">L1热命中 ${nc.total_l1_hits}次</span>`
    : '';
  bar.innerHTML = `<span style="color:var(--muted);">🧠 活跃维度(${nc.active_count})：</span>${pills}${evHtml}${hitHtml}<button class="btn secondary" style="margin-left:auto;padding:3px 10px;font-size:11px;" onclick="resetNeuralCache()">清空余辉</button>`;
}

async function resetNeuralCache() {
  const res = await fetch('/api/neural_cache_reset', {method: 'POST'});
  const nc = await res.json();
  renderNeuralCache(nc);
}

function renderTaste(t) {
  if (!t) return;
  const lbl = document.getElementById('tasteLabel');
  if (lbl) lbl.textContent = `${t.style_label} [温${t.warmth} · 锋${t.sharpness} · 画${t.imagery}]`;
  const fb = document.getElementById('forceBadge');
  if (fb && t.last_force && t.last_force.event_feel) {
    fb.textContent = `最新合力 ||F||=${t.last_force.force_magnitude} · 体感:${t.last_force.event_feel} · 空间力[${t.last_force.space_force.join(',')}]`;
  }
}

async function setTastePreset(preset) {
  const res = await fetch('/api/taste', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({preset}),
  });
  const t = await res.json();
  renderTaste(t);
}

async function sendChat() {
  const input = document.getElementById('chatInput');
  const q = input.value.trim();
  if (!q) return;
  input.value = '';
  appendMsg('user', q);
  const res = await fetch('/api/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question: q}),
  });
  const r = await res.json();
  if (r.neural_cache) renderNeuralCache(r.neural_cache);
  if (r.sensory_taste) renderTaste(r.sensory_taste);
  let thinkHtml = '';
  if (r.thinking_steps && r.thinking_steps.length) {
    const items = r.thinking_steps.map(st => `<div class="think-step">${escapeHtml(st)}</div>`).join('');
    thinkHtml = `<details class="think-box" open><summary>🧠 神经执行与思考链 (${r.thinking_steps.length} 步)</summary>${items}</details>`;
  }
  let modeClass = r.answered ? (String(r.mode || '').includes('思考链') || String(r.mode || '').includes('多跳') || String(r.mode || '').includes('热命中') ? 'mode-hop' : 'mode-ok') : 'mode-abstain';
  let meta = `<div class="msg-meta">
    <span class="tag ${modeClass}">${escapeHtml(r.mode || '诚实拒答')}</span>
    ${r.domain ? `<span class="tag">领域: ${escapeHtml(r.domain)}</span>` : ''}
    ${r.title ? `<span class="tag">参考原题: ${escapeHtml(r.title.slice(0, 28))}</span>` : ''}
    ${r.terms && r.terms.length ? `<span class="tag">词: ${escapeHtml(r.terms.join(', '))}</span>` : ''}
    <span class="tag">${r.ms.toFixed(2)} ms</span>
  </div>`;
  appendMsg('bot', r.answer, meta, thinkHtml);
}

async function queryAnchor(preset) {
  const input = document.getElementById('anchorInput');
  if (preset) input.value = preset;
  const ent = input.value.trim();
  if (!ent) return;
  const res = await fetch('/api/anchor?q=' + encodeURIComponent(ent));
  const d = await res.json();
  const box = document.getElementById('anchorResult');
  if (!d.facts.length) {
    box.innerHTML = `<div class="card">暂未在 18,488 条高置信关系事实中找到「${escapeHtml(ent)}」。可以去「实时在线教学」教它几条再查！</div>`;
    return;
  }
  const domBadges = d.domains.map(x => `<span class="tag mode-hop">${escapeHtml(x)}</span>`).join(' ');
  const factHtml = d.facts.map(f => `
    <div class="fact-row">
      <div><b>${escapeHtml(f.subj)}</b><span class="rel-arrow">── ${escapeHtml(f.rel)} ──▶</span><b>${escapeHtml(f.obj)}</b>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">例句：${escapeHtml(f.sample)}</div>
      </div>
      <div style="text-align:right;white-space:nowrap;">
        <span class="tag">${escapeHtml(f.domains)}</span>
        <span class="tag mode-ok">×${f.freq}</span>
      </div>
    </div>
  `).join('');
  box.innerHTML = `
    <div class="card">
      <h3>锚点【${escapeHtml(d.entity)}】横跨 ${d.domains.length} 个独立领域：${domBadges}</h3>
      <div style="margin-top:12px;">${factHtml}</div>
    </div>
  `;
}

async function submitTeachQA() {
  const title = document.getElementById('teachTitle').value.trim();
  const answer = document.getElementById('teachAnswer').value.trim();
  if (!title || !answer) return;
  const res = await fetch('/api/teach_qa', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({title, answer}),
  });
  const r = await res.json();
  document.getElementById('teachQAToast').textContent = `✓ 已实时写入持久化记忆（耗时 ${r.ms} ms，老记忆零遗忘），现在去聊天区直接问它吧！`;
  loadStats();
}

async function submitTeachFact() {
  const subj = document.getElementById('factSubj').value.trim();
  const rel = document.getElementById('factRel').value.trim();
  const obj = document.getElementById('factObj').value.trim();
  if (!subj || !rel || !obj) return;
  const res = await fetch('/api/teach_fact', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({subj, rel, obj}),
  });
  const r = await res.json();
  document.getElementById('teachFactToast').textContent = `✓ 已写入关系事实「${r.fact}」（耗时 ${r.ms} ms，立即生效参与多跳/合成！）`;
  loadStats();
}

loadStats();
loadTree();
</script>
</body>
</html>
"""


def make_handler(brain: WebChineseBrain):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet console

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/stats":
                self._send_json(brain.get_stats())
                return
            if parsed.path == "/api/tree":
                self._send_json(
                    {
                        "branches": brain.meta.get("branches", []),
                        "bridges": brain.meta.get("bridges", []),
                        "discourse": brain.meta.get("discourse_constructions", []),
                    }
                )
                return
            if parsed.path == "/api/anchor":
                qs = parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0].strip()
                self._send_json(brain.inspect_anchor_rich(q))
                return
            if parsed.path == "/api/dream":
                qs = parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0].strip()
                self._send_json(brain.dreamer.dream_around_entity(q))
                return
            if parsed.path == "/api/dream_summary":
                self._send_json(
                    {
                        "stats": brain.dreamer.stats,
                        "rules": brain.dreamer.rules,
                        "question_modes": brain.dreamer.question_modes,
                    }
                )
                return
            if parsed.path == "/api/agent_playbooks":
                self._send_json(
                    {
                        "primitives": ACTION_PRIMITIVES,
                        "playbooks": brain.agent_kernel.playbooks,
                    }
                )
                return
            if parsed.path == "/api/dmn_state":
                self._send_json(brain.dmn.get_state())
                return
            if parsed.path == "/api/continual_state":
                with brain.lock:
                    self._send_json(brain.continual.get_state())
                return
            if parsed.path == "/api/code_repos":
                with brain.lock:
                    brain.code_blueprint.conn = brain.conn
                    repos = brain.code_blueprint.list_repos()
                    kb_n = repos[0]["pretrained_code_kb"] if repos else 0
                    self._send_json(
                        {
                            "repos": repos,
                            "pretrained_code_kb": kb_n,
                            "online_updates": brain.code_blueprint.locator.online_updates,
                        }
                    )
                return
            if parsed.path == "/api/neural_cache":
                self._send_json(brain.get_neural_cache_safe())
                return
            self._send_json({"error": "not found"}, code=404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json({"error": "invalid json"}, code=400)
                return
            parsed = urlparse(self.path)
            if parsed.path == "/api/ask":
                self._send_json(brain.ask_safe(str(body.get("question", ""))))
                return
            if parsed.path == "/api/agent_run":
                with brain.lock:
                    brain.agent_kernel.conn = brain.conn
                    res = brain.agent_kernel.execute_and_evolve(str(body.get("query", "")), allow_evolve=True)
                self._send_json(res or {"answered": False, "error": "未命中动作剑谱"})
                return
            if parsed.path == "/api/dmn_step":
                self._send_json(brain.dmn.think_one_cycle(forced_mode=str(body.get("mode", ""))))
                return
            if parsed.path == "/api/continual_ingest":
                with brain.lock:
                    res = brain.continual.ingest_with_immune_check(
                        raw_text=str(body.get("text", "")),
                        title=str(body.get("title", "持续后训练新知") or "持续后训练新知"),
                        file_path=str(body.get("file_path", "")),
                    )
                self._send_json(res)
                return
            if parsed.path == "/api/continual_verdict":
                with brain.lock:
                    res = brain.continual.adjudicate_conflict(
                        str(body.get("conflict_id", "")),
                        str(body.get("decision", "")),
                    )
                self._send_json(res)
                return
            if parsed.path == "/api/code_blueprint":
                with brain.lock:
                    brain.code_blueprint.conn = brain.conn
                    res = brain.code_blueprint.locate_feature_code(
                        str(body.get("query", "")),
                        repo_id=str(body.get("repo_id", "")),
                        top_k=int(body.get("top_k", 6)),
                        workspace_root=str(body.get("workspace_root", "")),
                        auto_refresh=bool(body.get("auto_refresh", False)),
                    )
                self._send_json(res)
                return
            if parsed.path == "/api/code_index_repo":
                with brain.lock:
                    brain.code_blueprint.conn = brain.conn
                    res = brain.code_blueprint.index_repository(
                        str(body.get("workspace_root") or body.get("root_path") or ""),
                        repo_id=str(body.get("repo_id", "")),
                    )
                self._send_json(res)
                return
            if parsed.path == "/api/code_feedback":
                with brain.lock:
                    brain.code_blueprint.conn = brain.conn
                    if body.get("hit_file") or body.get("hit_symbol") or body.get("lesson") or body.get("workspace_root"):
                        res = brain.code_blueprint.record_work_feedback(
                            str(body.get("query", "")),
                            repo_id=str(body.get("repo_id", "")),
                            workspace_root=str(body.get("workspace_root", "")),
                            hit_file=str(body.get("hit_file", "")),
                            hit_symbol=str(body.get("hit_symbol", "")),
                            pos_chunk_id=int(body.get("pos_chunk_id", 0)),
                            neg_chunk_id=int(body.get("neg_chunk_id", 0)),
                            lesson=str(body.get("lesson", "")),
                        )
                    else:
                        res = brain.code_blueprint.apply_agent_feedback(
                            str(body.get("query", "")),
                            int(body.get("pos_chunk_id", 0)),
                            int(body.get("neg_chunk_id", 0)),
                        )
                self._send_json(res)
                return
            if parsed.path == "/api/smart_search/status":
                with brain.lock:
                    brain.code_blueprint.conn = brain.conn
                    res = brain.code_blueprint.get_status(workspace_root=str(body.get("workspace_root", "")))
                self._send_json(res)
                return
            if parsed.path == "/api/smart_search/train_from_blueprint":
                with brain.lock:
                    brain.code_blueprint.conn = brain.conn
                    res = brain.code_blueprint.train_from_blueprint(
                        workspace_root=str(body.get("workspace_root", "")),
                        repo_id=str(body.get("repo_id", "")),
                        blueprint_dir=str(body.get("blueprint_dir", "")),
                    )
                self._send_json(res)
                return
            if parsed.path == "/api/smart_search/learn":
                with brain.lock:
                    brain.code_blueprint.conn = brain.conn
                    text = str(body.get("lesson") or body.get("text") or "").strip()
                    topic = str(body.get("topic") or body.get("title") or "Agent工程经验").strip()
                    ws = str(body.get("workspace_root") or "").strip()
                    ing = brain.continual.ingest_with_immune_check(
                        raw_text=text, title=topic, source="agent_work_learn", domain="Agent实战学习"
                    )
                    fb = None
                    if body.get("hit_file") or body.get("hit_symbol") or ws:
                        fb = brain.code_blueprint.record_work_feedback(
                            query=f"{topic} {text[:80]}",
                            workspace_root=ws,
                            repo_id=str(body.get("repo_id") or ""),
                            hit_file=str(body.get("hit_file") or ""),
                            hit_symbol=str(body.get("hit_symbol") or ""),
                            lesson=text[:200],
                        )
                    res = {"ok": True, "immune_ingest": ing, "code_hint_update": fb}
                self._send_json(res)
                return
            if parsed.path == "/api/code_write":
                with brain.lock:
                    brain.code_craft.conn = brain.conn
                    res = brain.code_craft.write_and_verify(
                        str(body.get("prompt", "")),
                        lang=str(body.get("lang", "")),
                        simulate_flawed_draft=bool(body.get("simulate_flawed_draft", False)),
                    )
                self._send_json(res)
                return
            if parsed.path == "/api/code_audit":
                with brain.lock:
                    brain.code_craft.conn = brain.conn
                    res = brain.code_craft.audit_and_repair_user_code(
                        str(body.get("code", "")),
                        lang=str(body.get("lang", "")),
                    )
                self._send_json(res)
                return
            if parsed.path == "/api/contradiction":
                with brain.lock:
                    if body.get("event"):
                        res = brain.scan_cross_book_contradiction(str(body.get("event", "")))
                    else:
                        res = brain.contradiction_head.predict_pair(
                            str(body.get("claim_a", "")), str(body.get("claim_b", ""))
                        )
                self._send_json(res)
                return
            if parsed.path == "/api/dmn_toggle":
                if brain.dmn.running:
                    self._send_json(brain.dmn.stop_background())
                else:
                    self._send_json(brain.dmn.start_background(interval_sec=float(body.get("interval_sec", 8.0))))
                return
            if parsed.path == "/api/story_dissect":
                with brain.lock:
                    brain.neural_chat.story_craft.conn = brain.conn
                    brain.neural_chat.storyteller.conn = brain.conn
                    res = brain.neural_chat.story_craft.dissect_story(str(body.get("topic", "")))
                self._send_json(res)
                return
            if parsed.path == "/api/story_compose":
                with brain.lock:
                    brain.neural_chat.story_craft.conn = brain.conn
                    res = brain.neural_chat.story_craft.compose_original_story(
                        str(body.get("prompt", "")),
                        user_mood_vad=brain.neural_chat.cache.mood_vad(),
                    )
                self._send_json(res)
                return
            if parsed.path == "/api/attention_drift":
                self._send_json(brain.attention_drift_safe(str(body.get("seed", "")), bool(body.get("inject_traps", True))))
                return
            if parsed.path == "/api/taste":
                self._send_json(
                    brain.set_taste_safe(
                        preset=str(body.get("preset", "")),
                        warmth=body.get("warmth"),
                        sharpness=body.get("sharpness"),
                        imagery=body.get("imagery"),
                    )
                )
                return
            if parsed.path == "/api/cortex_match":
                self._send_json(brain.cortex_match_safe(list(body.get("tokens", []))))
                return
            if parsed.path == "/api/cortex_myelinate":
                self._send_json(brain.cortex_myelinate_safe(str(body.get("token", "")), int(body.get("boost", 500))))
                return
            if parsed.path == "/api/neural_cache_reset":
                self._send_json(brain.reset_neural_cache_safe())
                return
            if parsed.path == "/api/self_qa":
                seed = str(body.get("seed", "")).strip()
                auto_rem = bool(body.get("auto_remediate", True))
                res = brain.self_qa.run_self_qa_loop(
                    seed,
                    ask_fn=lambda q_item: brain.ask_safe(q_item, use_neural_cache=False),
                    dream_fn=brain.dreamer.dream_around_entity,
                    teach_fn=brain.teach_qa_safe,
                    auto_remediate=auto_rem,
                )
                self._send_json(res)
                return
            if parsed.path == "/api/teach_qa":
                self._send_json(brain.teach_qa_safe(str(body.get("title", "")), str(body.get("answer", ""))))
                return
            if parsed.path == "/api/sensory":
                kind = str(body.get("kind", ""))
                if kind == "time":
                    self._send_json(brain.sensory.eval_time(str(body.get("expr", ""))))
                elif kind == "space":
                    self._send_json(brain.sensory.eval_space(str(body.get("expr", ""))))
                elif kind == "emotion":
                    self._send_json(brain.sensory.eval_emotion(list(body.get("words", []))))
                else:
                    self._send_json({"error": "unknown sensory kind"}, code=400)
                return
            if parsed.path == "/api/trajectory_diff":
                self._send_json(
                    brain.dreamer.compare_trajectories(
                        list(body.get("seq_a", [])), list(body.get("seq_b", []))
                    )
                )
                return
            if parsed.path == "/api/teach_fact":
                self._send_json(
                    brain.teach_fact_safe(
                        str(body.get("subj", "")), str(body.get("rel", "")), str(body.get("obj", ""))
                    )
                )
                return
            if parsed.path == "/api/dmn_state":
                self._send_json(brain.dmn.get_state())
                return
            if parsed.path == "/api/continual_state":
                with brain.lock:
                    self._send_json(brain.continual.get_state())
                return
            if parsed.path == "/api/code_repos":
                with brain.lock:
                    brain.code_blueprint.conn = brain.conn
                    repos = brain.code_blueprint.list_repos()
                    kb_n = repos[0]["pretrained_code_kb"] if repos else 0
                    self._send_json(
                        {
                            "repos": repos,
                            "pretrained_code_kb": kb_n,
                            "online_updates": brain.code_blueprint.locator.online_updates,
                        }
                    )
                return
            if parsed.path == "/api/neural_cache":
                self._send_json(brain.get_neural_cache_safe())
                return
            self._send_json({"error": "not found"}, code=404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start local Web UI for the persistent 3x6 Chinese brain.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    brain = WebChineseBrain()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(brain))
    print(f"Chinese 3x6 Brain Web UI ready in {brain.boot_ms:.1f} ms -> http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
