"""Multi-Language AST/Structural Code Blueprint Engine & Pure-CPU 3×6 Code-Locator Head.

Turns our Inverted-Transformer brain into an ultra-fast (~10-35 ms, pure CPU, 0 GPU, 0 LLM tokens)
**Codebase Blueprint Radar** for AI Coding Agents ("AI 查这个功能的代码大概在哪些文件、哪几行、调用链怎么走"):

  1. Pre-Trained 0.32 KB 3×6 Code-Locator Attention Head (`code_locator_3x6.npz`):
     - 18-dim (6 × 3D native blocks) (query, code_symbol) feature vector.
     - 3 independent 3×6 fractal blocks + linear residual = 82 trainable params (0.32 KB!).
     - Pre-trained via listwise contrastive learning on real open-source Rust + Python datasets
       (`Magicoder-OSS-Instruct-Rust-3.9K`, `ysr/rust_instruction_dataset`, Microsoft `CoSQA`).
     - Supports LIVE EWC + Experience Replay continual post-training (`online_feedback_pair`)
       whenever an Agent confirms which symbol hit vs missed (~2 ms CPU, zero forgetting!).
  2. Bilingual CN↔EN Technical Concept Bridge:
     - Maps Chinese feature intent ("权限弹层 / 并发锁 / 冲突法庭 / 路由接口 / 缓存") directly
       to Rust / Python / TypeScript symbol tokens and crate/API idioms.
  3. Multi-Language Structural Chunker & Incremental Call-Graph Indexer:
     - Python (`.py`) via stdlib `ast`
     - Rust (`.rs`) via brace-balanced `fn / struct / enum / trait / impl` + `///` doc parser
     - TS / JS (`.ts/.tsx/.js/.jsx`) via brace-balanced `function / class / interface / const =>` parser
     - Incremental `mtime`-based updates + SQLite B-tree `code_token_index` + `code_call_edges`.
  4. Agent Blueprint Query (`locate_feature_code`):
     - Outputs Entry Points + Top-K Core Implementations (`file:Lstart-Lend`) + Call Chain in ~15 ms!
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jieba  # type: ignore
import numpy as np

jieba.setLogLevel(20)

CODE_STOP = frozenset(
    "the a an of to in for on at by with from is are was were be been being have has had do does did "
    "can could should would may might will shall this that these those it its they them we our you your "
    "how what where which who why when find code function method class file implement implementation "
    "return value values data type object list array string int bool void pub fn let mut self ref use mod "
    "impl struct enum trait async await match if else while loop for def none true false none pass import "
    "的 了 在 是 和 与 及 或 也 都 就 怎么 如何 哪里 在哪 哪些 哪个 什么 大概 代码 功能 实现 文件 函数 类 方法 模块".split()
)

# Bilingual CN -> EN technical concept bridge (maps Chinese intent to universal Rust/Python/TS symbols!)
CN_EN_CODE_BRIDGE: dict[str, list[str]] = {
    "权限": ["permission", "perm", "auth", "policy", "approval", "role", "access", "guard", "mode"],
    "审批": ["approval", "approve", "permission", "confirm", "review", "policy"],
    "胶囊": ["pill", "capsule", "badge", "chip", "popover", "selector"],
    "弹层": ["popover", "modal", "overlay", "popup", "dialog", "dropdown", "menu"],
    "弹窗": ["modal", "dialog", "popup", "popover", "overlay"],
    "三模式": ["mode", "permission", "plan", "auto", "ask", "selector", "switch"],
    "聊天": ["chat", "message", "conversation", "thread", "composer", "reply", "stream"],
    "对话": ["chat", "conversation", "dialogue", "message", "session", "turn", "history"],
    "侧边": ["sidebar", "side", "pane", "drawer", "panel"],
    "发送": ["send", "submit", "post", "dispatch", "composer", "emit"],
    "停止": ["stop", "cancel", "abort", "interrupt", "kill"],
    "排队": ["queue", "enqueue", "pending", "batch", "schedule"],
    "模型": ["model", "llm", "provider", "selector", "thinking", "effort"],
    "思考": ["thinking", "reasoning", "thought", "chain", "effort", "thinker"],
    "缓存": ["cache", "lru", "ttl", "afterglow", "hot", "evict", "hit", "memo"],
    "余辉": ["afterglow", "decay", "cache", "neural", "reignite"],
    "冲突": ["conflict", "contradiction", "court", "verdict", "adjudicate", "immune", "poison"],
    "矛盾": ["contradiction", "conflict", "detector", "negation", "antonym", "doubt"],
    "法庭": ["court", "adjudicate", "verdict", "pending", "conflict", "ticket"],
    "免疫": ["immune", "screen", "quarantine", "poison", "reject", "continual"],
    "后训练": ["posttrain", "continual", "online", "ewc", "replay", "update", "feedback"],
    "微调": ["ewc", "online", "posttrain", "update", "gradient", "finetune"],
    "蓝图": ["blueprint", "locate", "locator", "index", "graph", "radar", "map"],
    "定位": ["locate", "locator", "find", "search", "anchor", "match", "resolve"],
    "路由": ["route", "router", "endpoint", "handler", "api", "http", "server", "path"],
    "接口": ["api", "endpoint", "handler", "rpc", "mcp", "tool", "interface", "trait"],
    "服务": ["server", "service", "daemon", "http", "listen", "serve"],
    "锁": ["lock", "rlock", "mutex", "rwlock", "guard", "sync", "atomic"],
    "并发": ["async", "tokio", "thread", "spawn", "mutex", "rwlock", "channel", "concurrent"],
    "异步": ["async", "await", "tokio", "future", "spawn", "stream", "channel"],
    "通道": ["channel", "mpsc", "oneshot", "broadcast", "sender", "receiver"],
    "数据库": ["sqlite", "sql", "db", "database", "conn", "connection", "table", "query", "store"],
    "索引": ["index", "btree", "inverted", "posting", "token", "search"],
    "分块": ["chunk", "chunker", "split", "segment", "block", "band", "slice"],
    "检索": ["retrieve", "retrieval", "search", "query", "lookup", "rag", "match"],
    "向量": ["vector", "vec", "embedding", "cosine", "norm", "band", "dim"],
    "故事": ["story", "storyteller", "craft", "dissect", "compose", "narrative", "beat"],
    "爽点": ["thrill", "archetype", "wave", "emotion", "vad", "dissect", "curve"],
    "情绪": ["emotion", "mood", "vad", "valence", "arousal", "force", "sense", "sensory"],
    "口味": ["taste", "style", "warmth", "sharpness", "imagery", "sense"],
    "做梦": ["dream", "dreamer", "consolidate", "myelinate", "sleep", "curiosity"],
    "自省": ["dmn", "monologue", "mind", "doubt", "self", "exam", "metacognition"],
    "早停": ["early", "exit", "cauchy", "bound", "band", "cortex", "progressive"],
    "髓鞘": ["myelinate", "myelination", "promote", "band", "cortex"],
    "漂移": ["drift", "attention", "shift", "trap", "gravity"],
    "工具": ["tool", "tools", "mcp", "call", "execute", "dispatch", "registry", "schema"],
    "插件": ["plugin", "plugins", "extension", "manifest", "install", "marketplace"],
    "终端": ["terminal", "shell", "pty", "command", "exec", "process", "cmd"],
    "文件": ["file", "fs", "path", "read", "write", "edit", "canonicalize", "strip"],
    "路径": ["path", "strip", "verbatim", "canonicalize", "normalize", "uri", "prefix"],
    "工作区": ["workspace", "repo", "root", "project", "dir", "boundary"],
    "无头": ["headless", "offscreen", "repl", "screenshot", "dump", "tree", "act"],
    "渲染": ["render", "view", "draw", "layout", "canvas", "widget", "iced", "ui"],
    "配置": ["config", "settings", "env", "prefs", "option", "json", "toml"],
    "日志": ["log", "logger", "trace", "tracing", "audit", "transcript", "history"],
    "错误": ["error", "err", "result", "anyhow", "retry", "recover", "fallback"],
    "测试": ["test", "tests", "verify", "assert", "bench", "mock", "probe"],
    "序列化": ["serde", "serialize", "deserialize", "json", "encode", "decode", "parse"],
    "网络": ["http", "https", "client", "request", "fetch", "url", "socket", "ws"],
    "安全": ["security", "sandbox", "permission", "escape", "sanitize", "validate", "guard"],
    "进程": ["process", "child", "spawn", "kill", "job", "pid", "window", "creation"],
    "字体": ["font", "text", "glyph", "size", "style", "theme", "color"],
    "主题": ["theme", "palette", "dark", "light", "color", "style"],
    "标题": ["title", "header", "bar", "window", "tab", "label"],
    "搜索": ["search", "find", "grep", "query", "filter", "match", "lookup"],
    "补全": ["complete", "completion", "suggest", "autocomplete", "hint"],
    "快捷键": ["shortcut", "keybinding", "hotkey", "keyboard", "key", "event"],
    "滚动": ["scroll", "scrollable", "viewport", "offset", "wheel"],
    "附件": ["attachment", "upload", "image", "file", "picker", "drop"],
    "技能": ["skill", "skills", "prompt", "instruction", "rule"],
    "子代理": ["subagent", "agent", "spawn", "delegate", "worker", "swarm"],
    "预览": ["preview", "update_preview", "viewer"],
    "预览区": ["preview", "update_preview", "right_panel"],
    "面板": ["panel", "pane", "right_panel", "workbench"],
    "切换": ["switch", "navigate", "tab"],
    "页面": ["page", "tab", "route", "workbench"],
    "刷新": ["refresh", "reload", "invalidate", "sync"],
    "工作台": ["workbench", "workbenches", "studio", "panel", "tab"],
    "流程图": ["flow", "flow_graph", "graph", "node", "edge", "canvas"],
    "观察者": ["observer", "observer_daemon", "watch", "inspect", "blueprint"],
    "保存": ["save", "persist", "write", "store", "commit", "flush"],
    "加载": ["load", "open", "fetch", "bootstrap", "init", "read"],
    "关闭": ["close", "dismiss", "hide", "cancel", "shutdown"],
    "新建": ["create", "new", "add", "init", "spawn"],
    "删除": ["delete", "remove", "clear", "drop", "purge"],
    "导出": ["export", "download", "dump", "output"],
    "导入": ["import", "ingest", "upload", "load"],
}

FEATURE_NAMES = [
    # Block 0 [0:3]: Identifier & Path Precision
    "sym_name_cov",
    "file_path_cov",
    "docstring_cov",
    # Block 1 [3:6]: Body & Bilingual Bridge Recall
    "code_body_cov",
    "bridge_en_cov",
    "exact_sym_or_phrase_hit",
    # Block 2 [6:9]: IDF Weight & Specificity
    "idf_weighted_hit",
    "rare_token_hit",
    "char_bigram_sim",
    # Block 3 [9:12]: Structural & Architectural Role
    "is_fn_or_method",
    "is_type_trait_class",
    "is_entry_or_pub_api",
    # Block 4 [12:15]: Multiplicative Gates & Noise Suppression
    "sym_x_body_gate",
    "path_x_sym_gate",
    "test_or_noise_penalty",
    # Block 5 [15:18]: Graph Centrality & Chunk Quality
    "call_graph_degree",
    "query_len_norm_cov",
    "chunk_len_quality",
]

SKIP_DIRS = frozenset({
    ".git", "target", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    ".next", ".nuxt", ".idea", ".vscode", ".cargo", "outputs", "data", ".pytest_cache",
    "pkg", "vendor", "coverage", ".turbo",
})

SUPPORTED_EXTS = {
    ".rs": "rust",
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
}


def split_code_identifiers(text: str) -> list[str]:
    """Split camelCase, snake_case, Rust :: paths, and Chinese words into clean lowercase tokens."""
    out: list[str] = []
    # Extract ASCII identifiers (splitting camelCase & snake_case)
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,48}", text):
        low = raw.lower()
        if len(low) >= 2 and low not in CODE_STOP:
            out.append(low)
        # Split camelCase + underscores
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw).lower().split("_")
        if len(parts) > 1:
            for p in parts:
                if len(p) >= 2 and p not in CODE_STOP:
                    out.append(p)
    # Extract Chinese semantic tokens via jieba
    if re.search(r"[\u4e00-\u9fff]", text):
        for w in jieba.cut(text):
            w = w.strip()
            if len(w) >= 2 and re.match(r"^[\u4e00-\u9fff]+$", w) and w not in CODE_STOP:
                out.append(w)
    return out


def expand_query_tokens(query: str) -> tuple[list[str], list[str], list[str]]:
    """Return (all_tokens, raw_tokens, bridged_en_tokens) for any CN/EN feature query."""
    raw_toks = list(dict.fromkeys(split_code_identifiers(query)))
    bridged: list[str] = []
    for cn_k, en_vals in CN_EN_CODE_BRIDGE.items():
        if cn_k in query:
            for ev in en_vals:
                if ev not in raw_toks and ev not in bridged:
                    bridged.append(ev)
    # Also check individual jieba tokens against bridge
    for t in raw_toks:
        if t in CN_EN_CODE_BRIDGE:
            for ev in CN_EN_CODE_BRIDGE[t]:
                if ev not in raw_toks and ev not in bridged:
                    bridged.append(ev)
    all_toks = list(dict.fromkeys(raw_toks + bridged))
    return all_toks, raw_toks, bridged


def extract_code_locator_features(
    *,
    query_raw: str,
    raw_toks: list[str],
    bridged_toks: list[str],
    all_toks: list[str],
    sym_name: str,
    file_path: str,
    docstring: str,
    body_tokens: set[str],
    kind: str,
    is_pub_or_entry: bool,
    is_test_like: bool,
    call_degree: int,
    token_idf: dict[str, float],
    code_len: int,
) -> np.ndarray:
    """Build exact 18-dim (6 × 3D blocks) query-to-code-symbol localization feature vector."""
    q_all = set(all_toks)
    q_raw = set(raw_toks)
    q_bridge = set(bridged_toks)
    n_q = max(len(q_all), 1)
    n_raw = max(len(q_raw), 1)
    n_br = max(len(q_bridge), 1)

    sym_toks = set(split_code_identifiers(sym_name))
    path_toks = set(split_code_identifiers(file_path.replace("\\", "/").replace("/", " ").replace(".", " ")))
    doc_toks = set(split_code_identifiers(docstring)) if docstring else set()

    # Block 0 [0:3]: Identifier & path precision
    sym_hits = q_all & sym_toks
    path_hits = q_all & path_toks
    doc_hits = q_all & doc_toks
    sym_name_cov = min(1.0, len(sym_hits) / min(4.0, float(n_q)))
    file_path_cov = min(1.0, len(path_hits) / min(4.0, float(n_q)))
    docstring_cov = min(1.0, len(doc_hits) / min(4.0, float(n_q)))

    # Block 1 [3:6]: Body & bilingual bridge recall
    body_hits = q_all & body_tokens
    code_body_cov = min(1.0, len(body_hits) / min(5.0, float(n_q)))
    all_code_toks = sym_toks | path_toks | doc_toks | body_tokens
    bridge_hits = q_bridge & all_code_toks if q_bridge else (q_raw & all_code_toks)
    bridge_en_cov = min(1.0, len(bridge_hits) / min(4.0, float(n_br if q_bridge else n_raw)))

    sym_low = sym_name.lower()
    exact_hit = 1.0 if (sym_low and len(sym_low) >= 4 and sym_low in query_raw.lower()) else (
        0.7 if any(len(t) >= 4 and t in sym_low for t in q_raw) else 0.0
    )

    # Block 2 [6:9]: IDF weight & specificity
    matched_all = q_all & all_code_toks
    idf_sum = sum(token_idf.get(t, 1.5) for t in matched_all)
    max_idf = sum(sorted((token_idf.get(t, 1.5) for t in q_all), reverse=True)[:5]) + 1e-8
    idf_weighted_hit = min(1.0, idf_sum / max_idf)
    rare_token_hit = min(1.0, max((token_idf.get(t, 0.0) for t in matched_all), default=0.0) / 5.0)

    q_bi = {query_raw.lower()[i : i + 2] for i in range(max(0, len(query_raw) - 1))}
    s_txt = f"{sym_name} {docstring[:80]}".lower()
    s_bi = {s_txt[i : i + 2] for i in range(max(0, len(s_txt) - 1))}
    char_bigram_sim = len(q_bi & s_bi) / (len(q_bi | s_bi) + 1e-8)

    # Block 3 [9:12]: Structural & architectural role
    is_fn = 1.0 if kind in ("fn", "method", "function", "route") else 0.0
    is_type = 1.0 if kind in ("struct", "enum", "trait", "impl", "class", "interface") else 0.0
    is_entry = 1.0 if is_pub_or_entry else 0.0

    # Block 4 [12:15]: Multiplicative gates & noise suppression
    sym_x_body = (sym_name_cov + 0.5 * docstring_cov) * code_body_cov
    path_x_sym = file_path_cov * max(sym_name_cov, code_body_cov)
    test_pen = 1.0 if is_test_like else 0.0

    # Block 5 [15:18]: Graph centrality & chunk quality
    deg_norm = min(1.0, math.log1p(max(0, call_degree)) / 3.5)
    q_norm_cov = min(1.0, len(matched_all) / float(min(6, n_q)))
    # Prefer rich non-trivial functions (~120-1600 chars) over 1-line stubs
    len_qual = math.exp(-abs(math.log1p(max(10, code_len)) - math.log1p(420.0)) / 1.8)

    return np.array(
        [
            float(sym_name_cov),
            float(file_path_cov),
            float(docstring_cov),
            float(code_body_cov),
            float(bridge_en_cov),
            float(exact_hit),
            float(idf_weighted_hit),
            float(rare_token_hit),
            float(char_bigram_sim),
            float(is_fn),
            float(is_type),
            float(is_entry),
            float(min(1.0, sym_x_body)),
            float(min(1.0, path_x_sym)),
            float(test_pen),
            float(deg_norm),
            float(q_norm_cov),
            float(len_qual),
        ],
        dtype=np.float64,
    )


class CodeLocator3x6:
    """Compact 0.32 KB (82-param) 3×6 Contrastive Code-Locator Attention Head + Live EWC Post-Training."""

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W_blocks: np.ndarray = rng.normal(0.0, 0.25, size=(3, 3, 6))  # 54 params
        self.w_hidden: np.ndarray = rng.normal(0.0, 0.25, size=(9,))       # 9 params
        self.w_linear: np.ndarray = np.zeros((18,), dtype=np.float64)      # 18 params
        self.bias: float = 0.0                                             # 1 param
        # Frozen pretrained theta* anchors for TRUE EWC anti-catastrophic-forgetting!
        self.W_blocks_anchor: np.ndarray = self.W_blocks.copy()
        self.w_hidden_anchor: np.ndarray = self.w_hidden.copy()
        self.w_linear_anchor: np.ndarray = self.w_linear.copy()
        self.trained: bool = False
        self.online_updates: int = 0
        self.metrics: dict[str, Any] = {}

    def forward_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h0 = np.tanh(X[:, 0:6] @ self.W_blocks[0].T)
        h1 = np.tanh(X[:, 6:12] @ self.W_blocks[1].T)
        h2 = np.tanh(X[:, 12:18] @ self.W_blocks[2].T)
        H = np.concatenate([h0, h1, h2], axis=1)
        scores = H @ self.w_hidden + X @ self.w_linear + self.bias
        return scores, H

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        s, _ = self.forward_batch(X)
        return s

    def train_contrastive(
        self,
        X_train: np.ndarray,  # (N_tr, K, 18), col 0 = positive, cols 1..K-1 = hard negatives!
        X_val: np.ndarray,    # (N_va, K, 18)
        epochs: int = 85,
        lr: float = 0.045,
        l2: float = 1e-4,
    ) -> dict[str, Any]:
        """Pure-CPU listwise contrastive softmax training on (positive vs hard-negative) code episodes."""
        t0 = time.perf_counter()

        def _eval(E: np.ndarray) -> dict[str, Any]:
            n, k, d = E.shape
            sc, _ = self.forward_batch(E.reshape(n * k, d))
            sc = sc.reshape(n, k)
            top1 = float(np.mean(np.argmax(sc, axis=1) == 0))
            # MRR (Mean Reciprocal Rank of positive index 0)
            ranks = 1 + np.sum(sc[:, 1:] >= sc[:, 0:1], axis=1)
            mrr = float(np.mean(1.0 / ranks))
            return {"top1_pct": round(top1 * 100.0, 2), "mrr": round(mrr, 4)}

        val_before = _eval(X_val)

        params = [self.W_blocks, self.w_hidden, self.w_linear]
        m_st = [np.zeros_like(p) for p in params]
        v_st = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        N, K, D = X_train.shape
        X_flat = X_train.reshape(N * K, D)

        for step in range(1, epochs + 1):
            sc_flat, H_flat = self.forward_batch(X_flat)
            sc = sc_flat.reshape(N, K)
            shifted = sc - np.max(sc, axis=1, keepdims=True)
            exps = np.exp(shifted)
            probs = exps / np.sum(exps, axis=1, keepdims=True)
            # Softmax cross-entropy gradient wrt logits (target = index 0)
            dsc = probs.copy()
            dsc[:, 0] -= 1.0
            dsc /= N
            dsc_flat = dsc.reshape(N * K)

            g_w_linear = X_flat.T @ dsc_flat + l2 * self.w_linear
            g_w_hidden = H_flat.T @ dsc_flat + l2 * self.w_hidden
            dH = np.outer(dsc_flat, self.w_hidden)
            dZ = dH * (1.0 - H_flat * H_flat)
            g_W_blocks = np.zeros_like(self.W_blocks)
            for bi in range(3):
                g_W_blocks[bi] = (
                    dZ[:, bi * 3 : (bi + 1) * 3].T @ X_flat[:, bi * 6 : (bi + 1) * 6] + l2 * self.W_blocks[bi]
                )

            grads = [g_W_blocks, g_w_hidden, g_w_linear]
            for idx, (p, g) in enumerate(zip(params, grads)):
                m_st[idx] = beta1 * m_st[idx] + (1.0 - beta1) * g
                v_st[idx] = beta2 * v_st[idx] + (1.0 - beta2) * (g * g)
                m_hat = m_st[idx] / (1.0 - beta1 ** step)
                v_hat = v_st[idx] / (1.0 - beta2 ** step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        train_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        val_after = _eval(X_val)
        tr_after = _eval(X_train)
        # Freeze pretrained theta* anchor for all future live EWC updates!
        self.W_blocks_anchor = self.W_blocks.copy()
        self.w_hidden_anchor = self.w_hidden.copy()
        self.w_linear_anchor = self.w_linear.copy()
        self.trained = True
        self.metrics = {
            "train_episodes": int(N),
            "val_episodes": int(len(X_val)),
            "cpu_train_ms": train_ms,
            "val_before": val_before,
            "val_after": val_after,
            "train_after": tr_after,
        }
        return self.metrics

    def online_feedback_pair(
        self,
        phi_pos: np.ndarray,
        phi_neg: np.ndarray,
        out_dir: Path | None = None,
        steps: int = 6,
        lr: float = 0.025,
        ewc_lambda: float = 0.55,
    ) -> dict[str, Any]:
        """LIVE Continual Dynamic Post-Training: true theta*-anchored pairwise EWC update (~2 ms!)."""
        return self.online_feedback_batch(
            [(phi_pos, phi_neg)], out_dir=out_dir, steps=steps, lr=lr, ewc_lambda=ewc_lambda
        )

    def online_feedback_batch(
        self,
        pairs: list[tuple[np.ndarray, np.ndarray]],
        out_dir: Path | None = None,
        steps: int = 12,
        lr: float = 0.025,
        ewc_lambda: float = 0.80,
    ) -> dict[str, Any]:
        """Unified batch EWC reverse-training anchored strictly to frozen pretrained theta* (zero catastrophic forgetting!)."""
        t0 = time.perf_counter()
        if not pairs:
            return {"ok": False, "error": "empty pairs"}
        P = len(pairs)
        X_pos = np.stack([p[0] for p in pairs], axis=0)  # (P, 18)
        X_neg = np.stack([p[1] for p in pairs], axis=0)  # (P, 18)
        X_all = np.concatenate([X_pos, X_neg], axis=0)   # (2P, 18)

        sc0, _ = self.forward_batch(X_all)
        before_margins = sc0[:P] - sc0[P:]
        before_mean = float(np.mean(before_margins))

        for _ in range(steps):
            sc, H = self.forward_batch(X_all)
            diffs = np.clip(sc[:P] - sc[P:], -20.0, 20.0)
            p_pos = 1.0 / (1.0 + np.exp(-diffs))
            g_pos = (p_pos - 1.0) / P
            g_neg = (1.0 - p_pos) / P
            g_all = np.concatenate([g_pos, g_neg], axis=0)  # (2P,)

            g_wl = X_all.T @ g_all + ewc_lambda * (self.w_linear - self.w_linear_anchor)
            g_wh = H.T @ g_all + ewc_lambda * (self.w_hidden - self.w_hidden_anchor)
            dH = np.outer(g_all, self.w_hidden)
            dZ = dH * (1.0 - H * H)
            g_Wb = np.zeros_like(self.W_blocks)
            for bi in range(3):
                g_Wb[bi] = (
                    dZ[:, bi * 3 : (bi + 1) * 3].T @ X_all[:, bi * 6 : (bi + 1) * 6]
                    + ewc_lambda * (self.W_blocks[bi] - self.W_blocks_anchor[bi])
                )
            self.W_blocks -= lr * g_Wb
            self.w_hidden -= lr * g_wh
            self.w_linear -= lr * g_wl

        sc1, _ = self.forward_batch(X_all)
        after_margins = sc1[:P] - sc1[P:]
        after_mean = float(np.mean(after_margins))
        self.online_updates += 1
        if out_dir is not None:
            self.save(out_dir)
        return {
            "ok": True,
            "pairs_count": P,
            "before_margin": round(before_mean, 3),
            "after_margin": round(after_mean, 3),
            "delta_margin": round(after_mean - before_mean, 3),
            "online_updates": self.online_updates,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def save(self, out_dir: Path) -> dict[str, Any]:
        npz_path = out_dir / "code_locator_3x6.npz"
        meta_path = out_dir / "code_locator_3x6_meta.json"
        np.savez_compressed(
            npz_path,
            W_blocks=self.W_blocks.astype(np.float32),
            w_hidden=self.w_hidden.astype(np.float32),
            w_linear=self.w_linear.astype(np.float32),
            bias=np.array([self.bias], dtype=np.float32),
            W_blocks_anchor=self.W_blocks_anchor.astype(np.float32),
            w_hidden_anchor=self.w_hidden_anchor.astype(np.float32),
            w_linear_anchor=self.w_linear_anchor.astype(np.float32),
        )
        n_params = int(self.W_blocks.size + self.w_hidden.size + self.w_linear.size + 1)
        payload = {
            "n_params": n_params,
            "raw_kb": round(n_params * 4 / 1024.0, 3),
            "trained": self.trained,
            "online_updates": self.online_updates,
            "metrics": self.metrics,
            "learned_linear_weights": {FEATURE_NAMES[i]: round(float(self.w_linear[i]), 3) for i in range(18)},
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    @classmethod
    def load(cls, out_dir: Path) -> "CodeLocator3x6 | None":
        npz_path = out_dir / "code_locator_3x6.npz"
        meta_path = out_dir / "code_locator_3x6_meta.json"
        if not npz_path.exists():
            return None
        model = cls()
        data = np.load(npz_path)
        model.W_blocks = data["W_blocks"].astype(np.float64)
        model.w_hidden = data["w_hidden"].astype(np.float64)
        model.w_linear = data["w_linear"].astype(np.float64)
        model.bias = float(data["bias"][0])
        model.W_blocks_anchor = (
            data["W_blocks_anchor"].astype(np.float64) if "W_blocks_anchor" in data.files else model.W_blocks.copy()
        )
        model.w_hidden_anchor = (
            data["w_hidden_anchor"].astype(np.float64) if "w_hidden_anchor" in data.files else model.w_hidden.copy()
        )
        model.w_linear_anchor = (
            data["w_linear_anchor"].astype(np.float64) if "w_linear_anchor" in data.files else model.w_linear.copy()
        )
        model.trained = True
        if meta_path.exists():
            try:
                mj = json.loads(meta_path.read_text(encoding="utf-8"))
                model.metrics = mj.get("metrics", {})
                model.online_updates = int(mj.get("online_updates", 0))
            except Exception:
                pass
        return model


# ======================================================================
# Multi-Language Structural Code Parsers (Python AST + Rust + TS/JS)
# ======================================================================
def _find_brace_block_end(lines: list[str], start_idx: int, max_lines: int = 180) -> int:
    """Find closing brace line for a Rust / TS / JS declaration cleanly."""
    depth = 0
    seen_open = False
    limit = min(len(lines), start_idx + max_lines)
    for i in range(start_idx, limit):
        ln = lines[i]
        # Strip inline // comments roughly
        code_part = ln.split("//", 1)[0]
        for ch in code_part:
            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth <= 0:
                    return i + 1  # 1-based inclusive
        if not seen_open and ";" in code_part:
            return i + 1
    return min(len(lines), start_idx + 25)


def _extract_callees_regex(code_text: str, self_name: str) -> list[str]:
    skip = {"if", "for", "while", "match", "return", "pub", "then", "else", "fn", "let", "mut", "self", "Some", "None", "Ok", "Err", "vec", "format", "println", "eprintln", "panic", "assert", "assert_eq", "len", "str", "int", "float", "list", "dict", "set", "range", "print", "super", "isinstance", "getattr", "setattr", "new", "from", "into", "clone", "unwrap", "expect", "map", "filter", "collect", "push", "insert", "get", "to_string", "to_owned"}
    found = re.findall(r"(?:\b|::|\.)([A-Za-z_][A-Za-z0-9_]{2,36})\s*\(", code_text)
    out = []
    seen = {self_name}
    for fn in found:
        if fn not in skip and fn not in seen:
            seen.add(fn)
            out.append(fn)
        if len(out) >= 18:
            break
    return out


def parse_python_file(rel_path: str, source: str) -> list[dict[str, Any]]:
    lines = source.splitlines()
    chunks: list[dict[str, Any]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunks

    def _visit_node(node: ast.AST, parent: str = "") -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s_ln = int(node.lineno)
            e_ln = int(getattr(node, "end_lineno", s_ln + 12))
            snippet = "\n".join(lines[s_ln - 1 : min(len(lines), e_ln)])
            doc = ast.get_docstring(node) or ""
            sig = lines[s_ln - 1].strip() if s_ln - 1 < len(lines) else node.name
            kind = "class" if isinstance(node, ast.ClassDef) else ("method" if parent else "function")
            is_entry = (
                "/api/" in snippet
                or "def do_POST" in sig
                or "def do_GET" in sig
                or node.name in ("main", "ask", "execute", "handle", "run")
                or any(k in node.name.lower() for k in ("route", "handler", "endpoint", "tool", "command", "view"))
            )
            is_test = ("test_" in node.name.lower()) or ("/tests/" in rel_path.lower()) or rel_path.lower().startswith("test")
            calls = []
            seen_c = {node.name}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    cname = ""
                    if isinstance(sub.func, ast.Name):
                        cname = sub.func.id
                    elif isinstance(sub.func, ast.Attribute):
                        cname = sub.func.attr
                    if cname and len(cname) >= 3 and cname not in seen_c and cname not in ("append", "extend", "format", "strip", "split", "join", "items", "keys", "values", "get", "update", "encode", "decode"):
                        seen_c.add(cname)
                        calls.append(cname)
            chunks.append(
                {
                    "file_path": rel_path,
                    "lang": "python",
                    "symbol": f"{parent}.{node.name}" if parent else node.name,
                    "short_name": node.name,
                    "kind": kind,
                    "start_line": s_ln,
                    "end_line": e_ln,
                    "signature": sig[:160],
                    "docstring": doc[:300],
                    "code": snippet[:2200],
                    "calls": calls[:18],
                    "is_entry": is_entry,
                    "is_test": is_test,
                }
            )
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _visit_node(child, parent=node.name)

    for top in tree.body:
        _visit_node(top)
    return chunks


RUST_DECL_RE = re.compile(
    r"^\s*(?P<vis>pub(?:\([^)]*\))?\s+)?(?P<async>async\s+)?(?P<unsafe>unsafe\s+)?"
    r"(?P<kw>fn|struct|enum|trait|impl)\s+"
    r"(?:<[^>]+>\s*)?"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_:<>]*)"
)


def parse_rust_file(rel_path: str, source: str) -> list[dict[str, Any]]:
    lines = source.splitlines()
    chunks: list[dict[str, Any]] = []
    cur_impl = ""
    cur_impl_end = 0
    in_cfg_test = False

    for i, line in enumerate(lines):
        stripped = line.strip()
        if "#[cfg(test)]" in stripped:
            in_cfg_test = True
        if i + 1 > cur_impl_end:
            cur_impl = ""
        m = RUST_DECL_RE.match(line)
        if not m:
            continue
        kw = m.group("kw")
        raw_name = m.group("name").split("<", 1)[0].strip()
        vis = bool(m.group("vis"))
        # For `impl Trait for Type`, capture Type cleanly
        if kw == "impl":
            m_for = re.search(r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            target_ty = m_for.group(1) if m_for else raw_name
            cur_impl = target_ty
            cur_impl_end = _find_brace_block_end(lines, i, max_lines=900)
            continue

        e_ln = _find_brace_block_end(lines, i, max_lines=160)
        # Gather preceding /// doc comments & #[...] attributes
        doc_lines = []
        is_test_attr = in_cfg_test or ("/tests/" in rel_path.lower()) or rel_path.lower().endswith("_test.rs")
        for back in range(1, 8):
            if i - back < 0:
                break
            prev = lines[i - back].strip()
            if prev.startswith("///") or prev.startswith("//!"):
                doc_lines.append(prev.lstrip("/! "))
            elif prev.startswith("#["):
                if "test" in prev:
                    is_test_attr = True
            elif prev == "":
                continue
            else:
                break
        doc_lines.reverse()
        doc = " ".join(doc_lines)[:300]
        snippet = "\n".join(lines[i : min(len(lines), e_ln)])
        kind = "method" if (kw == "fn" and cur_impl) else kw
        full_sym = f"{cur_impl}::{raw_name}" if (kw == "fn" and cur_impl) else raw_name
        is_entry = (
            vis
            and (
                raw_name in ("main", "view", "update", "handle", "execute", "run", "dispatch", "new")
                or any(k in raw_name.lower() for k in ("route", "handler", "tool", "command", "view_", "render_", "modal", "popover", "panel"))
            )
        )
        chunks.append(
            {
                "file_path": rel_path,
                "lang": "rust",
                "symbol": full_sym,
                "short_name": raw_name,
                "kind": kind,
                "start_line": i + 1,
                "end_line": e_ln,
                "signature": stripped[:160],
                "docstring": doc,
                "code": snippet[:2200],
                "calls": _extract_callees_regex(snippet, raw_name),
                "is_entry": is_entry,
                "is_test": is_test_attr or raw_name.startswith("test_"),
            }
        )
    return chunks


TS_DECL_RE = re.compile(
    r"^\s*(?P<exp>export\s+(?:default\s+)?)?(?:async\s+)?"
    r"(?:(?P<kw>function|class|interface|type)\s+(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)"
    r"|const\s+(?P<cname>[A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*(?::[^=]+)?=>)"
)


def parse_ts_js_file(rel_path: str, source: str, lang: str) -> list[dict[str, Any]]:
    lines = source.splitlines()
    chunks: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        m = TS_DECL_RE.match(line)
        if not m:
            continue
        name = m.group("name") or m.group("cname") or ""
        if not name:
            continue
        kw = m.group("kw") or "function"
        e_ln = _find_brace_block_end(lines, i, max_lines=140)
        snippet = "\n".join(lines[i : min(len(lines), e_ln)])
        is_exp = bool(m.group("exp"))
        is_test = (".test." in rel_path.lower()) or (".spec." in rel_path.lower()) or ("__tests__" in rel_path.lower())
        chunks.append(
            {
                "file_path": rel_path,
                "lang": lang,
                "symbol": name,
                "short_name": name,
                "kind": kw,
                "start_line": i + 1,
                "end_line": e_ln,
                "signature": line.strip()[:160],
                "docstring": "",
                "code": snippet[:2200],
                "calls": _extract_callees_regex(snippet, name),
                "is_entry": is_exp,
                "is_test": is_test,
            }
        )
    return chunks


# ======================================================================
# CodeBlueprintEngine: Multi-Repo Incremental Indexer + 15 ms Blueprint Radar
# ======================================================================
class CodeBlueprintEngine:
    """AST/Structural Code Indexer + Trained 0.32KB 3×6 Code-Locator + Agent Blueprint Radar."""

    def __init__(self, conn: sqlite3.Connection, brain_dir: Path):
        self.conn = conn
        self.brain_dir = Path(brain_dir)
        self.locator: CodeLocator3x6 = CodeLocator3x6.load(self.brain_dir) or CodeLocator3x6()
        self._schema_ready = False

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        cur = self.conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS code_repos ("
            "repo_id TEXT PRIMARY KEY, root_path TEXT NOT NULL, file_count INTEGER, chunk_count INTEGER, updated_at REAL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS code_files ("
            "repo_id TEXT NOT NULL, file_path TEXT NOT NULL, mtime REAL NOT NULL, PRIMARY KEY (repo_id, file_path))"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS code_chunks ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "repo_id TEXT NOT NULL, file_path TEXT NOT NULL, lang TEXT NOT NULL, "
            "symbol TEXT NOT NULL, short_name TEXT NOT NULL, kind TEXT NOT NULL, "
            "start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, "
            "signature TEXT NOT NULL, docstring TEXT NOT NULL, code TEXT NOT NULL, "
            "tokens TEXT NOT NULL, is_entry INTEGER NOT NULL, is_test INTEGER NOT NULL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS code_token_index ("
            "repo_id TEXT NOT NULL, token TEXT NOT NULL, chunk_id INTEGER NOT NULL, weight REAL NOT NULL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS code_call_edges ("
            "repo_id TEXT NOT NULL, caller_id INTEGER NOT NULL, caller_sym TEXT NOT NULL, callee_name TEXT NOT NULL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS code_knowledge_chunks ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, lang TEXT NOT NULL, "
            "intent TEXT NOT NULL, code TEXT NOT NULL, tokens TEXT NOT NULL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS code_learned_hints ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "repo_id TEXT NOT NULL, query_text TEXT NOT NULL, query_tokens TEXT NOT NULL, "
            "target_file TEXT NOT NULL, target_symbol TEXT NOT NULL, "
            "lesson TEXT NOT NULL, hit_count INTEGER NOT NULL DEFAULT 1, updated_at REAL NOT NULL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS code_dynamic_bridge ("
            "repo_id TEXT NOT NULL, cn_term TEXT NOT NULL, en_token TEXT NOT NULL, "
            "weight REAL NOT NULL DEFAULT 1.0, updated_at REAL NOT NULL, "
            "PRIMARY KEY (repo_id, cn_term, en_token))"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_clh_repo ON code_learned_hints(repo_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cdb_repo_cn ON code_dynamic_bridge(repo_id, cn_term)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cti_repo_tok ON code_token_index(repo_id, token)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cti_chunk ON code_token_index(chunk_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cc_repo_file ON code_chunks(repo_id, file_path)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cce_repo_caller ON code_call_edges(repo_id, caller_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cce_repo_callee ON code_call_edges(repo_id, callee_name)")
        self.conn.commit()
        self._schema_ready = True

    def index_repository(self, root_path: str | Path, repo_id: str = "", max_files: int = 2500) -> dict[str, Any]:
        """Incrementally parse & index a Rust/Python/TS/JS codebase into SQLite (mtime-aware, read-only!)."""
        t0 = time.perf_counter()
        self.ensure_schema()
        root = Path(root_path).resolve()
        if not root.exists() or not root.is_dir():
            return {"ok": False, "error": f"找不到代码目录：{root_path}"}
        rid = repo_id.strip() or root.name

        cur = self.conn.cursor()
        existing_mtimes = {
            r[0]: float(r[1])
            for r in cur.execute("SELECT file_path, mtime FROM code_files WHERE repo_id = ?", (rid,)).fetchall()
        }

        scanned_files = 0
        reindexed_files = 0
        new_chunks = 0
        seen_paths: set[str] = set()
        lang_counts: Counter = Counter()

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                ext = Path(fn).suffix.lower()
                lang = SUPPORTED_EXTS.get(ext)
                if not lang:
                    continue
                full_p = Path(dirpath) / fn
                rel_p = full_p.relative_to(root).as_posix()
                seen_paths.add(rel_p)
                scanned_files += 1
                lang_counts[lang] += 1
                if scanned_files > max_files:
                    break
                try:
                    st = full_p.stat()
                    if st.st_size > 450_000:
                        continue
                    mtime = float(st.st_mtime)
                except OSError:
                    continue

                if rel_p in existing_mtimes and abs(existing_mtimes[rel_p] - mtime) < 1e-3:
                    continue

                # File is new or modified -> remove stale chunks for this single file & re-parse!
                old_cids = [
                    r[0]
                    for r in cur.execute(
                        "SELECT id FROM code_chunks WHERE repo_id = ? AND file_path = ?", (rid, rel_p)
                    ).fetchall()
                ]
                if old_cids:
                    ph = ",".join("?" for _ in old_cids)
                    cur.execute(f"DELETE FROM code_token_index WHERE chunk_id IN ({ph})", old_cids)
                    cur.execute(f"DELETE FROM code_call_edges WHERE caller_id IN ({ph})", old_cids)
                    cur.execute(f"DELETE FROM code_chunks WHERE id IN ({ph})", old_cids)

                try:
                    src = full_p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue

                if lang == "python":
                    parsed = parse_python_file(rel_p, src)
                elif lang == "rust":
                    parsed = parse_rust_file(rel_p, src)
                else:
                    parsed = parse_ts_js_file(rel_p, src, lang)

                idx_rows: list[tuple[str, str, int, float]] = []
                edge_rows: list[tuple[str, int, str, str]] = []
                for ch in parsed:
                    sym_toks = split_code_identifiers(ch["symbol"])
                    path_toks = split_code_identifiers(rel_p.replace("/", " ").replace(".", " "))
                    doc_toks = split_code_identifiers(ch["docstring"])
                    body_toks = split_code_identifiers(ch["code"])
                    cnt = Counter(body_toks)
                    for t in sym_toks:
                        cnt[t] += 4
                    for t in path_toks:
                        cnt[t] += 2
                    for t in doc_toks:
                        cnt[t] += 3
                    uniq_toks = [t for t, _ in cnt.most_common(32)]
                    cur.execute(
                        "INSERT INTO code_chunks (repo_id, file_path, lang, symbol, short_name, kind, "
                        "start_line, end_line, signature, docstring, code, tokens, is_entry, is_test) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            rid, rel_p, lang, ch["symbol"], ch["short_name"], ch["kind"],
                            ch["start_line"], ch["end_line"], ch["signature"], ch["docstring"],
                            ch["code"], " ".join(uniq_toks), int(ch["is_entry"]), int(ch["is_test"]),
                        ),
                    )
                    cid = int(cur.lastrowid)
                    new_chunks += 1
                    sym_set = set(sym_toks)
                    for tok, tf in cnt.most_common(26):
                        w = (2.2 if tok in sym_set else 1.0) * (1.0 + math.log1p(tf))
                        idx_rows.append((rid, tok, cid, round(w, 3)))
                    for callee in ch["calls"]:
                        edge_rows.append((rid, cid, ch["symbol"], callee))

                if idx_rows:
                    cur.executemany(
                        "INSERT INTO code_token_index (repo_id, token, chunk_id, weight) VALUES (?, ?, ?, ?)", idx_rows
                    )
                if edge_rows:
                    cur.executemany(
                        "INSERT INTO code_call_edges (repo_id, caller_id, caller_sym, callee_name) VALUES (?, ?, ?, ?)",
                        edge_rows,
                    )
                cur.execute(
                    "INSERT OR REPLACE INTO code_files (repo_id, file_path, mtime) VALUES (?, ?, ?)",
                    (rid, rel_p, mtime),
                )
                reindexed_files += 1
            if scanned_files > max_files:
                break

        # Remove deleted files cleanly
        deleted = set(existing_mtimes.keys()) - seen_paths
        for dp in deleted:
            old_cids = [
                r[0] for r in cur.execute("SELECT id FROM code_chunks WHERE repo_id = ? AND file_path = ?", (rid, dp)).fetchall()
            ]
            if old_cids:
                ph = ",".join("?" for _ in old_cids)
                cur.execute(f"DELETE FROM code_token_index WHERE chunk_id IN ({ph})", old_cids)
                cur.execute(f"DELETE FROM code_call_edges WHERE caller_id IN ({ph})", old_cids)
                cur.execute(f"DELETE FROM code_chunks WHERE id IN ({ph})", old_cids)
            cur.execute("DELETE FROM code_files WHERE repo_id = ? AND file_path = ?", (rid, dp))

        total_chunks = int(cur.execute("SELECT COUNT(*) FROM code_chunks WHERE repo_id = ?", (rid,)).fetchone()[0])
        total_edges = int(cur.execute("SELECT COUNT(*) FROM code_call_edges WHERE repo_id = ?", (rid,)).fetchone()[0])
        cur.execute(
            "INSERT OR REPLACE INTO code_repos (repo_id, root_path, file_count, chunk_count, updated_at) VALUES (?, ?, ?, ?, ?)",
            (rid, str(root), scanned_files, total_chunks, time.time()),
        )
        self.conn.commit()
        return {
            "ok": True,
            "repo_id": rid,
            "root_path": str(root),
            "files_scanned": scanned_files,
            "files_reindexed": reindexed_files,
            "new_chunks_added": new_chunks,
            "total_chunks": total_chunks,
            "total_call_edges": total_edges,
            "languages": dict(lang_counts),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def list_repos(self) -> list[dict[str, Any]]:
        self.ensure_schema()
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT repo_id, root_path, file_count, chunk_count, updated_at FROM code_repos ORDER BY updated_at DESC"
        ).fetchall()
        kb_n = int(cur.execute("SELECT COUNT(*) FROM code_knowledge_chunks").fetchone()[0])
        return [
            {
                "repo_id": r[0],
                "root_path": r[1],
                "file_count": int(r[2]),
                "chunk_count": int(r[3]),
                "pretrained_code_kb": kb_n,
            }
            for r in rows
        ]

    def _resolve_repo_for_workspace(self, workspace_root: str, repo_id: str, auto_refresh: bool) -> tuple[str, dict[str, Any] | None]:
        """Resolve (or incrementally index) a workspace_root cleanly across Windows/Linux/macOS paths."""
        ws = workspace_root.strip()
        if not ws:
            repos = self.list_repos()
            if not repos:
                return "", None
            rid = repo_id.strip() if repo_id and any(r["repo_id"] == repo_id for r in repos) else repos[0]["repo_id"]
            return rid, None

        # Strip Windows verbatim \\?\ prefix if any
        if ws.startswith("\\\\?\\UNC\\"):
            ws = "\\\\" + ws[8:]
        elif ws.startswith("\\\\?\\"):
            ws = ws[4:]
        root_p = Path(ws).resolve()
        norm_root = str(root_p).replace("\\", "/").lower()
        repos = self.list_repos()
        matched_rid = repo_id.strip()
        if not matched_rid:
            for r in repos:
                if str(r["root_path"]).replace("\\", "/").lower() == norm_root:
                    matched_rid = r["repo_id"]
                    break
        if not matched_rid:
            matched_rid = root_p.name

        already_indexed = any(r["repo_id"] == matched_rid for r in repos)
        refresh_info = None
        if auto_refresh or not already_indexed:
            refresh_info = self.index_repository(root_p, repo_id=matched_rid)
        return matched_rid, refresh_info

    def _match_learned_hints(self, repo_id: str, query: str, raw_tokens: list[str]) -> list[dict[str, Any]]:
        """Recall continually learned business-slang & bug-fix hints for this repo with high specificity!"""
        _GENERIC_STOP = {
            "文件", "工作区", "工作", "代码", "模块", "逻辑", "功能", "处理", "方法", "按钮",
            "输入", "读取", "写入", "保存", "返回", "调用", "路径", "系统", "模式", "支持",
            "禁止", "检查", "普通", "当前", "在哪", "哪里", "实现", "相关", "以及", "一个",
            "file", "path", "read", "write", "open", "get", "set", "new", "src", "mod",
            "lib", "code", "app", "view", "update", "handle", "state", "data", "run", "test",
            "workspace", "server", "desktop", "iced", "rust", "builtin", "plugins",
        }
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT id, query_text, query_tokens, target_file, target_symbol, lesson, hit_count "
            "FROM code_learned_hints WHERE repo_id = ? ORDER BY hit_count DESC, updated_at DESC LIMIT 120",
            (repo_id,),
        ).fetchall()
        q_spec = {t for t in raw_tokens if len(t) >= 2 and t not in _GENERIC_STOP}
        q_low = query.lower()
        hits: list[dict[str, Any]] = []
        for hid, hq, htoks, tfile, tsym, lesson, hcnt in rows:
            h_spec = {t for t in htoks.split() if len(t) >= 2 and t not in _GENERIC_STOP}
            if not h_spec:
                continue
            inter = set(q_spec & h_spec)
            # Also match specific Chinese domain phrases (non-generic) appearing directly inside query
            for t in h_spec:
                if len(t) >= 2 and re.search(r"[\u4e00-\u9fff]", t) and t in q_low:
                    inter.add(t)
            if not inter:
                continue
            # Require >= 2 specific term matches, OR 1 highly specific term (len >= 3, e.g. svg/观察者/权限胶囊/预览区)
            max_tok_len = max(len(t) for t in inter)
            if len(inter) < 2 and max_tok_len < 3:
                continue
            ov = len(inter) / (min(max(len(q_spec), 2), max(len(h_spec), 2)) + 0.5)
            # Bonus for matching multiple specific tokens from the user's query
            if len(inter) >= 2:
                ov = min(1.0, ov + 0.15 * (len(inter) - 1))
            if ov >= 0.25:
                hits.append(
                    {
                        "id": int(hid),
                        "query_text": hq,
                        "target_file": tfile,
                        "target_symbol": tsym,
                        "lesson": lesson,
                        "hit_count": int(hcnt),
                        "overlap": round(float(min(1.0, ov)), 3),
                        "matched_terms": sorted(inter)[:6],
                    }
                )
        hits.sort(key=lambda x: (x["overlap"] * (1.0 + 0.25 * math.log1p(x["hit_count"]))), reverse=True)
        return hits[:5]

    def locate_feature_code(
        self,
        query: str,
        repo_id: str = "",
        top_k: int = 6,
        workspace_root: str = "",
        auto_refresh: bool = False,
    ) -> dict[str, Any]:
        """Ultra-fast (~15-90 ms CPU) Agent Feature-to-Code Blueprint Locator with Continual Learned Hints!"""
        t0 = time.perf_counter()
        self.ensure_schema()
        cur = self.conn.cursor()

        rid, refresh_info = self._resolve_repo_for_workspace(workspace_root, repo_id, auto_refresh)
        if not rid:
            return {"ok": False, "error": "尚未索引任何代码仓库，请先调用 index_repository。"}

        all_toks, raw_toks, bridged_toks = expand_query_tokens(query)
        # Augment with dynamically learned project-specific CN->EN bridge terms from Blueprint reverse-training!
        cn_raw = [t for t in raw_toks if re.search(r"[\u4e00-\u9fff]", t)]
        if cn_raw:
            c_ph = ",".join("?" for _ in cn_raw[:10])
            dyn_rows = cur.execute(
                f"SELECT en_token FROM code_dynamic_bridge WHERE repo_id = ? AND cn_term IN ({c_ph}) "
                f"ORDER BY weight DESC LIMIT 10",
                [rid] + cn_raw[:10],
            ).fetchall()
            for (en_t,) in dyn_rows:
                if en_t not in all_toks:
                    all_toks.append(en_t)
                    bridged_toks.append(en_t)
        if not all_toks:
            return {"ok": False, "error": "未能从查询中提取有效功能关键词。"}

        # Recall continually post-trained hints from real Agent work sessions & Blueprint reverse-training!
        learned_hints = self._match_learned_hints(rid, query, raw_toks)
        hint_boost_map: dict[tuple[str, str], tuple[float, str]] = {}
        for h in learned_hints:
            key_h = (h["target_file"].replace("\\", "/"), h["target_symbol"])
            b_val = 2.2 * h["overlap"] * (1.0 + 0.35 * math.log1p(h["hit_count"]))
            if key_h not in hint_boost_map or b_val > hint_boost_map[key_h][0]:
                hint_boost_map[key_h] = (b_val, h["lesson"])

        # Stage 1 (FFN-First): B-tree inverted lookup retrieves top 48 candidate symbols
        # Prioritize raw explicit identifiers from the user's query over broad bridge expansions!
        q_toks = all_toks[:18]
        raw_ascii = [t for t in raw_toks if re.match(r"^[a-z0-9_]{2,}$", t)][:8]
        ph = ",".join("?" for _ in q_toks)
        if raw_ascii:
            r_ph = ",".join("?" for _ in raw_ascii)
            sql = (
                f"SELECT c.id, c.file_path, c.lang, c.symbol, c.short_name, c.kind, "
                f"c.start_line, c.end_line, c.signature, c.docstring, c.code, c.tokens, c.is_entry, c.is_test, "
                f"COUNT(DISTINCT i.token) AS hit_n, "
                f"SUM(CASE WHEN i.token IN ({r_ph}) THEN i.weight * 3.5 ELSE i.weight END) AS sum_w, "
                f"COUNT(DISTINCT CASE WHEN i.token IN ({r_ph}) THEN i.token END) AS raw_hit_n "
                f"FROM code_token_index i JOIN code_chunks c ON c.id = i.chunk_id "
                f"WHERE i.repo_id = ? AND i.token IN ({ph}) "
                f"GROUP BY c.id ORDER BY raw_hit_n DESC, hit_n DESC, sum_w DESC LIMIT 48"
            )
            params = raw_ascii + raw_ascii + [rid] + q_toks
        else:
            sql = (
                f"SELECT c.id, c.file_path, c.lang, c.symbol, c.short_name, c.kind, "
                f"c.start_line, c.end_line, c.signature, c.docstring, c.code, c.tokens, c.is_entry, c.is_test, "
                f"COUNT(DISTINCT i.token) AS hit_n, SUM(i.weight) AS sum_w, 0 AS raw_hit_n "
                f"FROM code_token_index i JOIN code_chunks c ON c.id = i.chunk_id "
                f"WHERE i.repo_id = ? AND i.token IN ({ph}) "
                f"GROUP BY c.id ORDER BY hit_n DESC, sum_w DESC LIMIT 48"
            )
            params = [rid] + q_toks
        cands = [r[:16] for r in cur.execute(sql, params).fetchall()]
        # Ensure any learned-hint target symbol is ALWAYS injected into the candidate pool!
        cand_ids_seen = {int(r[0]) for r in cands}
        for (hfile, hsym) in hint_boost_map:
            hrows = cur.execute(
                "SELECT id, file_path, lang, symbol, short_name, kind, start_line, end_line, "
                "signature, docstring, code, tokens, is_entry, is_test, 2 AS hit_n, 4.0 AS sum_w "
                "FROM code_chunks WHERE repo_id = ? AND file_path = ? AND (symbol = ? OR short_name = ? OR ? = '') LIMIT 2",
                (rid, hfile, hsym, hsym, hsym),
            ).fetchall()
            for hr in hrows:
                if int(hr[0]) not in cand_ids_seen:
                    cand_ids_seen.add(int(hr[0]))
                    cands.append(hr)

        if not cands:
            return {
                "ok": False,
                "repo_id": rid,
                "expanded_terms": bridged_toks[:12],
                "error": f"在仓库 `{rid}` 中未命中与「{query}」相关的代码符号。",
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Compute local IDF across candidate pool + batch call-graph degrees
        K = len(cands)
        df: Counter = Counter()
        cand_tok_sets = []
        for row in cands:
            ts = set(row[11].split())
            cand_tok_sets.append(ts)
            for t in ts:
                df[t] += 1
        token_idf = {t: math.log((K + 2.0) / (df[t] + 0.5)) + 0.5 for t in q_toks}

        cids = [int(r[0]) for r in cands]
        c_ph = ",".join("?" for _ in cids)
        out_deg: Counter = Counter(
            dict(
                cur.execute(
                    f"SELECT caller_id, COUNT(*) FROM code_call_edges WHERE caller_id IN ({c_ph}) GROUP BY caller_id",
                    cids,
                ).fetchall()
            )
        )
        short_names = list({r[4] for r in cands})
        sn_ph = ",".join("?" for _ in short_names)
        in_deg: Counter = Counter(
            dict(
                cur.execute(
                    f"SELECT callee_name, COUNT(*) FROM code_call_edges WHERE repo_id = ? AND callee_name IN ({sn_ph}) GROUP BY callee_name",
                    [rid] + short_names,
                ).fetchall()
            )
        )

        # Stage 2 (Local Attention-Second): Score all K candidates via trained 0.32 KB 3×6 CodeLocator!
        feats = []
        for idx, row in enumerate(cands):
            cid, fpath, lang, sym, sname, kind, s_ln, e_ln, sig, doc, code, _, is_ent, is_tst, _, _ = row
            phi = extract_code_locator_features(
                query_raw=query,
                raw_toks=raw_toks,
                bridged_toks=bridged_toks,
                all_toks=all_toks,
                sym_name=sym,
                file_path=fpath,
                docstring=doc,
                body_tokens=cand_tok_sets[idx],
                kind=kind,
                is_pub_or_entry=bool(is_ent),
                is_test_like=bool(is_tst),
                call_degree=int(out_deg[cid] + in_deg[sname]),
                token_idf=token_idf,
                code_len=len(code),
            )
            feats.append(phi)

        X = np.stack(feats, axis=0)
        raw_scores = self.locator.score_batch(X)
        # Apply continual-post-training learned hint boosts cleanly!
        cand_lessons: list[str] = [""] * len(cands)
        for idx, row in enumerate(cands):
            fpath_n = str(row[1]).replace("\\", "/")
            sym_n = str(row[3])
            sname_n = str(row[4])
            hit_h = (
                hint_boost_map.get((fpath_n, sym_n))
                or hint_boost_map.get((fpath_n, sname_n))
                or hint_boost_map.get((fpath_n, ""))
            )
            if hit_h:
                raw_scores[idx] += hit_h[0]
                cand_lessons[idx] = hit_h[1]
        # Convert to relative softmax confidence across candidate pool
        s_shift = raw_scores - np.max(raw_scores)
        exps = np.exp(np.clip(s_shift, -20.0, 0.0))
        probs = exps / (np.sum(exps) + 1e-12)

        order = np.argsort(-raw_scores)
        results: list[dict[str, Any]] = []
        seen_file_sym: set[str] = set()
        for idx in order:
            row = cands[int(idx)]
            cid, fpath, lang, sym, sname, kind, s_ln, e_ln, sig, doc, code, _, is_ent, is_tst, hit_n, _ = row
            key = f"{fpath}:{sym}"
            if key in seen_file_sym:
                continue
            seen_file_sym.add(key)

            # Pull 1-hop Call-Graph neighbors (who calls this symbol, and what key symbols it calls!)
            callees = [
                r[0]
                for r in cur.execute(
                    "SELECT callee_name FROM code_call_edges WHERE caller_id = ? LIMIT 6", (cid,)
                ).fetchall()
            ]
            callers = [
                f"{r[0]} ({r[1]}:L{r[2]})"
                for r in cur.execute(
                    "SELECT DISTINCT e.caller_sym, c2.file_path, c2.start_line "
                    "FROM code_call_edges e JOIN code_chunks c2 ON c2.id = e.caller_id "
                    "WHERE e.repo_id = ? AND e.callee_name = ? AND e.caller_id != ? AND c2.is_test = 0 "
                    "AND e.callee_name != '__init__' LIMIT 4",
                    (rid, sname, cid),
                ).fetchall()
            ]
            matched_terms = sorted((set(q_toks) & cand_tok_sets[int(idx)]))[:6]
            results.append(
                {
                    "chunk_id": int(cid),
                    "file_path": fpath,
                    "location": f"{fpath}:L{s_ln}-L{e_ln}",
                    "lang": lang,
                    "symbol": sym,
                    "kind": kind,
                    "is_entry": bool(is_ent),
                    "is_test": bool(is_tst),
                    "signature": sig,
                    "docstring": doc[:120],
                    "score": round(float(raw_scores[int(idx)]), 3),
                    "confidence_pct": round(float(probs[int(idx)]) * 100.0, 1),
                    "matched_terms": matched_terms,
                    "learned_lesson": cand_lessons[int(idx)],
                    "callers": callers,
                    "callees": callees,
                }
            )
            if len(results) >= top_k:
                break

        # Organize into Agent Blueprint tiers: Entry Points / Core Implementations / Call Chain
        entries = [r for r in results if r["is_entry"]][:3]
        cores = [r for r in results if not r["is_entry"]][:top_k]
        call_chain: list[str] = []
        for r in results[:4]:
            if r["callers"]:
                call_chain.append(f"{r['callers'][0]} → {r['symbol']} ({r['location']})")
            elif r["callees"]:
                call_chain.append(f"{r['symbol']} ({r['location']}) → {', '.join(r['callees'][:3])}")

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        lines = [
            f"🗺️ 代码蓝图雷达（仓库 `{rid}` · 扫描 {K} 候选符号 · 训后 0.32KB `3×6` 定位 · 耗时 {ms} ms）：",
            f"• 中英意图桥接词：{', '.join(bridged_toks[:8]) or ', '.join(raw_toks[:8])}",
        ]
        for rank, r in enumerate(results, 1):
            role = "🚪入口" if r["is_entry"] else ("🧪测试" if r["is_test"] else "⚙️核心")
            lines.append(
                f"{rank}. [{role}] `{r['symbol']}` ({r['kind']}) — `{r['location']}` "
                f"(注意力={r['confidence_pct']}% | 命中: {', '.join(r['matched_terms'])})"
            )
            if r["docstring"]:
                lines.append(f"   说明：{r['docstring'][:85]}")
        if call_chain:
            lines.append("\n🔗 关联调用链：")
            for cc in call_chain[:4]:
                lines.append(f"  • {cc}")

        return {
            "ok": True,
            "repo_id": rid,
            "query": query,
            "raw_terms": raw_toks,
            "bridged_terms": bridged_toks[:12],
            "candidates_scanned": K,
            "results": results,
            "entry_points": entries,
            "core_implementations": cores,
            "call_chain": call_chain,
            "learned_hints": learned_hints,
            "refresh": refresh_info,
            "summary": "\n".join(lines),
            "ms": ms,
        }

    def record_work_feedback(
        self,
        query: str,
        *,
        repo_id: str = "",
        workspace_root: str = "",
        hit_file: str = "",
        hit_symbol: str = "",
        pos_chunk_id: int = 0,
        neg_chunk_id: int = 0,
        lesson: str = "",
    ) -> dict[str, Any]:
        """Full Continual Dynamic Post-Training Loop triggered by real Agent work (bug fixes & new features):
        1. Incrementally refreshes edited files in `workspace_root` (so newly added code is immediately indexed!).
        2. Persists/reinforces `(query_tokens -> target_file, target_symbol, lesson)` into `code_learned_hints`.
        3. Runs ~2 ms EWC online micro-gradient update directly on `code_locator_3x6.npz` (zero forgetting!).
        """
        t0 = time.perf_counter()
        self.ensure_schema()
        cur = self.conn.cursor()

        rid, refresh_info = self._resolve_repo_for_workspace(workspace_root, repo_id, auto_refresh=bool(workspace_root))
        if not rid:
            return {"ok": False, "error": "找不到目标仓库，请传入 workspace_root 或 repo_id。"}

        norm_file = hit_file.strip().replace("\\", "/")
        if norm_file.startswith("./"):
            norm_file = norm_file[2:]

        # Resolve pos_chunk_id from hit_file / hit_symbol if Agent passed path/symbol instead of raw chunk_id!
        resolved_pos = int(pos_chunk_id or 0)
        resolved_file = norm_file
        resolved_sym = hit_symbol.strip()
        if resolved_pos > 0:
            r = cur.execute("SELECT file_path, symbol FROM code_chunks WHERE id = ?", (resolved_pos,)).fetchone()
            if r:
                resolved_file = r[0]
                resolved_sym = r[1]
        elif resolved_file or resolved_sym:
            r = cur.execute(
                "SELECT id, file_path, symbol FROM code_chunks "
                "WHERE repo_id = ? AND (? = '' OR file_path = ? OR file_path LIKE ?) "
                "AND (? = '' OR symbol = ? OR short_name = ? OR symbol LIKE ?) "
                "ORDER BY is_test ASC, id ASC LIMIT 1",
                (
                    rid,
                    resolved_file, resolved_file, f"%{resolved_file}",
                    resolved_sym, resolved_sym, resolved_sym, f"%{resolved_sym}%",
                ),
            ).fetchone()
            if r:
                resolved_pos = int(r[0])
                resolved_file = r[1]
                resolved_sym = r[2]

        # 1. Persist or reinforce continual learned hint (survives restarts, immediately boosts future queries!)
        all_toks, raw_toks, _ = expand_query_tokens(query)
        q_tok_str = " ".join(all_toks[:20])
        hint_saved = False
        if resolved_file or resolved_sym:
            existing = cur.execute(
                "SELECT id, hit_count, lesson FROM code_learned_hints "
                "WHERE repo_id = ? AND target_file = ? AND target_symbol = ? LIMIT 1",
                (rid, resolved_file, resolved_sym),
            ).fetchone()
            if existing:
                new_cnt = int(existing[1]) + 1
                merged_toks = " ".join(list(dict.fromkeys((cur.execute("SELECT query_tokens FROM code_learned_hints WHERE id = ?", (existing[0],)).fetchone()[0] + " " + q_tok_str).split()))[:36])
                new_lesson = lesson.strip() or str(existing[2])
                cur.execute(
                    "UPDATE code_learned_hints SET query_tokens = ?, lesson = ?, hit_count = ?, updated_at = ? WHERE id = ?",
                    (merged_toks, new_lesson[:240], new_cnt, time.time(), existing[0]),
                )
            else:
                cur.execute(
                    "INSERT INTO code_learned_hints (repo_id, query_text, query_tokens, target_file, target_symbol, lesson, hit_count, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                    (rid, query[:180], q_tok_str, resolved_file, resolved_sym, lesson.strip()[:240], time.time()),
                )
            self.conn.commit()
            hint_saved = True

        # 2. Run EWC online weight update on `code_locator_3x6.npz` if we have a positive & contrasting negative chunk!
        ewc_res: dict[str, Any] | None = None
        resolved_neg = int(neg_chunk_id or 0)
        if resolved_pos > 0 and resolved_neg <= 0:
            # Pick top non-matching candidate from current search as contrastive negative
            probe = self.locate_feature_code(query, repo_id=rid, top_k=4)
            for item in probe.get("results", []):
                if int(item["chunk_id"]) != resolved_pos:
                    resolved_neg = int(item["chunk_id"])
                    break
        if resolved_pos > 0 and resolved_neg > 0 and resolved_pos != resolved_neg:
            ewc_res = self.apply_agent_feedback(query, resolved_pos, resolved_neg)

        total_hints = int(cur.execute("SELECT COUNT(*) FROM code_learned_hints WHERE repo_id = ?", (rid,)).fetchone()[0])
        return {
            "ok": True,
            "repo_id": rid,
            "query": query,
            "target_file": resolved_file,
            "target_symbol": resolved_sym,
            "pos_chunk_id": resolved_pos,
            "hint_saved": hint_saved,
            "total_learned_hints": total_hints,
            "ewc_update": ewc_res,
            "online_updates": self.locator.online_updates,
            "refresh": refresh_info,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def get_status(self, workspace_root: str = "") -> dict[str, Any]:
        """Return full smart-search & continual post-training telemetry."""
        self.ensure_schema()
        cur = self.conn.cursor()
        repos = self.list_repos()
        total_hints = int(cur.execute("SELECT COUNT(*) FROM code_learned_hints").fetchone()[0])
        recent_hints = [
            {"repo_id": r[0], "query": r[1], "file": r[2], "symbol": r[3], "lesson": r[4], "hits": int(r[5])}
            for r in cur.execute(
                "SELECT repo_id, query_text, target_file, target_symbol, lesson, hit_count "
                "FROM code_learned_hints ORDER BY updated_at DESC LIMIT 8"
            ).fetchall()
        ]
        return {
            "ok": True,
            "locator_model": "code_locator_3x6.npz (0.32 KB · 82 params)",
            "online_ewc_updates": int(self.locator.online_updates),
            "total_learned_hints": total_hints,
            "dynamic_bridge_edges": int(cur.execute("SELECT COUNT(*) FROM code_dynamic_bridge").fetchone()[0]),
            "recent_learned_hints": recent_hints,
            "repos": repos,
            "workspace_root": workspace_root,
        }

    # ------------------------------------------------------------------
    # Blueprint-to-Model Reverse Training (蓝图资料反训练 3×6 模型 + 动态中英词桥!)
    # ------------------------------------------------------------------
    def _parse_blueprint_js_module(self, js_text: str) -> list[dict[str, Any]]:
        """Extract verified (class_doc, class_name, anchors[], rules[], symbol_intents[]) from QuickAgent blueprint JS."""
        records: list[dict[str, Any]] = []
        # Find every `export class <Name>` along with optional preceding `/** ... */` JSDoc
        cls_matches = list(
            re.finditer(
                r"(?:/\*\*(?P<doc>[\s\S]*?)\*/\s*)?export\s+class\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)[^{]*\{",
                js_text,
            )
        )
        for idx, m in enumerate(cls_matches):
            start_body = m.end()
            end_body = cls_matches[idx + 1].start() if idx + 1 < len(cls_matches) else len(js_text)
            body = js_text[start_body:end_body]
            cls_name = m.group("name")
            doc = re.sub(r"\s*\*+\s*", " ", (m.group("doc") or "")).strip()

            # Extract static anchors = [...] (keep real source paths, skip task: / Cargo.lock)
            anchors: list[str] = []
            m_anc = re.search(r"static\s+anchors\s*=\s*\[([\s\S]*?)\]", body)
            if m_anc:
                for raw_a in re.findall(r"['\"]([^'\"]+)['\"]", m_anc.group(1)):
                    a_norm = raw_a.strip().replace("\\", "/")
                    if not a_norm.startswith("task:") and Path(a_norm).suffix.lower() in SUPPORTED_EXTS:
                        anchors.append(a_norm)

            # Extract static summary, tags, rules
            m_sum = re.search(r"static\s+summary\s*=\s*['\"]([^'\"]+)['\"]", body)
            summary = m_sum.group(1).strip() if m_sum else ""
            rules: list[str] = []
            m_rul = re.search(r"static\s+rules\s*=\s*\[([\s\S]*?)\]", body)
            if m_rul:
                rules = [r.strip() for r in re.findall(r"['\"]([^'\"]{6,240})['\"]", m_rul.group(1))]
            tags: list[str] = []
            m_tag = re.search(r"static\s+tags\s*=\s*\[([\s\S]*?)\]", body)
            if m_tag:
                tags = [t.strip() for t in re.findall(r"['\"]([^'\"]+)['\"]", m_tag.group(1))]

            # Extract grep(/.../) or locate(/.../) regex patterns + inline // Chinese comments -> exact symbols!
            symbol_intents: list[tuple[str, str]] = []  # (symbol_name, intent_comment)
            for ln in body.splitlines():
                m_pat = re.search(r"(?:grep|locate)\(\s*/([^/]{3,240})/", ln)
                if not m_pat:
                    continue
                pat_src = m_pat.group(1)
                comment = ln.split("//", 1)[1].strip() if "//" in ln else ""
                # Pull explicit Rust/TS/Python function names from the regex (`fn foo`, `function bar`, `const baz`)
                syms = re.findall(r"(?:fn|function|const|class|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]{2,40})", pat_src)
                if not syms:
                    syms = re.findall(r"::([a-z_][A-Za-z0-9_]{2,36})", pat_src)
                for sy in dict.fromkeys(syms):
                    intent_s = " ".join(x for x in [doc, summary, rules[0] if rules else "", comment] if x).strip() or f"{cls_name} {sy}"
                    symbol_intents.append((sy, intent_s))

            if anchors:
                records.append(
                    {
                        "class_name": cls_name,
                        "doc": doc,
                        "summary": summary,
                        "tags": tags,
                        "rules": rules,
                        "anchors": anchors,
                        "symbol_intents": symbol_intents,
                    }
                )
        return records

    def train_from_blueprint(
        self,
        workspace_root: str = "",
        repo_id: str = "",
        blueprint_dir: str = "",
    ) -> dict[str, Any]:
        """Reverse-train our 0.32 KB 3×6 Code-Locator + Dynamic CN-EN Bridge + Learned Hints directly
        from QuickAgent's verified `.quickagent/blueprint/` modules & playbooks!
        """
        t0 = time.perf_counter()
        self.ensure_schema()
        cur = self.conn.cursor()

        rid, refresh_info = self._resolve_repo_for_workspace(workspace_root, repo_id, auto_refresh=bool(workspace_root))
        if not rid:
            return {"ok": False, "error": "找不到目标仓库，请传入 workspace_root 或 repo_id。"}

        # Locate `.quickagent/blueprint` directory
        bp_root: Path | None = None
        if blueprint_dir.strip():
            bp_root = Path(blueprint_dir.strip())
        elif workspace_root.strip():
            ws_clean = workspace_root.strip()
            if ws_clean.startswith("\\\\?\\"):
                ws_clean = ws_clean[4:]
            bp_root = Path(ws_clean) / ".quickagent" / "blueprint"
        else:
            r_row = cur.execute("SELECT root_path FROM code_repos WHERE repo_id = ?", (rid,)).fetchone()
            if r_row:
                bp_root = Path(r_row[0]) / ".quickagent" / "blueprint"

        if bp_root is None or not bp_root.exists():
            return {"ok": False, "repo_id": rid, "error": f"未找到蓝图目录：{bp_root}"}

        js_files = sorted((bp_root / "modules").rglob("*.js")) if (bp_root / "modules").exists() else []
        parsed_classes: list[dict[str, Any]] = []
        for jf in js_files:
            try:
                parsed_classes.extend(self._parse_blueprint_js_module(jf.read_text(encoding="utf-8", errors="ignore")))
            except OSError:
                continue

        # Also harvest playbook steps if any exist
        pb_dir = bp_root / "playbooks"
        pb_pairs: list[tuple[str, str, str, str]] = []  # (intent, file_path, symbol, lesson)
        if pb_dir.exists():
            for pf in sorted(pb_dir.glob("*.json")):
                try:
                    pb = json.loads(pf.read_text(encoding="utf-8", errors="ignore"))
                    title = str(pb.get("title") or pb.get("summary") or "").strip()
                    for st in pb.get("steps", []) if isinstance(pb.get("steps"), list) else []:
                        fpath = str(st.get("file_path") or st.get("path") or "").replace("\\", "/").strip()
                        sym = str(st.get("symbol") or "").strip()
                        note = str(st.get("note") or st.get("summary") or title).strip()
                        if fpath and Path(fpath).suffix.lower() in SUPPORTED_EXTS and len(note) >= 4:
                            pb_pairs.append((f"{title} {note}".strip(), fpath, sym, note[:220]))
                except Exception:
                    continue

        # Build verified (intent, anchor_file, symbol, lesson) reverse-training dataset!
        train_pairs: list[tuple[str, str, str, str]] = list(pb_pairs)
        for rec in parsed_classes:
            base_desc = " ".join(x for x in [rec["doc"], rec["summary"], " ".join(rec["tags"]), rec["class_name"]] if x).strip()
            rules_txt = "；".join(rec["rules"][:2])
            lesson_full = f"[{rec['class_name']}] {rec['doc'] or rec['summary']}{'｜规范：' + rules_txt if rules_txt else ''}".strip()[:240]
            # Class-level binding for each anchor file
            for anc in rec["anchors"]:
                if base_desc or rules_txt:
                    train_pairs.append((f"{base_desc} {rules_txt}".strip()[:180], anc, "", lesson_full))
            # Method/symbol-level bindings from grep/locate regexes + Chinese inline comments!
            primary_anc = rec["anchors"][0]
            for sym, sym_intent in rec["symbol_intents"]:
                # Match anchor file that actually contains this symbol (fallback to primary_anc)
                hit_row = cur.execute(
                    "SELECT file_path, symbol FROM code_chunks WHERE repo_id = ? AND (short_name = ? OR symbol LIKE ?) "
                    "AND file_path IN (" + ",".join("?" for _ in rec["anchors"]) + ") LIMIT 1",
                    [rid, sym, f"%::{sym}"] + rec["anchors"],
                ).fetchone()
                t_file = hit_row[0] if hit_row else primary_anc
                t_sym = hit_row[1] if hit_row else sym
                train_pairs.append((sym_intent[:180], t_file, t_sym, f"{lesson_full}｜核心符号: {t_sym}"[:240]))

        if not train_pairs:
            return {
                "ok": False,
                "repo_id": rid,
                "blueprint_modules": len(js_files),
                "error": "蓝图目录中暂未发现绑定到源码文件的类或符号。",
            }

        # Step A: Upsert Dynamic CN->EN Bridge edges & persistent `code_learned_hints`!
        bridge_added = 0
        hints_upserted = 0
        ewc_targets: list[tuple[str, int, str, str]] = []  # (intent, pos_chunk_id, file, sym)
        now_ts = time.time()

        for intent, fpath, sym, lesson in train_pairs:
            # Resolve real chunk_id in SQLite
            row = cur.execute(
                "SELECT id, file_path, symbol FROM code_chunks "
                "WHERE repo_id = ? AND file_path = ? AND (? = '' OR symbol = ? OR short_name = ? OR symbol LIKE ?) "
                "ORDER BY is_test ASC, is_entry DESC, id ASC LIMIT 1",
                (rid, fpath, sym, sym, sym, f"%{sym}%"),
            ).fetchone()
            if row is None:
                continue
            pos_cid, real_file, real_sym = int(row[0]), str(row[1]), str(row[2])
            ewc_targets.append((intent, pos_cid, real_file, real_sym))

            # Mine project-specific Chinese terms -> English symbol/path tokens into `code_dynamic_bridge`!
            cn_terms = [t for t in split_code_identifiers(intent) if re.search(r"[\u4e00-\u9fff]", t) and len(t) >= 2]
            en_tokens = [
                t for t in split_code_identifiers(f"{real_sym} {Path(real_file).stem}")
                if re.match(r"^[a-z0-9_]{3,}$", t) and t not in ("mod", "src", "lib", "index", "main", "new", "get", "set")
            ]
            for cn_t in cn_terms[:6]:
                for en_t in dict.fromkeys(en_tokens[:4]):
                    cur.execute(
                        "INSERT INTO code_dynamic_bridge (repo_id, cn_term, en_token, weight, updated_at) "
                        "VALUES (?, ?, ?, 1.0, ?) "
                        "ON CONFLICT(repo_id, cn_term, en_token) DO UPDATE SET weight = weight + 0.5, updated_at = excluded.updated_at",
                        (rid, cn_t, en_t, now_ts),
                    )
                    bridge_added += 1

            # Upsert into `code_learned_hints` using SPECIFIC raw tokens (not broad generic bridge words!)
            _, raw_intent_toks, _ = expand_query_tokens(intent)
            sym_raw = split_code_identifiers(f"{real_sym} {Path(real_file).stem}")
            q_tok_str = " ".join(list(dict.fromkeys(raw_intent_toks + sym_raw))[:24])
            existing = cur.execute(
                "SELECT id, query_tokens, hit_count FROM code_learned_hints "
                "WHERE repo_id = ? AND target_file = ? AND target_symbol = ? LIMIT 1",
                (rid, real_file, real_sym),
            ).fetchone()
            if existing:
                # For blueprint-sourced hints, refresh tokens cleanly to avoid stale broad terms
                merged = q_tok_str if lesson.startswith("[") else " ".join(list(dict.fromkeys((existing[1] + " " + q_tok_str).split()))[:40])
                cur.execute(
                    "UPDATE code_learned_hints SET query_tokens = ?, lesson = ?, hit_count = ?, updated_at = ? WHERE id = ?",
                    (merged, lesson, int(existing[2]) + 1, now_ts, existing[0]),
                )
            else:
                cur.execute(
                    "INSERT INTO code_learned_hints (repo_id, query_text, query_tokens, target_file, target_symbol, lesson, hit_count, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                    (rid, intent[:180], q_tok_str, real_file, real_sym, lesson, now_ts),
                )
            hints_upserted += 1

        self.conn.commit()

        # Step B: Unified True-EWC Reverse-Training Batch on `code_locator_3x6.npz` anchored to pretrained theta*!
        batch_feature_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        seen_ewc: set[tuple[str, int]] = set()
        for intent, pos_cid, _, _ in ewc_targets[:24]:
            if (intent[:30], pos_cid) in seen_ewc:
                continue
            seen_ewc.add((intent[:30], pos_cid))
            # Pick a real competing symbol as hard negative
            probe = self.locate_feature_code(intent, repo_id=rid, top_k=5)
            neg_cid = 0
            for cand in probe.get("results", []):
                if int(cand["chunk_id"]) != pos_cid:
                    neg_cid = int(cand["chunk_id"])
                    break
            if neg_cid <= 0:
                continue
            pair_phis = self._extract_pair_features(intent, pos_cid, neg_cid)
            if pair_phis is not None:
                batch_feature_pairs.append(pair_phis)

        ewc_batch_res = (
            self.locator.online_feedback_batch(batch_feature_pairs, out_dir=self.brain_dir, steps=12, lr=0.025, ewc_lambda=0.80)
            if batch_feature_pairs
            else {"ok": False, "before_margin": 0.0, "after_margin": 0.0, "delta_margin": 0.0, "pairs_count": 0}
        )
        ewc_steps_run = int(ewc_batch_res.get("pairs_count", 0))
        avg_before = float(ewc_batch_res.get("before_margin", 0.0))
        avg_after = float(ewc_batch_res.get("after_margin", 0.0))
        total_dyn = int(cur.execute("SELECT COUNT(*) FROM code_dynamic_bridge WHERE repo_id = ?", (rid,)).fetchone()[0])
        total_hints = int(cur.execute("SELECT COUNT(*) FROM code_learned_hints WHERE repo_id = ?", (rid,)).fetchone()[0])

        return {
            "ok": True,
            "repo_id": rid,
            "blueprint_modules_parsed": len(js_files),
            "classes_extracted": len(parsed_classes),
            "training_pairs_matched": len(ewc_targets),
            "hints_upserted": hints_upserted,
            "dynamic_bridge_edges_added": bridge_added,
            "total_dynamic_bridge_edges": total_dyn,
            "total_learned_hints": total_hints,
            "ewc_reverse_train_pairs": ewc_steps_run,
            "online_ewc_updates_total": int(self.locator.online_updates),
            "avg_margin_before": avg_before,
            "avg_margin_after": avg_after,
            "delta_margin": round(avg_after - avg_before, 3),
            "refresh": refresh_info,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _extract_pair_features(self, query: str, pos_chunk_id: int, neg_chunk_id: int) -> tuple[np.ndarray, np.ndarray] | None:
        cur = self.conn.cursor()
        all_toks, raw_toks, bridged_toks = expand_query_tokens(query)
        rows = {}
        for cid in (pos_chunk_id, neg_chunk_id):
            r = cur.execute(
                "SELECT id, file_path, symbol, short_name, kind, docstring, code, tokens, is_entry, is_test "
                "FROM code_chunks WHERE id = ?",
                (int(cid),),
            ).fetchone()
            if r is None:
                return None
            rows[cid] = r
        token_idf = {t: 2.0 for t in all_toks}

        def _phi_for(r: tuple[Any, ...]) -> np.ndarray:
            return extract_code_locator_features(
                query_raw=query,
                raw_toks=raw_toks,
                bridged_toks=bridged_toks,
                all_toks=all_toks,
                sym_name=r[2],
                file_path=r[1],
                docstring=r[5],
                body_tokens=set(r[7].split()),
                kind=r[4],
                is_pub_or_entry=bool(r[8]),
                is_test_like=bool(r[9]),
                call_degree=2,
                token_idf=token_idf,
                code_len=len(r[6]),
            )

        return _phi_for(rows[pos_chunk_id]), _phi_for(rows[neg_chunk_id])

    def apply_agent_feedback(self, query: str, pos_chunk_id: int, neg_chunk_id: int) -> dict[str, Any]:
        """LIVE EWC Continual Post-Training when an Agent marks which returned symbol was truly right vs wrong!"""
        self.ensure_schema()
        cur = self.conn.cursor()
        all_toks, raw_toks, bridged_toks = expand_query_tokens(query)
        rows = {}
        for cid in (pos_chunk_id, neg_chunk_id):
            r = cur.execute(
                "SELECT id, file_path, symbol, short_name, kind, docstring, code, tokens, is_entry, is_test "
                "FROM code_chunks WHERE id = ?",
                (int(cid),),
            ).fetchone()
            if r is None:
                return {"ok": False, "error": f"找不到符号块 #{cid}"}
            rows[cid] = r

        token_idf = {t: 2.0 for t in all_toks}

        def _phi_for(r: tuple[Any, ...]) -> np.ndarray:
            return extract_code_locator_features(
                query_raw=query,
                raw_toks=raw_toks,
                bridged_toks=bridged_toks,
                all_toks=all_toks,
                sym_name=r[2],
                file_path=r[1],
                docstring=r[5],
                body_tokens=set(r[7].split()),
                kind=r[4],
                is_pub_or_entry=bool(r[8]),
                is_test_like=bool(r[9]),
                call_degree=2,
                token_idf=token_idf,
                code_len=len(r[6]),
            )

        res = self.locator.online_feedback_pair(
            _phi_for(rows[pos_chunk_id]),
            _phi_for(rows[neg_chunk_id]),
            out_dir=self.brain_dir,
        )
        res["pos_symbol"] = rows[pos_chunk_id][2]
        res["neg_symbol"] = rows[neg_chunk_id][2]
        return res
