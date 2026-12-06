"""Zero-Dependency Stdio MCP Server exposing our 0.32 KB 3×6 Code Blueprint Radar to ANY AI Agent!

Compatible with Claude Code, Cursor, Codex, QuickAgent, and any standard JSON-RPC 2.0 MCP client.
Run via:
  python D:/project/bert-simple/examples/code_blueprint_mcp.py

Exposed MCP Tools:
  1. locate_feature_code(query, repo_id?, top_k?)  -> ~15-90 ms pure-CPU file:line + call-chain blueprint!
  2. index_code_repository(root_path, repo_id?)    -> Incremental mtime-aware Rust/Python/TS/JS AST indexer
  3. list_indexed_repos()                          -> Lists ready codebases & pre-trained code KB stats
  4. feedback_code_locator(query, pos_chunk_id, neg_chunk_id) -> Live 2 ms EWC continual post-training!
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.code_blueprint import CodeBlueprintEngine

BRAIN_DIR = ROOT / "outputs" / "big_chinese_tree"
SQLITE_PATH = BRAIN_DIR / "leaves_memory.sqlite"

TOOLS_SPEC = [
    {
        "name": "locate_feature_code",
        "description": "Fast (~15-90 ms, pure CPU, 0 LLM tokens) feature-to-code blueprint locator powered by a 0.32 KB 3×6 Code-Locator Attention Head pre-trained on Rust+Python datasets. Given a Chinese or English feature description, returns exact file:Lstart-Lend locations, entry points, core functions, and call chains.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Chinese or English description of the feature or bug to locate."},
                "repo_id": {"type": "string", "description": "Indexed repository ID (e.g. 'codex-workspace-mcp' or 'bert-simple'). Defaults to most recently indexed."},
                "top_k": {"type": "integer", "description": "Maximum symbols to return (default 6)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "index_code_repository",
        "description": "Incrementally parse and index a local Rust/Python/TS/JS codebase into SQLite (mtime-aware, read-only on source files).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root_path": {"type": "string", "description": "Absolute path to the repository root."},
                "repo_id": {"type": "string", "description": "Optional repository identifier (defaults to folder name)."},
            },
            "required": ["root_path"],
        },
    },
    {
        "name": "list_indexed_repos",
        "description": "List all indexed repositories and pre-trained code knowledge base statistics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "feedback_code_locator",
        "description": "Continual Dynamic Post-Training: perform a ~2 ms pure-CPU EWC online update on the 0.32 KB 3×6 Code-Locator Head when the Agent confirms which symbol chunk was right (pos_chunk_id) vs wrong (neg_chunk_id).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "pos_chunk_id": {"type": "integer"},
                "neg_chunk_id": {"type": "integer"},
            },
            "required": ["query", "pos_chunk_id", "neg_chunk_id"],
        },
    },
]


def _write_msg(obj: dict[str, Any]) -> None:
    line = json.dumps(obj, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def main() -> None:
    conn = sqlite3.connect(str(SQLITE_PATH))
    engine = CodeBlueprintEngine(conn, BRAIN_DIR)
    engine.ensure_schema()

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception:
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            _write_msg(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "bert-simple-code-blueprint", "version": "1.0.0"},
                    },
                }
            )
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}})
        elif method == "tools/call":
            tname = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                if tname == "locate_feature_code":
                    res = engine.locate_feature_code(
                        str(args.get("query", "")),
                        repo_id=str(args.get("repo_id", "")),
                        top_k=int(args.get("top_k", 6)),
                    )
                elif tname == "index_code_repository":
                    res = engine.index_repository(
                        str(args.get("root_path", "")),
                        repo_id=str(args.get("repo_id", "")),
                    )
                elif tname == "list_indexed_repos":
                    res = {"repos": engine.list_repos(), "locator_kb": 0.32, "online_updates": engine.locator.online_updates}
                elif tname == "feedback_code_locator":
                    res = engine.apply_agent_feedback(
                        str(args.get("query", "")),
                        int(args.get("pos_chunk_id", 0)),
                        int(args.get("neg_chunk_id", 0)),
                    )
                else:
                    res = {"ok": False, "error": f"Unknown tool: {tname}"}
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}]},
                    }
                )
            except Exception as e:
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"isError": True, "content": [{"type": "text", "text": str(e)}]},
                    }
                )
        elif req_id is not None:
            _write_msg({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})


if __name__ == "__main__":
    main()
