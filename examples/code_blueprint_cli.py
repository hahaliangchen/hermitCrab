"""Zero-Daemon One-Shot JSON CLI Bridge for QuickAgent's `smart_search` Built-In Plugin.

Reads a single JSON request from stdin:
  {"action": "locate" | "feedback" | "learn" | "index" | "status", "args": {...}}
Executes directly against the persistent SQLite + 0.32 KB `code_locator_3x6.npz` + 0.65 KB `contradiction_3x6.npz`
and prints one clean JSON object to stdout. Used automatically whenever localhost:8765 daemon is not running!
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
from bert_simple.inverted_brain_core import InvertedCortexBrain

BRAIN_DIR = ROOT / "outputs" / "big_chinese_tree"
SQLITE_PATH = BRAIN_DIR / "leaves_memory.sqlite"


def handle_request(action: str, args: dict[str, Any]) -> dict[str, Any]:
    if action == "learn":
        brain = InvertedCortexBrain(brain_dir=BRAIN_DIR)
        try:
            text = str(args.get("lesson") or args.get("text") or "").strip()
            topic = str(args.get("topic") or args.get("title") or "Agent工程经验").strip()
            ws = str(args.get("workspace_root") or "").strip()
            res = brain.continual.ingest_with_immune_check(raw_text=text, title=topic, source="agent_work_learn", domain="Agent实战学习")
            # Also refresh workspace & record hint if file/symbol provided
            hit_file = str(args.get("hit_file") or "").strip()
            hit_sym = str(args.get("hit_symbol") or "").strip()
            fb_res = None
            if hit_file or hit_sym or ws:
                fb_res = brain.code_blueprint.record_work_feedback(
                    query=f"{topic} {text[:80]}",
                    workspace_root=ws,
                    repo_id=str(args.get("repo_id") or ""),
                    hit_file=hit_file,
                    hit_symbol=hit_sym,
                    lesson=text[:200],
                )
            return {"ok": True, "immune_ingest": res, "code_hint_update": fb_res}
        finally:
            brain.conn.close()

    conn = sqlite3.connect(str(SQLITE_PATH))
    try:
        engine = CodeBlueprintEngine(conn, BRAIN_DIR)
        if action == "locate":
            return engine.locate_feature_code(
                str(args.get("query") or ""),
                repo_id=str(args.get("repo_id") or ""),
                top_k=int(args.get("top_k") or 6),
                workspace_root=str(args.get("workspace_root") or ""),
                auto_refresh=bool(args.get("auto_refresh", True)),
            )
        if action == "feedback":
            return engine.record_work_feedback(
                str(args.get("query") or ""),
                repo_id=str(args.get("repo_id") or ""),
                workspace_root=str(args.get("workspace_root") or ""),
                hit_file=str(args.get("hit_file") or ""),
                hit_symbol=str(args.get("hit_symbol") or ""),
                pos_chunk_id=int(args.get("pos_chunk_id") or 0),
                neg_chunk_id=int(args.get("neg_chunk_id") or 0),
                lesson=str(args.get("lesson") or ""),
            )
        if action == "index":
            return engine.index_repository(
                str(args.get("workspace_root") or args.get("root_path") or ""),
                repo_id=str(args.get("repo_id") or ""),
            )
        if action == "train_from_blueprint":
            return engine.train_from_blueprint(
                workspace_root=str(args.get("workspace_root") or ""),
                repo_id=str(args.get("repo_id") or ""),
                blueprint_dir=str(args.get("blueprint_dir") or ""),
            )
        if action == "status":
            return engine.get_status(workspace_root=str(args.get("workspace_root") or ""))
        return {"ok": False, "error": f"unknown smart_search action: {action}"}
    finally:
        conn.close()


def main() -> None:
    raw = sys.stdin.read().strip()
    if not raw:
        print(json.dumps({"ok": False, "error": "empty stdin request"}, ensure_ascii=False))
        return
    req = json.loads(raw)
    res = handle_request(str(req.get("action") or ""), dict(req.get("args") or {}))
    sys.stdout.write(json.dumps(res, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
