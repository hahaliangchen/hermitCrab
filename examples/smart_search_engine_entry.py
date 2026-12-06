"""Standalone Pure-CPU Smart Search & Continual Post-Training Engine (`smart-search-engine.exe`).

Designed to be bundled inside QuickAgent's portable desktop package (Windows / Linux / macOS)
with ZERO Python installation required on the target machine!

Modes:
  1. HTTP Daemon mode (recommended — ~20 ms latency after boot):
       smart-search-engine.exe --serve --host 127.0.0.1 --port 18765 \
         --brain-dir "%APPDATA%/QuickAgent/smart_search_brain" \
         --seed-dir  "<exe_dir>/../brain" \
         --parent-pid <quickagent_pid>
     Automatically exits cleanly when `--parent-pid` terminates (zero orphan processes).

  2. One-Shot JSON CLI mode (fallback):
       smart-search-engine.exe --cli --brain-dir ... --seed-dir ...
     Reads one JSON object `{"action": "...", "args": {...}}` from stdin and writes JSON to stdout.
"""

from __future__ import annotations

import os

# Cap BLAS thread pools BEFORE importing numpy so Windows desktop memory stays tiny!
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import ctypes
import json
import shutil
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Support both source execution and PyInstaller frozen executable
if getattr(sys, "frozen", False):
    EXE_DIR = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    EXE_DIR = ROOT / "examples"

from bert_simple.code_blueprint import CodeBlueprintEngine
from bert_simple.continual_posttrain import ContinualImmuneLearner
from bert_simple.contradiction_detector import TrainedContradictionHead3x6
from bert_simple.multidomain_washer import FastPOSNounGuard
from bert_simple.self_chunked_rag import SelfChunked3BandRAG

SEED_FILES = (
    "code_locator_3x6.npz",
    "code_locator_3x6_meta.json",
    "contradiction_3x6.npz",
    "contradiction_3x6_meta.json",
)


def default_brain_dir() -> Path:
    """Cross-platform writable user data dir so EWC weights survive app upgrades."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.environ.get("USERPROFILE") or str(Path.home())
        return Path(base) / "QuickAgent" / "smart_search_brain"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "QuickAgent" / "smart_search_brain"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "quickagent" / "smart_search_brain"


def default_seed_dir() -> Path:
    """Locate bundled seed weights (`../brain` next to bin/, or dev `outputs/big_chinese_tree`)."""
    candidates = [
        EXE_DIR.parent / "brain",
        EXE_DIR / "brain",
    ]
    if not getattr(sys, "frozen", False):
        candidates.append(Path(__file__).resolve().parents[1] / "outputs" / "big_chinese_tree")
    for cand in candidates:
        if cand.is_dir() and (cand / "code_locator_3x6.npz").is_file():
            return cand
    return candidates[0]


def bootstrap_brain_dir(brain_dir: Path, seed_dir: Path) -> list[str]:
    """Ensure writable brain_dir exists and copy any missing pretrained 3x6 seed weights."""
    brain_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    if seed_dir.is_dir() and seed_dir.resolve() != brain_dir.resolve():
        for fname in SEED_FILES:
            src = seed_dir / fname
            dst = brain_dir / fname
            if src.is_file() and not dst.is_file():
                shutil.copy2(src, dst)
                copied.append(fname)
    return copied


class _NoopCache:
    def fire(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _NoopNeuralChat:
    def __init__(self) -> None:
        self.cache = _NoopCache()


class StandaloneSmartSearchHost:
    """Lightweight (~10 ms boot) host for CodeBlueprintEngine + 0.65KB Contradiction Court + Continual EWC."""

    def __init__(self, brain_dir: Path, seed_dir: Path) -> None:
        self.brain_dir = brain_dir
        self.seed_dir = seed_dir
        self.seeded_files = bootstrap_brain_dir(brain_dir, seed_dir)
        self.sqlite_path = brain_dir / "smart_search.sqlite"
        self.conn = sqlite3.connect(str(self.sqlite_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.lock = threading.RLock()

        # Core engines (total pretrained weights: 0.32 KB + 0.65 KB = 0.97 KB!)
        self.code_blueprint = CodeBlueprintEngine(self.conn, brain_dir)
        self.code_blueprint.ensure_schema()

        self.contradiction_head = TrainedContradictionHead3x6.load(brain_dir) or TrainedContradictionHead3x6()
        self.self_rag = SelfChunked3BandRAG(self.conn, FastPOSNounGuard())
        self.self_rag.ensure_schema()
        self.neural_chat = _NoopNeuralChat()
        self.continual = ContinualImmuneLearner(self)  # type: ignore[arg-type]

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    def dispatch(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if action == "health":
                return {
                    "ok": True,
                    "engine": "smart-search-standalone",
                    "brain_dir": str(self.brain_dir),
                    "seed_dir": str(self.seed_dir),
                    "seeded_files": self.seeded_files,
                    "locator_trained": bool(self.code_blueprint.locator.trained),
                    "contradiction_trained": bool(self.contradiction_head.trained),
                }
            if action == "locate":
                return self.code_blueprint.locate_feature_code(
                    str(args.get("query") or ""),
                    repo_id=str(args.get("repo_id") or ""),
                    top_k=int(args.get("top_k") or 6),
                    workspace_root=str(args.get("workspace_root") or ""),
                    auto_refresh=bool(args.get("auto_refresh", True)),
                )
            if action == "feedback":
                return self.code_blueprint.record_work_feedback(
                    str(args.get("query") or ""),
                    repo_id=str(args.get("repo_id") or ""),
                    workspace_root=str(args.get("workspace_root") or ""),
                    hit_file=str(args.get("hit_file") or ""),
                    hit_symbol=str(args.get("hit_symbol") or ""),
                    pos_chunk_id=int(args.get("pos_chunk_id") or 0),
                    neg_chunk_id=int(args.get("neg_chunk_id") or 0),
                    lesson=str(args.get("lesson") or ""),
                )
            if action == "learn":
                text = str(args.get("lesson") or args.get("text") or "").strip()
                topic = str(args.get("topic") or args.get("title") or "Agent工程经验").strip()
                ws = str(args.get("workspace_root") or "").strip()
                res = self.continual.ingest_with_immune_check(
                    raw_text=text, title=topic, source="agent_work_learn", domain="Agent实战学习"
                )
                hit_file = str(args.get("hit_file") or "").strip()
                hit_sym = str(args.get("hit_symbol") or "").strip()
                fb_res = None
                if hit_file or hit_sym:
                    fb_res = self.code_blueprint.record_work_feedback(
                        query=f"{topic} {text[:80]}",
                        workspace_root=ws,
                        repo_id=str(args.get("repo_id") or ""),
                        hit_file=hit_file,
                        hit_symbol=hit_sym,
                        lesson=text[:200],
                    )
                return {
                    "ok": True,
                    "immune_ingest": res,
                    "code_hint_update": fb_res,
                    "online_ewc_updates": int(self.code_blueprint.locator.online_updates),
                }
            if action == "train_from_blueprint":
                return self.code_blueprint.train_from_blueprint(
                    workspace_root=str(args.get("workspace_root") or ""),
                    repo_id=str(args.get("repo_id") or ""),
                    blueprint_dir=str(args.get("blueprint_dir") or ""),
                )
            if action == "index":
                return self.code_blueprint.index_repository(
                    str(args.get("workspace_root") or args.get("root_path") or ""),
                    repo_id=str(args.get("repo_id") or ""),
                )
            if action == "status":
                st = self.code_blueprint.get_status(workspace_root=str(args.get("workspace_root") or ""))
                st["engine"] = "smart-search-standalone"
                st["brain_dir"] = str(self.brain_dir)
                st["pending_conflicts"] = len(self.continual.pending_conflicts)
                return st
            if action == "adjudicate":
                return self.continual.adjudicate_conflict(
                    str(args.get("conflict_id") or ""),
                    str(args.get("decision") or ""),
                )
            return {"ok": False, "error": f"unknown smart_search action: {action}"}


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def run_http_server(host: StandaloneSmartSearchHost, bind_host: str, port: int, parent_pid: int) -> None:
    ROUTE_MAP = {
        "/api/code_blueprint": "locate",
        "/api/code_feedback": "feedback",
        "/api/smart_search/learn": "learn",
        "/api/smart_search/train_from_blueprint": "train_from_blueprint",
        "/api/code_index_repo": "index",
        "/api/smart_search/status": "status",
        "/api/continual/adjudicate": "adjudicate",
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return None

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] in ("/api/health", "/health"):
                self._send_json(200, host.dispatch("health", {}))
            elif self.path.split("?", 1)[0] == "/api/smart_search/status":
                self._send_json(200, host.dispatch("status", {}))
            else:
                self._send_json(404, {"ok": False, "error": f"not found: {self.path}"})

        def do_POST(self) -> None:
            route = self.path.split("?", 1)[0]
            action = ROUTE_MAP.get(route)
            if not action:
                self._send_json(404, {"ok": False, "error": f"unknown route: {route}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                if not isinstance(body, dict):
                    body = {}
                res = host.dispatch(action, body)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((bind_host, port), Handler)

    if parent_pid > 0:
        def _watchdog() -> None:
            while True:
                time.sleep(4.0)
                if not _is_pid_alive(parent_pid):
                    server.shutdown()
                    break
        threading.Thread(target=_watchdog, daemon=True).start()

    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        host.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone 3x6 Smart Search Engine")
    parser.add_argument("--serve", action="store_true", help="Run as local HTTP daemon")
    parser.add_argument("--cli", action="store_true", help="Run as one-shot stdin/stdout JSON CLI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--parent-pid", type=int, default=0)
    parser.add_argument("--brain-dir", default="")
    parser.add_argument("--seed-dir", default="")
    args = parser.parse_args()

    brain_dir = Path(args.brain_dir).expanduser() if args.brain_dir.strip() else default_brain_dir()
    seed_dir = Path(args.seed_dir).expanduser() if args.seed_dir.strip() else default_seed_dir()
    host = StandaloneSmartSearchHost(brain_dir=brain_dir, seed_dir=seed_dir)

    if args.serve:
        run_http_server(host, args.host, args.port, args.parent_pid)
        return

    try:
        raw_bytes = sys.stdin.buffer.read()
        raw = raw_bytes.decode("utf-8").strip()
        if not raw:
            sys.stdout.buffer.write(json.dumps({"ok": False, "error": "empty stdin request"}, ensure_ascii=False).encode("utf-8"))
            sys.stdout.buffer.flush()
            return
        req = json.loads(raw)
        res = host.dispatch(str(req.get("action") or ""), dict(req.get("args") or {}))
        sys.stdout.buffer.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
        sys.stdout.buffer.flush()
    finally:
        host.close()


if __name__ == "__main__":
    main()
