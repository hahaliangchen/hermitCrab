"""Real Pure-CPU 3-Organ Dynamic Online Training & Conversational Acceptance Trainer.

Strictly obeys AGENTS.md (ZERO PyTorch, ZERO GPU, ZERO hardcoded word bridges, ZERO hardcoded
18D heuristics, ZERO hardcoded event/predicate sensory tables!):

  Stage 1 — Real-Time Streaming Online Learning (with jieba):
      Organ 1 (`Dynamic3x6Engine`) + Organ 3 (`DynamicSensoryOrgan`, strictly decoupled!)
      stream-learn 1 item at a time across:
        - Full 《史记》 (2,127 real episodes)
        - Full 《资治通鉴》 (2,041 real episodes)
        - Real Chinese Encyclopedia QA (`baike_qa_train.json`)
        - Real Chinese Commonsense SFT (`zh_commonsense_sft_train0.parquet`)
        - Real Open-Source Code (Rust + Python)
  Stage 2 — Autonomous Closed-Loop Self-Thinking Training (Organ 1 -> Organ 2 ReLU^2 Local QK Attention):
      Auto-discovers rich hubs, runs closed-loop daydreaming without drifting off-topic,
      and consolidates ONLY verified closed-loop SO(3) shortcut bridges.
  Stage 3 — Persistence & Zero-Forgetting Audit (`dynamic_3x9_brain.pkl` + `dynamic_sensory.pkl`).
  Stage 4 — Live Multi-Turn Human Dialogue Acceptance Test (`DynamicDialogueBrain`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.dynamic_3x6_engine import Dynamic3x6Engine
from bert_simple.dynamic_dialogue_brain import DynamicDialogueBrain, HAS_JIEBA, clean_human_sentence, segment_content_tokens
from bert_simple.dynamic_sensory import DynamicSensoryOrgan

try:
    import pyarrow.parquet as pq
    HAS_PARQUET = True
except Exception:
    HAS_PARQUET = False

STOP_WORDS = frozenset(
    "的 了 和 是 在 我 有 他 她 它 们 这 那 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 自己 大家 "
    "什么 怎么 如何 为什么 可以 应该 需要 如果 因为 所以 但是 然后 于是 之后 已经 还是 不仅 而且 "
    "后来 当时 此时 以后 以前 因此 从此 如今 立刻 马上 亲自 共同 互相 一直 仍然 竟然 居然 "
    "回来 前来 起来 出来 下来 过来 进去 出去 过去 说道 认为 觉得 以为 知道 听说 看到 发现 决定 "
    "开始 准备 命令 下令 希望 想要 带领 率领 领兵 出兵 发兵 非常 十分 极其 这里 那里 里面 外面 "
    "许多 一些 几个 很多 不少 这样 那样 问题 情况 方法 作用 原因 结果 时间 地方 东西 时候 可以吗 "
    "请问 一下 谢谢 大家 怎么回事 怎么办 怎么弄 为什么会 "
    "the a an and or of to in for on with is are be by from as at this that it can will how what "
    "def pub fn let mut self ref use mod impl struct enum return true false none if else for while".split()
)
NUM_RE = re.compile(r"^[0-9一二三四五六七八九十百千万亿公元前后年月日]+$")


def load_segmented_book_episodes(seg_path: Path, book_tag: str, group_lines: int = 4) -> list[tuple[str, list[str], str]]:
    if not seg_path.exists():
        return []
    lines = [ln.strip() for ln in seg_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    eps: list[tuple[str, list[str], str]] = []
    for i in range(0, len(lines), group_lines):
        chunk = " ".join(lines[i : i + group_lines])
        toks: list[str] = []
        seen: set[str] = set()
        for w in chunk.split():
            if len(w) < 2 or w in STOP_WORDS or NUM_RE.match(w) or not re.match(r"^[\u4e00-\u9fff]+$", w):
                continue
            if w not in seen:
                seen.add(w)
                toks.append(w)
            if len(toks) >= 14:
                break
        if len(toks) >= 5:
            snippet = clean_human_sentence(chunk.replace(" ", ""), max_len=150)
            eps.append((f"{book_tag}#{len(eps)}({'/'.join(toks[:3])})", toks, snippet))
    return eps


def parse_sft_msg(raw_m: Any) -> tuple[str, str] | None:
    if isinstance(raw_m, str):
        try:
            raw_m = json.loads(raw_m)
        except Exception:
            return None
    if isinstance(raw_m, list) and len(raw_m) >= 2:
        if isinstance(raw_m[0], list) and len(raw_m[0]) >= 2 and isinstance(raw_m[1], list) and len(raw_m[1]) >= 2:
            return str(raw_m[0][1]).strip()[:180], str(raw_m[1][1]).strip()[:260]
        if isinstance(raw_m[0], dict) and isinstance(raw_m[1], dict):
            return str(raw_m[0].get("content") or "").strip()[:180], str(raw_m[1].get("content") or "").strip()[:260]
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real Pure-CPU 3-Organ Dynamic Brain Training")
    p.add_argument("--baike-limit", type=int, default=30000)
    p.add_argument("--sft-limit", type=int, default=15000)
    p.add_argument("--code-limit", type=int, default=10000)
    p.add_argument("--merge-threshold", type=float, default=0.62)
    p.add_argument("--crowding-ratio", type=int, default=3)
    p.add_argument("--daydream-hubs", type=int, default=180)
    p.add_argument("--daydream-steps", type=int, default=8)
    p.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "dynamic_3x9_brain"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_total = time.perf_counter()
    eng = Dynamic3x6Engine(k_slice=6, seed=args.seed)
    sensory = DynamicSensoryOrgan()

    print("========================================================================", flush=True)
    print("  HermitCrab 三器官纯 CPU 真·动态在线学习 + 独立自学习「感」+ 闭环训练", flush=True)
    print(f"  Tokenizer: {'jieba' if HAS_JIEBA else 'regex'} | Config: {vars(args)}", flush=True)
    print("========================================================================", flush=True)

    stage_stats: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # STAGE 1A: Full 《史记》 Real-Time Streaming (Organ 1 + Organ 3 decoupled!)
    # ------------------------------------------------------------------
    shiji_eps = load_segmented_book_episodes(ROOT / "data/shiji/segmented/shiji_segmented.txt", "史记", group_lines=4)
    t0 = time.perf_counter()
    shiji_lat: list[float] = []
    for name, toks, snip in shiji_eps:
        r = eng.learn_stream_item(
            toks,
            kind="history",
            name=name,
            provenance="shiji",
            payload={"book": "史记", "snippet": snip},
            merge_threshold=0.0,
            auto_grow=True,
            crowding_ratio=args.crowding_ratio,
        )
        sensory.learn_from_tokens(toks)
        shiji_lat.append(r["ms"])
    dt_sj = time.perf_counter() - t0

    shiji_probes: list[tuple[int, list[str], float]] = []
    step_p = max(1, len(shiji_eps) // 80)
    for idx in range(0, len(shiji_eps), step_p):
        _, toks, _ = shiji_eps[idx]
        q = [toks[0], toks[len(toks) // 2], toks[-1]]
        hits = eng.recall_waves(q, allowed_kinds={"history"}, top_k=1, min_confidence=0.1)
        if hits and hits[0].space_id == idx:
            shiji_probes.append((idx, q, hits[0].score))
        if len(shiji_probes) >= 80:
            break

    print(
        f"[1A] 《史记》全本流式完成: {len(shiji_eps):,} 段 | {dt_sj:.2f}s ({np.mean(shiji_lat):.3f} ms/段) | 基准探针 {len(shiji_probes)}/80",
        flush=True,
    )
    stage_stats["shiji"] = {"items": len(shiji_eps), "sec": round(dt_sj, 2)}

    # ------------------------------------------------------------------
    # STAGE 1B: Full 《资治通鉴》
    # ------------------------------------------------------------------
    zztj_eps = load_segmented_book_episodes(ROOT / "data/history_washed/zizhitongjian_segmented.txt", "通鉴", group_lines=4)
    t0 = time.perf_counter()
    zztj_merged = 0
    for name, toks, snip in zztj_eps:
        r = eng.learn_stream_item(
            toks,
            kind="history",
            name=name,
            provenance="zizhitongjian",
            payload={"book": "资治通鉴", "snippet": snip},
            merge_threshold=args.merge_threshold,
            auto_grow=True,
            crowding_ratio=args.crowding_ratio,
        )
        sensory.learn_from_tokens(toks)
        if r["merged"]:
            zztj_merged += 1
    dt_zz = time.perf_counter() - t0
    print(f"[1B] 《资治通鉴》全本流式完成: {len(zztj_eps):,} 段 | {dt_zz:.2f}s | 动态归并={zztj_merged}", flush=True)
    stage_stats["zizhitongjian"] = {"items": len(zztj_eps), "sec": round(dt_zz, 2), "merged": zztj_merged}

    # ------------------------------------------------------------------
    # STAGE 1C: Real Chinese Encyclopedia QA (`baike_qa_train.json`) with jieba!
    # ------------------------------------------------------------------
    baike_p = ROOT / "data/chinese_open/baike_qa2019/baike_qa_train.json"
    baike_cnt = baike_merged = 0
    baike_lat: list[float] = []
    t0 = time.perf_counter()
    if baike_p.exists() and args.baike_limit > 0:
        with baike_p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if baike_cnt >= args.baike_limit:
                    break
                try:
                    row = json.loads(line)
                    title = str(row.get("title") or "").strip()
                    ans = str(row.get("answer") or "").strip()
                    if len(title) < 4 or len(ans) < 12:
                        continue
                    toks = segment_content_tokens(f"{title} {ans[:120]}", max_terms=14)
                    if len(toks) < 4:
                        continue
                    r = eng.learn_stream_item(
                        toks,
                        kind="baike",
                        name=f"百科#{baike_cnt}({title[:16]})",
                        provenance="baike_qa",
                        payload={"q": title[:100], "a": clean_human_sentence(ans, max_len=170)},
                        merge_threshold=args.merge_threshold,
                        auto_grow=True,
                        crowding_ratio=args.crowding_ratio,
                    )
                    sensory.learn_from_tokens(toks)
                    baike_lat.append(r["ms"])
                    if r["merged"]:
                        baike_merged += 1
                    baike_cnt += 1
                    if baike_cnt % 6000 == 0:
                        print(
                            f"     ... 百科进度 {baike_cnt:,}/{args.baike_limit:,} | 均值 {np.mean(baike_lat[-6000:]):.2f} ms/条 | "
                            f"归并={baike_merged:,} | 升维={eng.total_dim_upgrades} | 自学感词={len(sensory.word_emo):,}",
                            flush=True,
                        )
                except Exception:
                    continue
    dt_bk = time.perf_counter() - t0
    print(
        f"[1C] 中文百科流式完成: {baike_cnt:,} 条 | {dt_bk:.2f}s | 动态归并={baike_merged:,} | 升维={eng.total_dim_upgrades}",
        flush=True,
    )
    stage_stats["baike"] = {"items": baike_cnt, "sec": round(dt_bk, 2), "merged": baike_merged}

    # ------------------------------------------------------------------
    # STAGE 1D: Real Chinese Commonsense SFT (parquet or jsonl)
    # ------------------------------------------------------------------
    sft_p = ROOT / "data/chinese_open/commonsense/zh_commonsense_sft_train0.parquet"
    sft_jsonl = ROOT / "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl"
    sft_cnt = sft_merged = 0
    t0 = time.perf_counter()
    sft_rows: list[tuple[str, str]] = []
    if sft_jsonl.exists() and args.sft_limit > 0:
        with sft_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(sft_rows) >= args.sft_limit:
                    break
                try:
                    row = json.loads(line)
                    q_txt, a_txt = str(row.get("q") or "").strip(), str(row.get("a") or "").strip()
                    if len(q_txt) >= 4 and len(a_txt) >= 12:
                        sft_rows.append((q_txt[:180], a_txt[:260]))
                except Exception:
                    continue
    elif HAS_PARQUET and sft_p.exists() and args.sft_limit > 0:
        tbl = pq.read_table(sft_p, columns=["messages"])
        for msgs in tbl["messages"].to_pylist():
            if len(sft_rows) >= args.sft_limit:
                break
            parsed = parse_sft_msg(msgs)
            if parsed:
                sft_rows.append(parsed)

    for q_txt, a_txt in sft_rows:
        toks = segment_content_tokens(f"{q_txt} {a_txt[:120]}", max_terms=14)
        if len(toks) < 4:
            continue
        r = eng.learn_stream_item(
            toks,
            kind="commonsense",
            name=f"常识#{sft_cnt}({q_txt[:16]})",
            provenance="zh_commonsense_sft",
            payload={"q": q_txt[:100], "a": clean_human_sentence(a_txt, max_len=175)},
            merge_threshold=args.merge_threshold,
            auto_grow=True,
            crowding_ratio=args.crowding_ratio,
        )
        sensory.learn_from_tokens(toks)
        if r["merged"]:
            sft_merged += 1
        sft_cnt += 1
    dt_sft = time.perf_counter() - t0
    print(f"[1D] 中文常识流式完成: {sft_cnt:,} 条 | {dt_sft:.2f}s | 动态归并={sft_merged:,}", flush=True)
    stage_stats["commonsense"] = {"items": sft_cnt, "sec": round(dt_sft, 2), "merged": sft_merged}

    # ------------------------------------------------------------------
    # STAGE 1E: Real Open-Source Code (Rust + Python)
    # ------------------------------------------------------------------
    code_cnt = code_merged = 0
    t0 = time.perf_counter()
    code_sources: list[tuple[str, str]] = []
    mag_p = ROOT / "data/code_open/magicoder_rust_3.9k.jsonl"
    if mag_p.exists():
        with mag_p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    msgs = row.get("messages")
                    if isinstance(msgs, list) and len(msgs) >= 2:
                        q_t = str(msgs[0].get("content", ""))[:160]
                        c_t = str(msgs[1].get("content", ""))[:200]
                    else:
                        q_t = str(row.get("instruction") or "")[:160]
                        c_t = str(row.get("response") or "")[:200]
                    if q_t and c_t:
                        code_sources.append((q_t, c_t))
                except Exception:
                    continue
    rc_jsonl = ROOT / "data/code_open/rust_coder_10k.jsonl"
    rc_p = ROOT / "data/code_open/rust_coder_train0.parquet"
    if rc_jsonl.exists():
        with rc_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    q_t = str(row.get("q") or "")[:160]
                    c_t = str(row.get("code") or "")[:200]
                    if q_t and c_t:
                        code_sources.append((q_t, c_t))
                except Exception:
                    continue
    elif HAS_PARQUET and rc_p.exists():
        for row in pq.read_table(rc_p, columns=["instruction", "code"]).to_pylist():
            q_t = str(row.get("instruction") or "")[:160]
            c_t = str(row.get("code") or "")[:200]
            if q_t and c_t:
                code_sources.append((q_t, c_t))

    for q_t, c_t in code_sources[: args.code_limit]:
        toks = segment_content_tokens(f"{q_t} {c_t}", max_terms=14)
        if len(toks) < 4:
            continue
        r = eng.learn_stream_item(
            toks,
            kind="code",
            name=f"代码#{code_cnt}({'/'.join(toks[:3])})",
            provenance="code_open",
            payload={"q": q_t[:100], "code": c_t[:160]},
            merge_threshold=args.merge_threshold,
            auto_grow=True,
            crowding_ratio=args.crowding_ratio,
        )
        sensory.learn_from_tokens(toks)
        if r["merged"]:
            code_merged += 1
        code_cnt += 1
    dt_cd = time.perf_counter() - t0
    print(f"[1E] 开源代码流式完成: {code_cnt:,} 条 | {dt_cd:.2f}s | 动态归并={code_merged:,}", flush=True)
    stage_stats["code"] = {"items": code_cnt, "sec": round(dt_cd, 2), "merged": code_merged}

    # --- Zero-Forgetting Check ---
    kept_sj = sum(
        1 for sid, q, _ in shiji_probes
        if (h := eng.recall_waves(q, allowed_kinds={"history"}, top_k=1, min_confidence=0.1)) and h[0].space_id == sid
    )
    forgetting_pct = (1.0 - kept_sj / max(1, len(shiji_probes))) * 100.0
    print("\n=== 阶段 1 汇总（器官 1 知识 + 器官 3 独立「感」流式学习完毕） ===", flush=True)
    print(f"  器官 1 记忆引擎: {eng.summary_stats()}", flush=True)
    print(f"  器官 3 独立「感」: {sensory.summary_stats()}", flush=True)
    print(f"  零遗忘复查: 首批《史记》召回 {kept_sj}/{len(shiji_probes)} (遗忘率 = {forgetting_pct:.4f}%)", flush=True)

    # Audit self-learned 3D sensory vectors (ZERO hardcoded event tables!)
    print("  [独立「感」自学习抽查（代码里从未写死下列词的分值！）]:", flush=True)
    for probe_w in ("鸿门宴", "项羽", "刘邦", "胜利", "失败", "熬夜", "健康", "治疗", "痛苦", "开心"):
        snap = sensory.sense_tokens([probe_w])
        print(
            f"     「{probe_w:4s}」-> 情绪VAD={snap.emo_3d.round(3).tolist()} | 空间={snap.space_3d.round(3).tolist()} | "
            f"时间={snap.time_1d:+.2f} | 体感={snap.mood_label}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STAGE 2: Closed-Loop Self-Thinking Training
    # ------------------------------------------------------------------
    print("\n=== 阶段 2: 自主闭环思考自训练 (Organ 1 -> Organ 2 ReLU² 局部 QK 注意力) ===", flush=True)
    t_dd = time.perf_counter()
    hub_candidates = [
        (w, df)
        for w, df in eng.word_space_freq.items()
        if 8 <= df <= 120 and len(w) >= 2 and w not in STOP_WORDS
    ]
    hub_candidates.sort(key=lambda x: -x[1])
    flagship = [w for w in ("刘邦", "项羽", "李世民", "曹操", "韩信", "张良", "苹果", "手机", "熬夜", "rust") if w in eng.word_neurons]
    selected_hubs = list(dict.fromkeys(flagship + [w for w, _ in hub_candidates[: args.daydream_hubs]]))

    total_loops = 0
    loop_lens: list[int] = []
    for idx, hub in enumerate(selected_hubs, 1):
        res = eng.daydream_closed_loop(hub, max_steps=args.daydream_steps, max_detour_steps=2, min_qk_gravity=0.08, consolidate=True, beam_width=20)
        if res["ok"] and res["best_loop"]:
            total_loops += res["closed_loop_count"]
            loop_lens.append(res["best_loop"]["length"])
        if idx % 60 == 0 or idx == len(selected_hubs):
            print(
                f"  ... 自思考进度 {idx:3d}/{len(selected_hubs)} | 已固化闭环 SO(3) 桥={len(eng.learned_bridges):,} | "
                f"平均闭环长={np.mean(loop_lens) if loop_lens else 0:.2f} 步",
                flush=True,
            )
    dt_dd = time.perf_counter() - t_dd
    print(f"[阶段 2 完成] {len(selected_hubs)} 个锚点耗时 {dt_dd:.2f}s | 验证闭环={total_loops:,} | 固化桥={len(eng.learned_bridges):,}", flush=True)

    # ------------------------------------------------------------------
    # STAGE 3: Save Complete 3-Organ Brain
    # ------------------------------------------------------------------
    brain = DynamicDialogueBrain(eng, sensory)
    out_dir = Path(args.out_dir)
    brain.save(out_dir)
    ckpt_mb = round(((out_dir / "dynamic_3x9_brain.pkl").stat().st_size + (out_dir / "dynamic_sensory.pkl").stat().st_size) / (1024 * 1024), 2)

    # ------------------------------------------------------------------
    # STAGE 4: Live Multi-Turn Human Dialogue Acceptance Test ("能说人话，能对话")
    # ------------------------------------------------------------------
    print("\n========================================================================", flush=True)
    print("  [阶段 4] 三器官纯 CPU 多轮真人对话验收（百科 + 历史追问 + 现场教学 + 感口味切换）", flush=True)
    print("========================================================================", flush=True)

    # Reload cleanly from disk to verify production boot!
    t_rl = time.perf_counter()
    live_brain = DynamicDialogueBrain.load(out_dir)
    reload_ms = round((time.perf_counter() - t_rl) * 1000.0, 1)
    print(f"  [冷启动重载] 纯 CPU 加载耗时 {reload_ms} ms ({ckpt_mb} MB)\n", flush=True)

    dialogue_turns = [
        ("friend", "你好"),
        ("storyteller", "跟我聊聊刘邦和鸿门宴是怎么回事？"),
        ("storyteller", "那后来他怎么样了？"),
        ("storyteller", "还有吗？接着说说"),
        ("friend", "长期熬夜对身体有什么危害？"),
        ("friend", "想想刘邦"),
        ("friend", "记住：我有个大学同学也叫刘邦，现在在成都春熙路开了一家精品咖啡馆"),
        ("friend", "我那个叫刘邦的同学在哪里开咖啡馆？"),
        ("sharp", "历史上刘邦怎么封张耳的？"),
    ]
    dialogue_log: list[dict[str, Any]] = []
    for turn_i, (taste, q_str) in enumerate(dialogue_turns, 1):
        live_brain.sensory.set_taste(taste)
        out = live_brain.chat(q_str)
        dialogue_log.append({"turn": turn_i, "taste": taste, "user": q_str, "reply": out["reply"], "mode": out.get("mode"), "ms": out.get("ms")})
        print(f"  [第 {turn_i} 轮 | 口味={taste} | {out.get('mode')} | {out.get('ms')} ms | 感={out.get('sense_mood', '-')}]", flush=True)
        print(f"    你: {q_str}", flush=True)
        print(f"    寄居蟹: {out['reply']}\n", flush=True)

    total_sec = round(time.perf_counter() - t_total, 2)
    report = {
        "total_sec": total_sec,
        "reload_ms": reload_ms,
        "checkpoint_mb": ckpt_mb,
        "tokenizer": "jieba" if HAS_JIEBA else "regex",
        "engine_stats": eng.summary_stats(),
        "sensory_stats": sensory.summary_stats(),
        "stages": stage_stats,
        "zero_forgetting": {"shiji_retained": f"{kept_sj}/{len(shiji_probes)}", "forgetting_pct": round(forgetting_pct, 4)},
        "closed_loop": {"hubs": len(selected_hubs), "sec": round(dt_dd, 2), "total_loops": total_loops, "learned_bridges": len(eng.learned_bridges)},
        "dialogue_acceptance": dialogue_log,
    }
    (out_dir / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"💾 三器官动态大脑训练与对话验收全部完成！总耗时 {total_sec}s | 存档: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
