"""Ingest Real Chinese Human Commonsense Data into SelfChunked3BandRAG (Pure CPU).

Feeds our model-autonomous semantic chunker & 3-band sparse vectorizer with:
  1. `hellorobot/zh-common-sense-sft-v1` (train0 + val: 69,669 real Chinese commonsense Q&A!)
  2. `CLUE-C3` (`c3_reasoning_qa.jsonl`: deduplicated everyday Chinese life stories & dialogues!)
  3. `cahya/wikihow-en-zh` (`wikihow_en_zh.jsonl`: everyday procedural life wisdom!)
  4. Extracted + foundational everyday physical/causal commonsense relations (`commonsense_edges`).

Core 3x6 weights stay strictly relational (22 KB); real knowledge lives in model-chunked RAG blocks!
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.multidomain_washer import FastPOSNounGuard
from bert_simple.self_chunked_rag import SelfChunked3BandRAG

DATA_DIR = ROOT / "data" / "chinese_open"
CS_DIR = DATA_DIR / "commonsense"
C3_PATH = DATA_DIR / "qg_datasets" / "c3_reasoning_qa.jsonl"
SQLITE_PATH = ROOT / "outputs" / "big_chinese_tree" / "leaves_memory.sqlite"

# Universal everyday human physical & life commonsense relations (ConceptNet-style relation backbone)
PHYSICAL_COMMONSENSE_EDGES: list[tuple[str, str, str, float, str]] = [
    ("下雨", "导致", "地面湿滑和淋湿衣服", 4.5, "物理生活常识"),
    ("雨伞", "用于", "挡雨和防止被淋湿", 4.8, "物理生活常识"),
    ("伞", "用于", "遮阳和挡雨防淋湿", 4.5, "物理生活常识"),
    ("冰", "具有属性", "低温固态，受热会融化成液态水", 4.8, "物理生活常识"),
    ("太阳", "导致", "光照升温，使冰雪融化、水分蒸发", 4.5, "物理生活常识"),
    ("水", "用于", "解渴、清洁、做饭和维持生命", 4.8, "物理生活常识"),
    ("水", "具有属性", "0℃以下结冰，100℃左右沸腾变成水蒸气", 4.8, "物理生活常识"),
    ("火", "具有属性", "高温发光发热，可用于取暖做饭但也容易引发火灾或烫伤", 4.6, "物理生活常识"),
    ("刀", "用于", "切割食材或物品，刃口锋利使用时需防割伤", 4.6, "物理生活常识"),
    ("肚子饿", "促使", "进食补充能量，不会做饭可以点外卖、吃速食或简单煮面", 4.5, "物理生活常识"),
    ("饿", "促使", "吃饭补充体力和血糖", 4.5, "物理生活常识"),
    ("口渴", "促使", "喝水补充体内流失的水分", 4.6, "物理生活常识"),
    ("困", "促使", "睡觉休息以恢复大脑和身体精力", 4.5, "物理生活常识"),
    ("睡眠", "用于", "恢复体力、巩固记忆和修复神经疲劳", 4.6, "物理生活常识"),
    ("天气冷", "促使", "增添衣物保暖以防受凉感冒", 4.5, "物理生活常识"),
    ("熬夜", "导致", "睡眠不足、精力下降和免疫力变弱", 4.6, "物理生活常识"),
    ("植物", "前提是", "需要阳光、水分和空气进行光合作用才能生长", 4.6, "物理生活常识"),
    ("电", "具有属性", "驱动家电照明，但湿手触摸插座或漏电会导致触电危险", 4.8, "物理生活常识"),
    ("湿手", "导致", "导电风险大幅升高，绝不能直接碰电源插座", 4.8, "物理生活常识"),
    ("盐", "用于", "给饭菜调味并补充人体所需钠离子，但不宜过量摄入", 4.5, "物理生活常识"),
    ("过期食物", "导致", "细菌滋生和食物中毒，不能继续食用", 4.7, "物理生活常识"),
    ("红灯", "前提是", "交通规则规定红灯停、绿灯行，保障行人车辆安全", 4.7, "物理生活常识"),
    ("运动", "用于", "增强心肺功能、缓解压力和保持身体健康", 4.5, "物理生活常识"),
    ("冰箱", "用于", "低温冷藏保鲜食物，延缓细菌繁殖变质", 4.6, "物理生活常识"),
    ("手机", "用于", "即时通讯、上网获取信息、移动支付和日常办公", 4.5, "物理生活常识"),
    ("铁", "导致", "接触潮湿空气和氧气后容易生锈氧化", 4.6, "物理生活常识"),
    ("地震", "促使", "第一时间护住头颈躲在坚固桌下或承重墙角，震后迅速撤到空旷地带", 4.8, "物理生活常识"),
    ("油锅起火", "前提是", "千万不能用水浇，应立即盖上锅盖隔绝氧气并关火", 4.9, "物理生活常识"),
]

# Light relation pattern extractor for washing crisp everyday causal/functional edges out of real Chinese commonsense text
REL_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"([\u4e00-\u9fff]{2,6})(?:用来|用于|可以用来)([\u4e00-\u9fff]{2,10})"), "用于"),
    (re.compile(r"([\u4e00-\u9fff]{2,6})(?:会导致|容易导致|可能引起|会引起)([\u4e00-\u9fff]{2,10})"), "导致"),
    (re.compile(r"([\u4e00-\u9fff]{2,6})(?:有助于|有利于|能够有效)([\u4e00-\u9fff]{2,10})"), "能够"),
    (re.compile(r"([\u4e00-\u9fff]{2,6})(?:的主要作用是|的作用是|的功能是)([\u4e00-\u9fff]{2,12})"), "用于"),
]


def main() -> None:
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(SQLITE_PATH))
    rag = SelfChunked3BandRAG(conn, FastPOSNounGuard())
    rag.ensure_schema()

    docs_sft: list[tuple[str, str, str, str]] = []
    mined_edges: Counter = Counter()

    # 1. Load zh-common-sense-sft-v1 (val + train0, sampling up to 24,000 crisp diverse everyday QA records)
    src_counts: Counter = Counter()
    for p_name in ("zh_commonsense_sft_val.parquet", "zh_commonsense_sft_train0.parquet"):
        fp = CS_DIR / p_name
        if not fp.exists():
            continue
        tbl = pq.read_table(fp, columns=["messages", "source"])
        msgs_col = tbl["messages"].to_pylist()
        srcs_col = tbl["source"].to_pylist()
        for raw_m, src in zip(msgs_col, srcs_col):
            if len(docs_sft) >= 24000:
                break
            try:
                turns = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
            except Exception:
                continue
            if not turns or len(turns) < 2:
                continue
            u_txt = str(turns[0][1]).strip()
            a_txt = str(turns[1][1]).strip()
            if len(u_txt) < 4 or len(u_txt) > 90 or len(a_txt) < 15 or len(a_txt) > 900:
                continue
            # Keep clean everyday Chinese (skip noisy code dumps or heavy English)
            if "```" in a_txt or sum(1 for c in a_txt if "\u4e00" <= c <= "\u9fff") < len(a_txt) * 0.45:
                continue
            dom = f"中文常识[{src}]"
            docs_sft.append(("zh_commonsense_sft", dom, u_txt, a_txt))
            src_counts[str(src)] += 1

            # Mine clean everyday causal/functional edges directly from real commonsense explanations!
            for pat, r_cn in REL_PATTERNS:
                for m in pat.finditer(a_txt[:300]):
                    s, o = m.group(1).strip(), m.group(2).strip()
                    if 2 <= len(s) <= 5 and 2 <= len(o) <= 10 and s != o:
                        mined_edges[(s, r_cn, o)] += 1

    print(f"[1/4] 筛选中文常识 SFT 语料: {len(docs_sft):,} 条 (来源分布: {dict(src_counts.most_common(6))})", flush=True)
    r1 = rag.ingest_documents(docs_sft, clear_source="zh_commonsense_sft")
    print(f"      -> 自主语义分块: {r1['chunks_created']:,} 块 | 倒排索引: {r1['postings_created']:,} 条 | {r1['ms']} ms", flush=True)

    # 2. Load CLUE-C3 (deduplicated everyday Chinese stories & dialogues)
    docs_c3: list[tuple[str, str, str, str]] = []
    seen_ctx: set[str] = set()
    if C3_PATH.exists():
        with C3_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                ctx = str(rec.get("context", "")).strip()
                q = str(rec.get("question", "")).strip()
                ans = str(rec.get("answer", "")).strip()
                if len(ctx) < 25 or ctx[:30] in seen_ctx:
                    continue
                seen_ctx.add(ctx[:30])
                title = f"{q}({ans})" if ans else ctx[:24]
                docs_c3.append(("clue_c3", "生活常识故事", title, ctx))
    print(f"[2/4] 加载硬盘现成 CLUE-C3 生活故事与对话: {len(docs_c3):,} 篇独立语境", flush=True)
    r2 = rag.ingest_documents(docs_c3, clear_source="clue_c3")
    print(f"      -> 自主语义分块: {r2['chunks_created']:,} 块 | 倒排索引: {r2['postings_created']:,} 条 | {r2['ms']} ms", flush=True)

    # 3. Load WikiHow-zh (everyday procedural life wisdom)
    docs_wh: list[tuple[str, str, str, str]] = []
    wh_path = CS_DIR / "wikihow_en_zh.jsonl"
    if wh_path.exists():
        with wh_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                zh = str(rec.get("zh", "")).strip()
                if len(zh) >= 18:
                    docs_wh.append(("wikihow_zh", "生活方法指南", zh[:26], zh))
    print(f"[3/4] 加载 WikiHow 中文生活指南: {len(docs_wh):,} 条", flush=True)
    r3 = rag.ingest_documents(docs_wh, clear_source="wikihow_zh")
    print(f"      -> 自主语义分块: {r3['chunks_created']:,} 块 | 倒排索引: {r3['postings_created']:,} 条 | {r3['ms']} ms", flush=True)

    # 4. Persist everyday physical + mined commonsense relations (`commonsense_edges`)
    all_edges = list(PHYSICAL_COMMONSENSE_EDGES)
    for (s, r_cn, o), cnt in mined_edges.most_common(4000):
        if cnt >= 2:
            all_edges.append((s, r_cn, o, float(min(4.0, 1.5 + 0.5 * cnt)), "中文常识洗礼"))
    r4 = rag.ingest_commonsense_edges(all_edges, clear_source="中文常识洗礼")
    # Also ensure physical edges aren't duplicated across re-runs
    cur = conn.cursor()
    cur.execute("DELETE FROM commonsense_edges WHERE source = '物理生活常识'")
    cur.executemany(
        "INSERT INTO commonsense_edges (subj, rel, obj, weight, source) VALUES (?, ?, ?, ?, ?)",
        PHYSICAL_COMMONSENSE_EDGES,
    )
    conn.commit()
    stats = rag.get_stats()
    conn.close()
    total_s = time.perf_counter() - t0
    print(
        f"\n[4/4] 灌库完成 ({total_s:.2f}s)! "
        f"自控语义 RAG 总块数 = {stats['rag_chunks']:,} 块 | "
        f"人类日常常识关系 = {stats['commonsense_edges']:,} 条！"
    )


if __name__ == "__main__":
    main()
