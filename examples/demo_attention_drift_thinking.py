"""Live Proof: Zero-Triple Real-Time Attention-Drift Thinking ("刘邦杀白马" Anti-Drift Test).

Demonstrates step-by-step attention shifting over raw text streams (NEVER opens `facts` triples!):
  Seed: "刘邦杀白马"
    -> Must naturally drift: 杀白马 -> 歃血为盟 -> 非刘氏不得封王 -> 天下共讨伐
    -> Must actively BLOCK tempting off-topic local associations: 的卢 / 白龙马 / 白马含权股 / 李广射杀白马将领!
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.attention_drift_thinker import AttentionDriftThinker
from bert_simple.multidomain_washer import FastPOSNounGuard

SQLITE_PATH = ROOT / "outputs" / "big_chinese_tree" / "leaves_memory.sqlite"


def main() -> None:
    conn = sqlite3.connect(str(SQLITE_PATH))
    thinker = AttentionDriftThinker(conn, FastPOSNounGuard())

    for seed in ("刘邦杀白马", "项庄舞剑", "苹果营养"):
        res = thinker.think_and_speak(seed, max_steps=4, inject_traps=True)
        print("\n" + "=" * 78)
        print(f"种子提示: 「{seed}」 | 根锚点: [{res.get('root_anchor')}] | 零三元组={res.get('zero_triples')} | 候选原始语流={res.get('clauses_in_pool')} 句 | {res.get('ms')} ms")
        print("=" * 78)
        print(f"【边想边说最终输出】\n  {res.get('thought_output')}\n")
        print("【每一步实时注意力漂移 & 防跑题拦截轨迹】")
        for st in res.get("drift_trace", []):
            if st["action"] == "shift":
                print(
                    f"  Step {st['step']}: 焦点 {st['from_focus']} ──▶ {st['to_focus']}\n"
                    f"      ✓ 胜出思维: 「{st['chosen_text']}」 ({st['source']})\n"
                    f"        [局部顺延={st['local_shift']} × 锚点引力={st['anchor_gravity']} × 新颖度={st['novelty']} => 得分={st['score']}]"
                )
                for tr in st.get("blocked_traps", []):
                    print(
                        f"      ✗ 拦截跑题诱饵: 「{tr['text']}」 ({tr['source']})\n"
                        f"        [局部联想高达 {tr['local_shift']}，但锚点引力仅 {tr['anchor_gravity']} → 乘积掐死 ({tr['final_score']})！]"
                    )
            else:
                print(f"  Step {st['step']}: ⏹ {st['reason']}")
    conn.close()


if __name__ == "__main__":
    main()
