"""Interactive Pure-CPU CLI Chat for the 3-Organ Dynamic 3x6->3x9 Dialogue Brain.

Usage:
    python examples/chat_dynamic_3x9_brain.py [--brain-dir outputs/dynamic_3x9_brain]

Commands during chat:
    记住：<新事实>      实时动态写入新空间 (< 1 ms, 0% 遗忘!)
    /taste friend|storyteller|sharp|calm   实时切换独立「感」3D 口味向量
    /think <锚点词>     触发围绕该锚点的局部注意力闭环长思考链
    /vocab <新词>       手动将新词临时添加到动态词表与分词器
    /sense <词>         查看该词自学习出来的 3D 情绪/空间/时间「感」向量
    /stats              查看大脑动态空间/升维/自训桥统计
    /reset              清空多轮工作记忆余辉
    /quit               退出
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.dynamic_dialogue_brain import DynamicDialogueBrain


def main() -> None:
    p = argparse.ArgumentParser(description="Chat with Pure-CPU Dynamic 3x6->3x9 Brain")
    p.add_argument("--brain-dir", type=str, default=str(ROOT / "outputs" / "dynamic_3x9_brain"))
    p.add_argument("--debug", action="store_true", help="Print white-box space/sense telemetry per turn")
    args = p.parse_args()

    t0 = time.perf_counter()
    brain = DynamicDialogueBrain.load(args.brain_dir)
    print(f"已加载纯 CPU 动态大脑 ({(time.perf_counter()-t0)*1000:.0f} ms) | {brain.engine.summary_stats()}")
    print(f"独立「感」中枢: {brain.sensory.summary_stats()}")
    print("输入问题直接对话；输入「记住：...」实时教我新知识；/taste /think /sense /stats /quit。\n")

    while True:
        try:
            q = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not q:
            continue
        if q in ("/quit", "quit", "exit"):
            break
        if q == "/reset":
            brain.reset_conversation()
            print("寄居蟹: 工作记忆余辉已清空。\n")
            continue
        if q == "/stats":
            print("寄居蟹:", brain.engine.summary_stats(), "| 感:", brain.sensory.summary_stats(), "\n")
            continue
        if q.startswith("/taste "):
            preset = q.split(None, 1)[1].strip()
            brain.sensory.set_taste(preset)
            print(f"寄居蟹: 独立「感」3D 口味已切换为 {preset} -> {brain.sensory.self_taste.round(2).tolist()}\n")
            continue
        if q.startswith("/sense "):
            w = q.split(None, 1)[1].strip()
            snap = brain.sensory.sense_tokens([w])
            print(f"寄居蟹: 「{w}」自学习感向量 -> 情绪VAD={snap.emo_3d.round(3).tolist()} | 空间={snap.space_3d.round(3).tolist()} | 时间={snap.time_1d} | 体感={snap.mood_label}\n")
            continue
        if q.startswith("/think "):
            w = q.split(None, 1)[1].strip()
            res = brain.chat(f"想想{w}")
            print(f"寄居蟹: {res['reply']}\n")
            continue
        if q.startswith("/vocab "):
            w = q.split(None, 1)[1].strip()
            brain.register_vocab_word(w)
            print(f"寄居蟹: 新词「{w}」已临时加入动态词表与分词器（当前动态词表数={len(brain.dynamic_vocab_words)}）。\n")
            continue

        res = brain.chat(q)
        print(f"寄居蟹: {res['reply']}")
        if args.debug:
            print(f"   [白盒] mode={res.get('mode')} | ms={res.get('ms')} | 感={res.get('sense_mood')} | afterglow={res.get('used_afterglow')} | hits={res.get('hit_spaces')}")
        print()


if __name__ == "__main__":
    main()
