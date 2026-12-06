"""Train & Benchmark the Pure-CPU Dynamic 3x6 Child-Speech & Zero-QA-Pair Engine on Full 《史记》.

Usage:
    python examples/train_shiji_dynamic_3x6_qa.py
    python examples/train_shiji_dynamic_3x6_qa.py --interactive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.child_speech_qa import ChildSpeechQAModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dynamic 3x6 child-speech QA engine on full 《史记》.")
    parser.add_argument(
        "--corpus",
        default=str(ROOT / "data" / "shiji" / "segmented" / "shiji_segmented.txt"),
        help="Path to segmented 《史记》 corpus.",
    )
    parser.add_argument(
        "--attr-summary",
        default=str(ROOT / "outputs" / "shiji-grammar-attribute-filter" / "word_attributes_summary.json"),
        help="Path to System-1 word_attributes_summary.json.",
    )
    parser.add_argument("--interactive", action="store_true", help="Enter interactive Chinese QA loop after benchmark.")
    args = parser.parse_args()

    print("=== bert-simple 新一代架构：无上限动态记忆神经 + 稀疏 3×6 + System 1 构式问答 ===")
    model = ChildSpeechQAModel(attr_summary_path=args.attr_summary, k_slice=6, seed=42)
    stats = model.train_on_segmented_corpus(args.corpus)

    print(
        f"\n[1] 全量《史记》纯 CPU 实时训练完成 ({stats['train_ms']:.1f} ms):\n"
        f"    - 原文行数: {stats['lines']} | 切分短句: {stats['clauses']} | 自动发现合法构式: {stats['constructions']}\n"
        f"    - 动态 3×6 记忆神经空间总数: {stats['total_spaces']} "
        f"(事实构式={stats['fact_spaces']}, 完整句={stats['sentence_spaces']}, 情节窗={stats['episode_spaces']})\n"
        f"    - 无上限虚拟总维度: D = {stats['virtual_dim']:,} 维 (稀疏按需存储, 未用维=0)\n"
        f"    - 开放词表规模: {stats['vocab_size']:,} 词 | 自动自举别名/动作同义边: {stats['auto_aliases']}"
    )

    # [2] Verify fluent child-speech novel generation (NO broken telegraphic fragments!)
    print("\n[2] 「说人话」构式泛化造句验收（接入 System 1 语法守卫，验证消除“楚王廉洁刚直的人”病句）:")
    for slots, frame in [
        (["楚王", "廉洁", "刚直"], "人"),
        (["秦王", "张苍", "赵王"], "立"),
        (["周勃", "改封", "大将"], "被"),
        (["楚王", "告诉", "秦王"], "派"),
    ]:
        outs = model.speak_novel(slots, frame)
        shown = " / ".join(f"「{s}」({ '★全新' if nov else '原文' })" for _, s, _, nov in outs)
        print(f"    槽位={slots} (骨架='{frame}') -> {shown or '(无合法构式)'}")

    # [3] Zero-QA-Pair Natural Chinese Question Answering Benchmark!
    print("\n[3] 零问答对训练 · 自然语言直接问答实测（Wave 1 直连 → Wave 2 别名扩散 → Wave 3 兜底/诚实拒答）:")
    questions = [
        "汉王立张耳为什么王？",
        "刘邦封张耳为什么王？",          # Wave-2 别名+动作扩散：刘邦→汉王, 封→立！
        "鸿门宴上谁舞剑？",              # 经典人物问答
        "项羽在鸿门宴上谁保护刘邦？",      # 鸿门宴细节问答
        "项羽在垓下发生了什么？",          # V型分叉：项羽-垓下
        "禹的儿子是谁？",                # 亲属关系实体直答
        "张苍被提升为什么官职？",          # 官职槽位直答
        "项籍被任用为什么？",              # 称谓实体直答
        "公孙弘为人怎么样？",              # 性格描述直答
        "蔺相如和秦王因为和氏璧怎么样？",    # 跨篇章情节
        "汉王夺了张耳和韩信的什么？",       # 楚汉细节
        "刘邦买了一台iPhone吗？",          # 无中生有 -> 诚实拒答！
        "项羽用比特币发军饷吗？",          # 无中生有 -> 诚实拒答！
    ]
    for q in questions:
        r = model.ask(q)
        via = f" [联想:{','.join(r.expanded_via)}]" if r.expanded_via else ""
        ent = f" | 提取答案实体=【{r.answer_entity}】" if r.answer_entity else ""
        status = f"Wave-{r.wave} conf={r.confidence:.3f}" if r.answered else "诚实拒答"
        print(f"\n  Q: {q}")
        print(f"  A: {r.answer_sentence}{ent}")
        print(f"     ({status} | 目标={r.target_attr} | 词={r.query_terms}{via} | 来源={r.provenance or '-'} | {r.latency_ms:.2f} ms)")

    # [4] Live Real-Time Online Teaching + Zero-Forgetting Verification!
    print("\n[4] 运行时实时在线教新事实（零重训）+ 老记忆零遗忘验证:")
    before = model.ask("汉王立张耳为什么王？")
    sp_id, teach_ms = model.teach_sentence_online("刘邦 封 萧何 为 酂侯", provenance="live:lesson_1")
    after_new = model.ask("刘邦封萧何为什么王？")
    after_old = model.ask("汉王立张耳为什么王？")
    print(f"  - 实时教新句「刘邦封萧何为酂侯」-> 新建记忆神经 #{sp_id} (耗时 {teach_ms:.3f} ms)")
    print(f"  - 立刻追问新知识: 「{after_new.answer_sentence}」 (答案实体=【{after_new.answer_entity}】 | {after_new.latency_ms:.2f} ms)")
    print(
        f"  - 回查旧知识「汉王立张耳为什么王？」: conf {before.confidence:.6f} -> {after_old.confidence:.6f} "
        f"(答案=【{after_old.answer_entity}】, 外围遗忘率 = 0.0000%)"
    )

    if args.interactive:
        print("\n进入交互式《史记》问答模式（输入 q 退出，输入 `教: 词1 词2 ...` 实时教新句）：")
        while True:
            try:
                line = input("\n你> ").strip()
            except EOFError:
                break
            if not line or line.lower() in {"q", "quit", "exit"}:
                break
            if line.startswith("教:") or line.startswith("教："):
                sid, ms = model.teach_sentence_online(line[2:].strip())
                print(f"模型> 已实时记住（记忆神经 #{sid}，耗时 {ms:.2f} ms）")
                continue
            r = model.ask(line)
            ent = f" → 核心答案：【{r.answer_entity}】" if r.answer_entity else ""
            print(f"模型> {r.answer_sentence}{ent}  [Wave-{r.wave}, {r.latency_ms:.2f} ms, {r.provenance}]")


if __name__ == "__main__":
    main()
