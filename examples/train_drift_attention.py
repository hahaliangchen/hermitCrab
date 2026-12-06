"""Train the 0.33 KB 3×6 Contrastive Directional Attention Scorer on 99,089 Real Book Passages (Pure CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.trained_drift_attention import train_contrastive_attention

BRAIN_DIR = ROOT / "outputs" / "big_chinese_tree"
SQLITE_PATH = BRAIN_DIR / "leaves_memory.sqlite"


def main() -> None:
    print("=" * 78)
    print("  纯 CPU 自监督对比训练：3×6 定向注意力权重（零人工标注，直接读 9.9 万行真书库）")
    print("=" * 78)
    res = train_contrastive_attention(SQLITE_PATH, BRAIN_DIR, max_episodes=8000, epochs=20)
    m = res["metrics"]
    print(f"[训练完成] 参数量: {res['n_params']} 个 ({res['raw_kb']} KB!)")
    print(f"  样本: 训练集 {m['train_episodes']:,} 组 × 4 候选 | 留出验证集 {m['val_episodes']:,} 组 × 4 候选")
    print(f"  耗时: 语流采样 {m['mine_ms']} ms | 纯 CPU 反向传播训练 {m['train_ms']} ms\n")
    print(f"  [训练前 留出验证集] {m['before_val']}")
    print(f"  [训练后 留出验证集] {m['after_val']}\n")
    print("  [学到的白盒注意力物理权重 (正=吸引推进, 负=强力抑制)]:")
    for k, v in sorted(res["learned_linear_weights"].items(), key=lambda kv: kv[1], reverse=True):
        print(f"    {k:28s}: {v:+.3f}")


if __name__ == "__main__":
    main()
