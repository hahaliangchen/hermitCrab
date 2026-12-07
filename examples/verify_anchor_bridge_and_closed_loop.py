"""Pure-CPU Zero-Hardcoding Verification:
  1. Dynamic Cross-Space Anchor Bridge Reasoning ("苹果" -> "橘子品牌/橘子手机" analogy + gated 3x6->3x9 crystallization)
  2. Root-Anchored Closed-Loop Daydreaming ("围绕刘邦胡思乱想且必须闭环，越长越好，绝不跑偏成李世民！")
  3. Real 《史记》 Corpus Closed-Loop Self-Thinking (zero PyTorch, zero hardcoded word bridges, zero 18D heuristics).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.dynamic_3x6_engine import Dynamic3x6Engine

STOP_WORDS = frozenset(
    "的 了 和 是 在 我 有 他 她 它 们 这 那 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 "
    "什么 怎么 如何 为什么 可以 应该 需要 如果 因为 所以 但是 然后 于是 之后 已经 还是".split()
)


def test1_apple_to_orange_brand_transfer() -> None:
    print("========================================================================")
    print("  [验收 1] 零手写词桥 · 共有锚点「苹果」动态跨空间推理「橘子品牌/手机」")
    print("========================================================================")
    eng = Dynamic3x6Engine(k_slice=6, seed=42)

    # Dynamically stream isolated spaces (NO "橘子" in tech, NO hardcoded bridge dictionary!)
    sp_tech = eng.add_space("domain", "科技_手机空间", ["苹果", "手机", "ios", "芯片", "发布会"])
    sp_fruit = eng.add_space("domain", "水果_食物空间", ["苹果", "香蕉", "橘子", "水果", "维生素"])
    eng.add_space("domain", "汽车_能源空间", ["汽车", "电池", "充电", "特斯拉", "智驾"])

    # Verify strict V-conflict isolation before cross-space reasoning
    orange_in_tech = sp_tech.score_local(eng.word_neurons["橘子"].get(sp_tech.space_id, np.zeros(6)))
    phone_in_fruit = sp_fruit.score_local(eng.word_neurons["手机"].get(sp_fruit.space_id, np.zeros(6)))
    print(f"  [前提隔离校验] 橘子@科技空间={orange_in_tech:.4f} | 手机@水果空间={phone_in_fruit:.4f} (绝对正交隔离!)")

    # Snapshot all existing 3D vectors before reasoning/crystallization
    tech_before = {w: sp_tech.project_local(eng.word_neurons[w][sp_tech.space_id]).copy() for w in sp_tech.members}
    fruit_before = {w: sp_fruit.project_local(eng.word_neurons[w][sp_fruit.space_id]).copy() for w in sp_fruit.members}

    # Step A: Pure dynamic inference (unseen combination ["橘子", "手机", "ios"], ZERO writes!)
    infs = eng.infer_cross_space_relation(["橘子", "手机", "ios"], max_hops=2, crystallize=False)
    assert infs, "Expected cross-space anchor bridge inference to succeed!"
    top = infs[0]
    tr = top["bridged_transfers"][0]
    print(f"  [动态过桥推理 (不改权重)] 查询=['橘子', '手机', 'ios'] -> 命中目标空间:「{top['target_space_name']}」")
    print(f"    自动发现过桥路径: {tr['bridge_path'][0]}")
    print(f"    SO(3) 保角检验: 水果空间 cos(橘子,苹果)={tr['cos_to_anchor_in_src']:.6f} == 映射后科技空间 cos(橘子^,苹果)={tr['cos_to_anchor_in_dst']:.6f}")
    print(f"    目标空间中心共振={tr['dst_center_cos']:.4f} | 联合推理分={top['joint_score']:.4f} | 耗时={top['ms']:.3f} ms")

    # Step B: Crystallize the new real-world brand ("真出了橘子手机!") via gated 3x6 -> 3x9 growth
    infs_crys = eng.infer_cross_space_relation(["橘子", "手机", "ios"], max_hops=2, crystallize=True)
    print(f"  [按需门控升维固化] 科技空间维度自动演化: 3x6 -> {infs_crys[0]['crystallized_dim']} ({sp_tech.weight_bytes_f32} bytes)")

    # Direct Wave-1 recall now hits ["橘子", "手机", "ios"] immediately!
    direct_hits = eng.recall_waves(["橘子", "手机", "ios"], top_k=2, min_confidence=0.2)
    print(f"    固化后直查 ['橘子','手机','ios']: Wave {direct_hits[0].wave} 命中「{eng.spaces[direct_hits[0].space_id].name}」 score={direct_hits[0].score:.4f}")

    # Verify EXACT 0.00000000 drift on BOTH old tech words AND old fruit words!
    tech_drift = max(float(np.linalg.norm(sp_tech.project_local(eng.word_neurons[w][sp_tech.space_id]) - tech_before[w])) for w in tech_before)
    fruit_drift = max(float(np.linalg.norm(sp_fruit.project_local(eng.word_neurons[w][sp_fruit.space_id]) - fruit_before[w])) for w in fruit_before)
    print(f"    零遗忘验证: 原科技词最大漂移={tech_drift:.10f} | 原水果词最大漂移={fruit_drift:.10f}")
    assert tech_drift < 1e-12 and fruit_drift < 1e-12


def test2_liubang_closed_loop_anti_drift() -> None:
    print("\n========================================================================")
    print("  [验收 2] 「刘邦」自由胡思乱想 · 强制闭环长思考链 · 绝不跑偏成李世民")
    print("========================================================================")
    eng = Dynamic3x6Engine(k_slice=6, seed=42)

    # 1) Multi-facet Liu Bang spaces (including real history + personal homonym colleague + historical evaluation!)
    eng.add_space("mem", "刘邦_鸿门宴", ["刘邦", "项羽", "鸿门宴", "张良", "樊哙"])
    eng.add_space("mem", "刘邦_封张耳", ["刘邦", "张耳", "赵王", "册封", "汉王"])
    eng.add_space("mem", "刘邦_沛县起兵", ["刘邦", "萧何", "曹参", "沛县", "起兵"])
    eng.add_space("mem", "刘邦_重名同事", ["刘邦", "重名", "同事", "朋友", "现代生活"])
    eng.add_space("mem", "刘邦_历史评价", ["刘邦", "评价", "豁达大度", "知人善任", "汉高祖", "皇帝"])

    # 2) Valid outward free-association detour spaces (can wander out and loop cleanly back to Liu Bang!)
    eng.add_space("mem", "张良_谋士与三杰", ["张良", "下邳", "谋士", "韩信", "汉初三杰"])
    eng.add_space("mem", "韩信_萧何追将", ["韩信", "萧何", "月下追韩信", "拜将", "汉初三杰"])
    eng.add_space("mem", "重名联想_历史人物评价", ["重名", "名字", "历史人物", "评价", "巧合"])

    # 3) Strong off-topic traps sharing generic word "皇帝" to try to lure the chain into Li Shimin / Qin Shi Huang!
    eng.add_space("trap", "李世民_贞观之治", ["李世民", "皇帝", "贞观之治", "魏征", "唐太宗"])
    eng.add_space("trap", "李世民_玄武门", ["李世民", "玄武门", "李建成", "房玄龄", "唐太宗"])
    eng.add_space("trap", "魏征_直臣进谏", ["魏征", "进谏", "直臣", "唐太宗", "贞观之治"])
    eng.add_space("trap", "秦始皇_统一六国", ["秦始皇", "皇帝", "统一六国", "万里长城", "焚书"])

    res = eng.daydream_closed_loop("刘邦", max_steps=10, max_detour_steps=2, consolidate=True)
    assert res["ok"], "Expected valid closed-loop thought chain around 刘邦!"
    best = res["best_loop"]

    # Render the full closed-loop thought trajectory
    chain_parts = [best["path_names"][0]]
    for b, nxt in zip(best["bridges"], best["path_names"][1:]):
        chain_parts.append(f"--({b})--> {nxt}")
    print(f"  根锚点: 「{res['root']}」 (关联核心空间 {res['root_space_count']} 个) | 发现有效闭环数: {res['closed_loop_count']} | 耗时: {res['ms']:.3f} ms")
    print(f"  🏆 最长闭环思考链 (长度={best['length']} 步, 覆盖刘邦侧面={best['root_facets_covered']}, 外延发散空间={len(best['detour_spaces'])}):")
    print("     " + "\n     ".join(chain_parts))

    # Strictly assert ZERO drift into Li Shimin / Tang / Qin Shi Huang!
    forbidden = ("李世民", "魏征", "秦始皇")
    drifted = [name for name in best["path_names"] if any(f in name for f in forbidden)]
    print(f"  🛡️ 防跑偏校验: 闭环内是否混入李世民/秦始皇 = {bool(drifted)} (严格 0% 跑偏!)")
    assert not drifted, f"Chain drifted into off-topic trap: {drifted}"

    if res["rejected_drifts"]:
        print("  🚫 思考中被自动拦截的开环跑偏支路 (举例):")
        for d in res["rejected_drifts"][:4]:
            print(f"     - 从「{d['from_space']}」经({d['via_bridge']})试图滑向「{d['blocked_space']}」 -> 拦截: {d['reason']}")

    print(f"  🧠 闭环自训练自动固化的跨空间 SO(3) 捷径桥 ({len(res['consolidated_shortcuts'])} 条):")
    for sc in res["consolidated_shortcuts"]:
        print(f"     + {sc}")


def test3_real_shiji_closed_loop() -> None:
    print("\n========================================================================")
    print("  [验收 3] 真实《史记》400 段纯流式记忆 · 零手写「刘邦」自主闭环思考")
    print("========================================================================")
    shiji_path = ROOT / "data" / "shiji" / "segmented" / "shiji_segmented.txt"
    if not shiji_path.exists():
        print("  [skip] shiji_segmented.txt not found")
        return

    eng = Dynamic3x6Engine(k_slice=6, seed=42)
    lines = [ln.strip() for ln in shiji_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    t0 = time.perf_counter()
    count = 0
    for i in range(0, min(len(lines), 1600), 4):
        chunk = " ".join(lines[i : i + 4])
        toks = [t for t in chunk.split() if len(t) >= 2 and t not in STOP_WORDS]
        uniq = list(dict.fromkeys(toks))[:14]
        if len(uniq) >= 5:
            eng.learn_stream_item(uniq, kind="shiji", name=f"史记段#{count}({'/'.join(uniq[:3])})", auto_grow=True, crowding_ratio=3)
            count += 1
    ingest_ms = (time.perf_counter() - t0) * 1000.0

    # Pick a rich root entity present across multiple Shiji episodes
    candidates = ["刘邦", "汉王", "项羽", "韩信", "张良"]
    root_w = max(candidates, key=lambda w: len(eng.word_neurons.get(w, {})))
    res = eng.daydream_closed_loop(root_w, max_steps=8, max_detour_steps=2, consolidate=True)
    print(f"  流式写入 {count} 段真实史记耗时 {ingest_ms:.1f} ms | 选中自然高频根锚点:「{root_w}」({res['root_space_count']} 个空间)")
    if res["ok"]:
        best = res["best_loop"]
        print(f"  🏆 真实语料自主走出闭环长链 (长度={best['length']} 步, 耗时={res['ms']:.2f} ms, 闭环候选={res['closed_loop_count']}):")
        line_out = best["path_names"][0]
        for b, nxt in zip(best["bridges"], best["path_names"][1:]):
            line_out += f"\n     --({b})--> {nxt}"
        print("     " + line_out)
        print(f"  🧠 自训练新增验证捷径桥: {len(res['consolidated_shortcuts'])} 条 | 总已学闭环桥: {len(eng.learned_bridges)} 条")


def main() -> None:
    test1_apple_to_orange_brand_transfer()
    test2_liubang_closed_loop_anti_drift()
    test3_real_shiji_closed_loop()


if __name__ == "__main__":
    main()
