"""Verify sealed traces and build offline diagnostics. No labels drive an intervention."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import zip_longest, combinations
from pathlib import Path

from direction_report import SEEDS, loss

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "chain_audit"
SETS = {"train": "训练", "review": "同课", "transfer": "新课", "swap": "换位"}
NAMES = {1: "沉淀D", 2: "抽象A", 4: "第一跳", 8: "接力", 16: "记忆命中", 32: "上层位置"}
CONTROLS = {"neither": "仅初读", "new": "仅新增关系", "gate": "仅旧门控", "both": "当前路径",
            "forced": "全篇复查"}
EPS = 1e-9


def name(mask):
    if mask == "local":
        return "补问侧A"
    if mask in CONTROLS:
        return CONTROLS[mask]
    return " + ".join(title for flag, title in NAMES.items() if mask & flag) or "原始"


def bits(y):
    return [v > 0.5 for v in y]


def show(y):
    return " ".join(f"S{i}" for i, v in enumerate(y, 1) if v > 0.5) or "空"


def close(a, b):
    if len(a) != len(b) or any(not math.isfinite(x-y) or abs(x-y) > EPS for x, y in zip(a, b)):
        raise ValueError(f"replay mismatch: {a} vs {b}")


def verify(x):
    n = len(x["text"])
    pre, post = x["coarse"], x["candidate"]
    for p in (pre, post):
        close(p["y1"], [a+b for a, b in zip(p["base"], p["m1"])])
        close(p["y2"], [a+b for a, b in zip(p["y1"], p["m2"])])
        edges = [0.] * n
        for i, j, v in p["edges"]:
            assert i != j and (p["alpha"][i] > 0 or v == 0)
            edges[j] += v
        close(edges, p["m2"])
    detail = x["pairs"]
    first, second = detail["order"].copy(), [0.] * n
    for src, j, _, _, value in detail["pairs"]:
        (first if src is None else second)[j] += value
    close(first, post["m1"])
    close(second, post["m2"])
    close(x["final"], post["y2"] if any(bits(post["y2"])) else pre["y2"])
    close(x["controls"]["both"], x["final"])
    close(x["controls"]["neither"], pre["y2"])
    close(x["variants"][0]["dynamic"], x["final"])
    assert len(x["variants"]) == 64 and {v["mask"] for v in x["variants"]} == set(range(64))
    assert len(x["bridges"]) == (x["bridge_audit"] or [0]*6)[-1]
    if x["local_query"]["count"] == 0:
        close(x["local_query"]["dynamic"], x["final"])
    assert x["counts"][3] == sum(a["kind"] == "fresh" for a in x["operands"])
    for j, a in enumerate(x["operands"], 1):
        assert a["id"] == j
        d = a["delta"]
        assert all(len(v) == n and all(map(math.isfinite, v)) for v in d.values())
        close(d["candidate"], [u+v+w for u, v, w in zip(d["base"], d["m1"], d["m2"])])
        if a["kind"] == "fresh":
            close(d["coarse"], [0.] * n)


def read(folder, seeds):
    for seed in seeds:
        idx = Counter()
        previous = folder.parent / "early_direction" / f"{seed}.jsonl"
        ref = {}
        if previous.exists():
            for line in previous.read_text(encoding="utf8").splitlines():
                r = json.loads(line)
                ref[r["set"], r["title"], r["q"]] = r
        seen = set()
        with (folder / f"{seed}.jsonl").open(encoding="utf8") as scores, (
                folder / f"{seed}.keys").open(encoding="utf8") as keys:
            for s, key in zip_longest(scores, keys):
                if not s or not key:
                    raise ValueError(f"incomplete audit seed {seed}")
                x = json.loads(s)
                title, q, t = json.loads(key)
                k = x["set"], title, q
                assert k not in seen and (x["title"], x["q"], x["seed"]) == (title, q, seed)
                seen.add(k)
                assert len(t) == len(x["text"])
                if ref and k[0] != "train":
                    assert ref[k]["truth"] == t and ref[k]["text"] == x["text"]
                    # B18/B19 kept the post-review continuous scores when both
                    # views were empty. The current fallback keeps the initial
                    # scores in that case. The actual submission must agree.
                    pre, post = x["coarse"]["y2"], x["candidate"]["y2"]
                    assert bits(x["final"]) == bits(ref[k]["base"])
                    close(post if not any(bits(pre)) else x["final"], ref[k]["base"])
                verify(x)
                idx[k[0]] += 1
                x["id"] = f"{seed}-{k[0]}-{idx[k[0]]:02d}"
                x["truth"] = t
                yield x
        assert idx == {"train": 64, "review": 32, "transfer": 16, "swap": 4}, idx


def stage(x):
    if not any(x["disputed"]):
        return "未复查"
    if not x["counts"][0]:
        return "复查未展开"
    return "有新增" if x["counts"][3] else "展开无新增"


def effect(old, new, t):
    if bits(old) == bits(new):
        return "提交不变"
    if bits(old) == t:
        return "改错"
    return "改对" if bits(new) == t else "仍错"


def kind(t, y):
    b = bits(y)
    if t == b:
        return "全对"
    if not any(b):
        return "空答"
    fp = any(z and not u for z, u in zip(b, t))
    fn = any(not z and u for z, u in zip(b, t))
    return "双侧" if fp and fn else "多选" if fp else "漏选"


def gate_keys(x):
    return {(("M1" if i is None else "正向" if i < j else "反向"), r//2, c//2)
            for i, j, r, c, *rest in x["pairs"]["gated"]}


def trace_atoms(x):
    # Marginal finite differences overlap. Do not add them as linear contributions.
    t, y = x["truth"], x["final"]
    old = loss(y, t)
    totals = Counter()
    top = []
    for a in x["operands"]:
        d = a["delta"]
        after = [v+w for v, w in zip(y, d["submitted"])]
        change = loss(after, t) - old
        room = a.get("room") or a["kind"]
        owner = "Q" if a["row"] is None else f"S{a['row']+1}"
        address = f"#{a['id']} {owner} {a.get('word','')} {room}"
        active = any(abs(z) > EPS for z in d["submitted"])
        if active:
            totals["active"] += 1
        if change < -EPS:
            totals["down"] += 1
        if bits(after) == t and bits(y) != t:
            totals["fix"] += 1
        if bits(after) != t and bits(y) == t:
            totals["break"] += 1
        top.append((change, a["id"], address, show(after), d["submitted"]))
    return totals, sorted(top)


def trajectory(x):
    t = x["truth"]
    p, b = x["coarse"], x["candidate"]
    scores = [p[k] for k in ("base", "y1", "y2")] + [b["y1"], b["y2"], x["final"]]
    return [show(s) for s in scores], [bits(s) == t for s in scores]


def outside_changes(x):
    first = bits(x["coarse"]["y2"])
    return [not d and a != b for d, a, b in zip(x["disputed"], first, bits(x["final"]))]


def variants(x):
    v = {r["mask"]: r for r in x["variants"]}
    return v, {k: x["forced"] if k == "forced" else x["controls"][k] for k in CONTROLS}


def interactions(v, truth):
    # A joint repair unavailable from either single change, on the same question.
    for a, b in combinations(NAMES, 2):
        if (a | b) not in v:
            continue
        ok = [bits(v[k]["dynamic"]) == truth for k in (0, a, b, a | b)]
        yield a, b, ok


def compact(x, top, score_labels, minimum, repairs):
    v, ctrl = variants(x)
    # Keep all active relation occurrences for inspection. IDs reference the raw JSONL.
    atoms = []
    def rounded(y):
        return [round(k, 8) for k in y]
    addresses = {}
    for dl, aid, label, selection, _ in top:
        a = x["operands"][aid-1]
        d = a["delta"]
        loc = (f"字节 {a['start']}–{a['end']}" if a["kind"] == "fresh"
               else f"词位 {a['token']}")
        if a["kind"] != "memory":
            loc += f" · 房 {a['slot']} · 序号 {a['ordinal']}"
        if "channel_index" in a:
            addresses[a["row"], a["channel"], a["channel_index"]] = aid
        if a["kind"] == "ground" and a["row"] is None and a["occurrences"][0][0] != 0:
            loc += " · 仅后续行"
        atoms.append([label, loc, round(dl, 9), selection,
                      *[rounded(d[k]) for k in ("base", "m1", "m2", "submitted")]])
    gates = []
    for i, j, r, c, u, dest, keep, signal in x["pairs"]["gated"]:
        gates.append([addresses[i, r, u], addresses[j, c, dest], keep, signal])
    gates.sort(key=lambda z: abs(z[3]*(1-z[2])), reverse=True)
    comparisons = [[name(k), show(y), show(y), round(loss(y, x["truth"]), 6)]
                   for k, y in ctrl.items()]
    v["local"] = x["local_query"]
    comparisons += [[name(k), show(v[k]["fixed"]), show(v[k]["dynamic"]),
                     round(loss(v[k]["dynamic"], x["truth"]), 6)]
                    for k in [*sorted(range(1, 64), key=lambda k: (k.bit_count(), k)), "local"]]
    return dict(id=x["id"], set=SETS[x["set"]], title=x["title"], q=x["q"], text=x["text"],
                truth=x["truth"], result=kind(x["truth"], x["final"]), stage=stage(x),
                pre=x["coarse"], post=x["candidate"], final=x["final"], disputed=x["disputed"],
                counts=x["counts"], read=x["read"], rooms=x["rooms"], bridges=len(x["bridges"]),
                controls=comparisons, gates=len(gates), gatePairs=gates, atoms=atoms, scores=score_labels,
                bridgeTrace=x["bridge_audit"], queryExtra=x["local_query"]["count"],
                outside=outside_changes(x), minimum=minimum, repairs=repairs,
                outcome=effect(x["coarse"]["y2"], x["final"], x["truth"]))


def report(folder, seeds, html):
    totals, interventions, paired = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    train_keys = defaultdict(set)
    records = []
    summary = []
    all_sets = ("训练", "同课", "新课", "换位", "留出")
    for x in read(folder, seeds):
        seed, t, y, group = x["seed"], x["truth"], x["final"], SETS[x["set"]]
        scopes = [group] if x["set"] == "train" else [group, "留出"]
        if x["set"] == "train":
            train_keys[seed].update(gate_keys(x))
        amounts, top = trace_atoms(x)
        seq, exact = trajectory(x)
        v, ctrl = variants(x)
        joint = []
        wins = [m for m, w in v.items() if bits(w["dynamic"]) == t]
        minimum = min((m.bit_count() for m in wins), default=None)
        repairs = [name(m) for m in sorted(wins) if m and m.bit_count() == minimum]
        single_fix = minimum == 1
        ordered = (any(t) and not all(t)
                   and min(z for z, u in zip(y, t) if u) > max(z for z, u in zip(y, t) if not u))
        outside = outside_changes(x)
        for a, b, ok in interactions(v, t):
            only = ok == [False, False, False, True]
            if only:
                joint.append(name(a | b))
            for g in scopes:
                bucket = paired[g, a, b]
                bucket["only"] += only
                bucket["loss"] += ok == [True, True, True, False]
                bucket["interaction"] += int(ok[3])-int(ok[2])-int(ok[1])+int(ok[0])
        entry = [x["id"], group, x["title"], x["q"], show(t), *seq, stage(x),
                 x["counts"][3], kind(t, y), len(x["bridges"]), len(x["pairs"]["gated"]),
                 len(top), amounts["active"], amounts["fix"], amounts["break"],
                 " / ".join(joint), top[0][2] if top and top[0][0] < -EPS else "",
                 minimum, " / ".join(repairs), show(outside), int(ordered), int(any(exact))]
        summary.append(entry)
        if html:
            records.append(compact(x, top, seq, minimum, repairs))
        for g in scopes:
            c = totals[g]
            c["n"] += 1
            for j, good in enumerate(exact):
                c[f"L{j}"] += good
                if j:
                    c[f"up{j}"] += good and not exact[j-1]
                    c[f"down{j}"] += not good and exact[j-1]
            c[stage(x)] += 1
            c["gated"] += bool(gate_keys(x))
            c["gate_reused"] += bool(train_keys[seed] & gate_keys(x))
            c["gate_delta"] += any(abs(a-b) > EPS for a, b in zip(ctrl["new"], y))
            c["qk"] += x["qk"] > 0
            c["memory"] += any(a["kind"] == "memory" for a in x["operands"])
            c["bridge"] += bool(x["bridges"])
            c["bridge_match"] += any(a["matches"] for a in x["bridges"])
            for key, amount in zip(("slots", "PS", "global_slots", "compared", "anchored", "built"),
                                   x["bridge_audit"] or [0]*6):
                c[key] += bool(amount)
            c["extra_query"] += bool(x["local_query"]["count"])
            c["extra_count"] += x["local_query"]["count"]
            c["extra_delta"] += any(abs(a-b)>EPS for a,b in zip(y, x["local_query"]["dynamic"]))
            c["atom_fix"] += amounts["fix"] > 0
            c["atom_break"] += amounts["break"] > 0
            c["atom_count"] += len(top)
            c["joint"] += bool(joint)
            c["any_fix"] += bool(minimum)
            c[f"minimum_{minimum if minimum is not None else 'none'}"] += 1
            c["unrepaired_ever_exact"] += not wins and any(exact)
            c["unrepaired_ordered"] += not wins and ordered
            c["unrepaired_atom_fix"] += not wins and amounts["fix"] > 0
            c["unrepaired_never_changes"] += not wins and all(
                bits(r["dynamic"]) == bits(y) for r in v.values())
            c["outside_changed"] += any(outside)
            c["outside_helped"] += any(o and u == z for o, u, z in zip(outside, bits(y), t))
            c["outside_hurt"] += any(o and u != z for o, u, z in zip(outside, bits(y), t))
            c["single_fix"] += single_fix
            c["joint_exclusive"] += bool(joint) and not single_fix
            c["flip_scope"] += any(bits(w["fixed"]) != bits(w["dynamic"]) for w in v.values())
            c["delta_scope"] += any(w["disputed"] != x["disputed"] for w in v.values())
            c["fallback"] += bits(x["candidate"]["y2"]) != bits(y)
            c["empty_score_difference"] += (not any(bits(y)) and any(
                abs(a-b) > EPS for a, b in zip(x["candidate"]["y2"], y)))
            c["m2_quiet"] += not any(x["coarse"]["alpha"])
            c["fixed_order"] += not exact[-1] and ordered
            for k, w in [*v.items(), ("local", x["local_query"]),
                         *((k, {"fixed": a, "dynamic": a}) for k, a in ctrl.items())]:
                m = interventions[g, k]
                out = w["dynamic"]
                m["correct"] += bits(out) == t
                m["up"] += bits(out) == t and not exact[-1]
                m["down"] += bits(out) != t and exact[-1]
                m["changed"] += bits(out) != bits(y)
                m["fixed"] += bits(w["fixed"]) == t
                m["diff"] += bits(out) != bits(w["fixed"])
                m["scope"] += w.get("disputed", x["disputed"]) != x["disputed"]
                m["loss"] += loss(out, t)
    def table(filename, header, rows):
        with (folder / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    table("questions.csv", ["编号", "题组", "课文", "问题", "标准", "局部", "第一跳", "初读",
                            "复算第一跳", "复算", "提交", "争议路径", "新增原子", "提交类型", "角色桥数",
                            "门控命中原子对", "干预数", "有影响", "减半改对数", "减半改错数", "仅联合改对",
                            "最降损原子（事后）", "最少减半节点数（空为无解）", "最小组合（事后）",
                            "争议外改判", "提交排序正确", "原路径曾全对"], summary)
    table("interventions.csv", ["范围", "干预", "固定复查全对", "重调度全对", "改对", "改错", "改变提交",
                                "复查范围改变", "重调度与固定提交不同", "总损失"],
          ([g, name(k), *[m[z] for z in ("fixed", "correct", "up", "down", "changed", "scope", "diff", "loss")]]
           for (g, k), m in interventions.items()))
    table("pairs.csv", ["范围", "节点甲", "节点乙", "仅联合改对", "仅联合改错", "联合效应差值"],
          ([g, name(a), name(b), m["only"], m["loss"], m["interaction"]]
           for (g, a, b), m in paired.items()))
    (folder / "summary.json").write_text(json.dumps(totals, ensure_ascii=False, indent=2), encoding="utf8")
    for g in all_sets:
        c = totals[g]
        print(g, c["n"], [c[f"L{j}"] for j in range(6)], "single / any / joint",
              c["single_fix"], c["any_fix"], c["joint"])
    if html:
        template = Path(__file__).with_name("chain_audit.html").read_text(encoding="utf8")
        payload = json.dumps(records, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        (folder / "report.html").write_text(template.replace("__TRACE__", payload.replace("<", "\\u003c")),
                                             encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--no-html", action="store_true")
    args = parser.parse_args()
    report(args.dir, args.seeds, not args.no_html)
