"""Check and summarize the frozen, label-free bridge probe. No model updates."""
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from direction_report import SEEDS

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "bridge_probe"


def convergence(layer):
    n = len(layer["names"])
    train, check = layer["rows"][:layer["cut"]], layer["rows"][layer["cut"]:]
    valid = Counter()
    candidates = defaultdict(list)
    complete = defaultdict(list)
    for i in range(n):
        if all(raw[i] == anon[i] == target[i] for raw, anon, target in layer["rows"]):
            complete[tuple(raw[i] is not None for raw, _, _ in layer["rows"])].append(i)
        pattern = tuple(row[0][i] is not None for row in train)
        exact = all(raw[i] == anon[i] == target[i] for raw, anon, target in train)
        valid["consistent"] += exact
        valid["under_two"] += exact and sum(pattern) < 2
        if exact and 2 <= sum(pattern) <= len(train) - 2:
            candidates[pattern].append(i)
            valid["eligible"] += 1
    groups = [v for _, v in sorted(candidates.items()) if len(v) >= 2]
    assert groups == layer["candidates"]
    # H needs two positives and negatives in discovery plus at least one
    # of each in verification. Bound all possible splits of these frozen rows.
    repeats = Counter(sum(sig) for sig, ids in complete.items() if len(ids) >= 2)
    possible = sum(count for hits, count in repeats.items()
                   if 3 <= hits <= len(layer["rows"]) - 3)
    details = []
    for group in groups:
        hits = sum(row[0][group[0]] is not None for row in check)
        consistent = all(raw[i] == anon[i] == target[i] and
                         (raw[i] is None) == (raw[group[0]] is None)
                         for raw, anon, target in check for i in group)
        details.append(dict(members=[layer["names"][i] for i in group], positive=hits,
                            consistent=consistent, certified=group in layer["H"]))
    # Verify external consequences using the native training split, independently
    # of the downstream decoder. No rendering or teacher labels enter this test.
    external = []
    for group in layer["H"]:
        active = [target for raw, _, target in train if raw[group[0]] is not None]
        assert len(active) >= 2
        external.append([i for i in range(n) if not any(i in g for g in layer["H"])
                         and all(row[i] is not None for row in active)])
    assert external == layer["outgoing"]
    return dict(readouts=n, train=len(train), check=len(check), **valid,
                repeated_support=repeats, possible_signatures=possible,
                groups=details, H=len(layer["H"]), G=len(layer["G"]),
                external=[[layer["names"][i] for i in ids] for ids in external])


def same_axes(row):
    # Compare complete A# payloads, preserving the actual room ids and polarity.
    # Only compare different slot roles that really occur together in this row.
    roles, axes, words = defaultdict(set), defaultdict(dict), {}
    for index, word, label, vector in row["facts"]:
        if index <= row["split"]:
            continue
        words[index] = word
        if label.startswith("PS#"):
            roles[index].add(label)
        if label.startswith("A#"):
            axes[index][label] = vector
    for i, j in combinations(sorted(roles), 2):
        if words[i] == words[j] or roles[i] & roles[j] or not axes[i] or not axes[j]:
            continue
        matched = axes[i].keys() == axes[j].keys() and all(
            abs(a-b) <= 1e-9 for k in axes[i] for a, b in zip(axes[i][k], axes[j][k]))
        if matched:
            yield [i, words[i], sorted(roles[i]), j, words[j], sorted(roles[j]), sorted(axes[i])]


def analyze(x, detail):
    passages = {p["title"]: p for p in x["passages"]}
    global_rooms = {g["slot"]: g for g in x["global"]}
    assert len(global_rooms) == len(x["global"])
    for p in passages.values():
        counts = [len(p["groups"]), 0, len(global_rooms), 0, 0, 0]
        for g in p["groups"]:
            opened = g["room"] is not None
            counts[1] += opened
            eligible = {tokens[0] for _, tokens in g["parts"] if len(tokens) == 1}
            assert eligible == set(g["eligible"]) and opened == (len(eligible) >= 2)
            assert {a[0] for a in g["pairs"]} == global_rooms.keys()
            raw = {member for member, _ in g["parts"]}
            matched, partial, span_only = [], [], []
            for slot, sides, shared, raw_shared, extra in g["pairs"]:
                source = global_rooms[slot]
                members = set(source["members"])
                assert shared == len(members & eligible) and raw_shared == len(members & raw)
                if raw_shared or sides[2]:
                    span_only.append(source["label"])
                if opened:
                    counts[3] += 1
                    if sides[2] or shared:
                        counts[4] += 1
                        counts[5] += int(extra > 0)
                        matched.append([source["label"], extra])
                    elif any(a and b for a, b in zip(g["frame"], sides)):
                        partial.append([source["key"], source["members"]])
            stringify = lambda a: json.dumps(a, ensure_ascii=False)
            detail.append([x["seed"], p["title"], g["key"], stringify(g["frame"]),
                           stringify(g["parts"]), len(eligible), int(opened), stringify(matched),
                           stringify(partial), stringify(span_only)])
        assert p["counts"] == counts

    stats, collisions = defaultdict(Counter), []
    for q in x["questions"]:
        p = passages[q["title"]]
        c = stats[q["set"]]
        c["n"] += 1
        for kind, count in zip(("groups", "PS", "S", "compared", "anchored", "built"), p["counts"]):
            c[kind] += int(count > 0)
        c["pairs"] += p["counts"][3]
        assert len(q["rows"]) == len(p["text"])
        labels = {z for row in q["rows"] for _, _, z, _ in row["facts"]}
        for prefix in ("PS#", "A#", "K#", "K2#"):
            c[prefix] += any(z.startswith(prefix) for z in labels)
        pairs = [[j+1, *hit] for j, row in enumerate(q["rows"]) for hit in same_axes(row)]
        c["same_A"] += bool(pairs)
        if pairs:
            collisions.append([q["set"], q["title"], q["q"], pairs])
    assert {s: c["n"] for s, c in stats.items()} == dict(train=64, review=32, transfer=16, swap=4)
    return dict(stats=stats, collisions=collisions, global_count=len(global_rooms),
                primer=convergence(x["primer"]), grade=convergence(x["grade"]))


def main():
    detail, summary, total = [], {}, defaultdict(Counter)
    for seed in SEEDS:
        x = json.loads((ROOT/f"{seed}.json").read_text(encoding="utf8"))
        assert seed == x["seed"]
        record = analyze(x, detail)
        baseline = ROOT.parent / "chain_audit" / f"{seed}.jsonl"
        if baseline.exists():
            passage_counts = {p["title"]: p["counts"] for p in x["passages"]}
            with baseline.open(encoding="utf8") as src:
                for line, q in zip(src, x["questions"], strict=True):
                    old = json.loads(line)
                    assert all(old[k] == q[k] for k in ("title", "q", "set"))
                    assert old["bridge_audit"] == passage_counts[q["title"]]
        summary[seed] = record
        for k, c in record["stats"].items():
            total[k].update(c)
        for k in ("primer", "grade"):
            print(seed, k, {a: b if a != "groups" else len(b) for a, b in record[k].items()})
    for group, counts in total.items():
        print(group, dict(counts))
    with (ROOT/"slots.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["种子", "课文", "槽组", "锚框", "成员与分词", "合格词数", "建房",
                         "匹配房及可迁入数", "仅单侧文字匹配", "保留完整跨度时的候选房"])
        writer.writerows(detail)
    (ROOT/"summary.json").write_text(json.dumps(dict(totals=total, seeds=summary),
                                               indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
