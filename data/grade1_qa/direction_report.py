"""Summarize the signed relation experiment, with labels only after submission."""
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "relation_direction"
SEEDS = (31, 57, 101, 2048, 20261213)
TESTS = ("both", "positive", "negative", "reverse", "plain")
BLIND = ("blind", "blind_plain", "blind_paired", "blind_paired_plain")


def read():
    data = []
    for seed in SEEDS:
        with (ROOT / f"{seed}.jsonl").open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        assert len(rows) == 52 and all(x["seed"] == seed for x in rows)
        assert len({(x["set"], x["title"], x["q"]) for x in rows}) == len(rows)
        for row in rows:
            base, truth = row["base"], row["truth"]
            assert len(base) == len(truth) == len(row["text"])
            assert all(len(row[k]) == len(base) for k in BLIND)
            fp = [i for i, (s, t) in enumerate(zip(base, truth)) if s > 0.5 and not t]
            fn = [i for i, (s, t) in enumerate(zip(base, truth)) if s <= 0.5 and t]
            row["fp"], row["fn"] = fp, fn
            if fp and fn:
                row["group"] = "paired"
            elif fp:
                row["group"] = "extra"
            elif fn:
                row["group"] = "missing" if any(v > 0.5 for v in base) else "blank"
            else:
                row["group"] = "correct"
            if row["group"] != "correct":
                for k in TESTS:
                    after = row[k]["best"]
                    assert len(after) == len(row[k]["full"]) == len(base)
                    if row[k]["rate"] > 0:
                        assert loss(after, truth) + 1e-12 < loss(base, truth)
                    else:
                        assert after == base
                    assert all((a > 0.5) == t or (b > 0.5) != t
                               for b, a, t in zip(base, after, truth))
        data.extend(rows)
    return data


def loss(y, truth):
    return 0.5 * sum((v - t) ** 2 for v, t in zip(y, truth))


def exact(y, truth):
    return [s > 0.5 for s in y] == truth


def actions(rows, name):
    changes = Counter()
    for x in rows:
        old, new = x["base"], x[name]
        a, b = exact(old, x["truth"]), exact(new, x["truth"])
        changes["initial"] += a
        changes["correct"] += b
        changes["up"] += b and not a
        changes["down"] += a and not b
        changes["different"] += any((s > 0.5) != (t > 0.5) for s, t in zip(old, new))
    return dict(changes)


def both_sides(row, scores):
    b = row["base"]
    return (all(scores[i] > b[i] + 1e-12 for i in row["fn"])
            and all(scores[i] < b[i] - 1e-12 for i in row["fp"]))


def summarize(rows, name):
    out = Counter()
    for x in rows:
        r, t, b = x[name], x["truth"], x["base"]
        f, a = r["full"], r["best"]
        out["active"] += bool(r["blocks"])
        out["fixed_loss_down"] += loss(f, t) < loss(b, t) - 1e-12
        out["fixed_exact"] += exact(f, t)
        out["accepted"] += r["rate"] > 0
        out["exact"] += exact(a, t)
        if x["fp"] and x["fn"]:
            for label, y in (("fixed_both_sides", f), ("best_both_sides", a)):
                out[label] += both_sides(x, y)
    return dict(out)


def main():
    rows = read()
    for k in BLIND:
        print(k, actions(rows, k))
        for split in ("review", "transfer", "swap"):
            print(split, actions([x for x in rows if x["set"] == split], k))
    for seed in SEEDS:
        seed_rows = [x for x in rows if x["seed"] == seed]
        print(seed, {k: actions(seed_rows, k)["correct"] for k in BLIND})
    errors = [x for x in rows if x["group"] != "correct"]
    for kind in ("all", "paired", "blank", "missing", "extra"):
        cases = [x for x in errors if kind == "all" or x["group"] == kind]
        print(kind, len(cases))
        for k in TESTS if kind in ("paired", "all") else ("both", "plain"):
            print(k, summarize(cases, k))
    paired = [x for x in errors if x["group"] == "paired"]
    print("paired with matched atoms", sum(x["matches"] > 0 for x in paired))
    residuals = [x for x in paired if all(x["remaining"])]
    print("paired with both residuals", len(residuals))
    for k in TESTS:
        print(k, summarize(residuals, k))
    print("paired loss", sum(loss(x["base"], x["truth"]) for x in paired),
          {k: sum(loss(x[k]["best"], x["truth"]) for x in paired) for k in TESTS})
    for k in BLIND:
        print(k, "paired", actions(paired, k), "loss down",
              sum(loss(x[k], x["truth"]) + 1e-12 < loss(x["base"], x["truth"]) for x in paired),
              "both sides", sum(both_sides(x, x[k]) for x in paired))

    print("shared removal vs plain", Counter(
        (exact(x["both"]["best"], x["truth"]), exact(x["plain"]["best"], x["truth"]))
        for x in paired))
    print("distinct paired prompts", len({(x["title"], x["q"]) for x in paired}))
    print("distinct paired successes", len({(x["title"], x["q"]) for x in paired
                                           if exact(x["both"]["best"], x["truth"])}))
    for x in paired:
        if exact(x["both"]["best"], x["truth"]):
            print(x["seed"], x["q"], "matches", x["matches"], "remaining", x["remaining"],
                  "step", x["both"]["rate"])
            for i in x["fp"] + x["fn"]:
                print(x["text"][i], round(x["base"][i], 4),
                      {k: round(x[k]["best"][i], 4) for k in TESTS})


if __name__ == "__main__":
    main()
