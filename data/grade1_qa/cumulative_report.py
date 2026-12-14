"""Verify the cumulative post-grading experiment and export its trajectories."""
import csv
import json
from collections import Counter
from statistics import median

from attenuation_report import ROOT as SINGLE, SEEDS, FACTORS, loss, errors

ROOT = SINGLE.parent / "m1_cumulative"


def read(root, seed):
    with (root / f"{seed}.jsonl").open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def verify(x, previous, factors=FACTORS):
    path = [x, *x["steps"]]
    ids = set()
    for j, step in enumerate(path):
        assert abs(loss(step["scores"], x["truth"]) - step["loss"]) < 1e-9
        if j:
            assert step["factor"] in factors and step["id"] not in ids
            assert path[j-1]["loss"] > step["loss"]
            ids.add(step["id"])
    n = x["atoms"]
    assert x["tests"] == len(factors) * sum(n-i for i in range(len(path)))
    accepted = set()
    value = x["loss"]
    for t in x["mild"]:
        assert t["id"] not in accepted and t["factor"] in FACTORS[:3]
        assert t["loss"] < value and abs(t["loss"] - loss(t["scores"],x["truth"])) < 1e-9
        value = t["loss"]
        accepted.add(t["id"])
    assert len(x["shuffled"]) == 10
    if previous is not None:
        assert all(previous[k] == x[k] for k in ("seed","set","title","q","answer","truth","gold"))
        assert n == len(previous["trials"]) and abs(previous["loss"]-x["loss"]) < 1e-9
        best, i, factor = min((l, i, f) for i, t in enumerate(previous["trials"], 1)
                              for f, l, _ in t["curve"])
        first = path[1]
        assert abs(first["loss"]-best) < 1e-9
        assert first["answer"] == previous["best_answer"]
        assert first["id"] == i and first["factor"] == factor


def summarize(x):
    path = [x, *x["steps"]]
    mild = [x, *x["mild"]]
    hit = [i for i,t in enumerate(path) if t["answer"] == x["gold"]]
    coarse = [i for i,t in enumerate(path) if errors(t["scores"],x["truth"]) == 0]
    return dict(seed=x["seed"], group=x["set"], title=x["title"], question=x["q"],
                wrong=0 not in hit, initial_loss=x["loss"], end_loss=path[-1]["loss"],
                drop=1-path[-1]["loss"]/x["loss"], steps=len(path)-1, atoms=x["atoms"],
                first_coarse=coarse[0] if coarse else None,
                first_correct=hit[0] if hit else None,
                end_coarse=len(path)-1 in coarse, end_correct=len(path)-1 in hit,
                one_correct=1 in hit, gold=x["gold"], original=x["answer"],
                end_answer=path[-1]["answer"], tests=x["tests"],
                mild_steps=len(mild)-1, mild_loss=mild[-1]["loss"],
                mild_correct=mild[-1]["answer"]==x["gold"],
                mild_ever=any(t["answer"]==x["gold"] for t in mild),
                shuffled_hits=sum(t["answer"]==x["gold"] for t in x["shuffled"]))


def write_csv(name, rows):
    with (ROOT/name).open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    items = []
    for seed in SEEDS:
        batch = read(ROOT, seed)
        assert Counter(x["set"] for x in batch) == {"review":32, "transfer":16, "swap":4}
        previous = read(SINGLE, seed) if (SINGLE/f"{seed}.jsonl").exists() else [None]*len(batch)
        for x, old in zip(batch, previous, strict=True):
            verify(x, old)
        items.extend(batch)
    rows = [summarize(x) for x in items]
    write_csv("questions.csv", rows)
    write_csv("steps.csv", [dict(seed=x["seed"],group=x["set"],title=x["title"],question=x["q"],
        step=j, word=t["word"],side="Q" if t["row"] is None else f"S{1+t['row']}",
        token=t["token"],room=t["room"],slot=t["slot"],ordinal=t["ordinal"],
        factor=t["factor"],loss=t["loss"],coarse_errors=errors(t["scores"],x["truth"]),
        final_correct=t["answer"]==x["gold"],answer=t["answer"],scores=t["scores"])
        for x in items for j,t in enumerate(x["steps"],1)])
    for label in ["review","transfer","swap","wrong","control",*SEEDS]:
        group = [r for r in rows if (label=="control") != r["wrong"] and
                 label in (r["group"],r["seed"],"wrong","control")]
        fixed = [r["first_correct"] for r in group if r["first_correct"] is not None]
        print(label,len(group),"oracle first hit",len(fixed),"median steps",median(fixed) if fixed else "-",
              "one",sum(r["one_correct"] for r in group),
              "end",sum(r["end_correct"] for r in group),
              "initial coarse correct",sum(r["first_coarse"]==0 for r in group),
              "ever coarse",sum(r["first_coarse"] is not None for r in group),
              "end coarse",sum(r["end_coarse"] for r in group),
              "loss",round(sum(r["initial_loss"] for r in group),5),
              round(sum(r["end_loss"] for r in group),5),
              "median drop",round(median(r["drop"] for r in group)*100,2),
              "steps",median(r["steps"] for r in group),"tests",sum(r["tests"] for r in group))
    for k in (1,2,3,5,10,20,30,50,100):
        by_step = Counter()
        for x in items:
            path = [x,*x["steps"]][:k+1]
            if x["answer"] != x["gold"]:
                by_step["ever"] += any(t["answer"]==x["gold"] for t in path)
                by_step["correct"] += path[-1]["answer"]==x["gold"]
            else:
                by_step["lost"] += path[-1]["answer"]!=x["gold"]
        print(k,dict(by_step))
    for label in ("review","transfer","swap","wrong","control"):
        group = [x for x in items if (label=="control") == (x["gold"]==x["answer"])
                 and label in (x["set"],"wrong","control")]
        counts = [sum(x["shuffled"][j]["answer"]==x["gold"] for x in group) for j in range(10)]
        print(label,"mild end",sum(summarize(x)["mild_correct"] for x in group),
              "mild ever",sum(summarize(x)["mild_ever"] for x in group),
              "shuffled hits",counts,sum(counts)/10)


if __name__ == "__main__":
    main()
