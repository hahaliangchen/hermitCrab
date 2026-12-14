"""Summarize the ignored frozen_relation_attenuation test. No training or model input."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "m1_attenuation"
SEEDS = (31, 57, 101, 2048, 20261213)
FACTORS = (.95, .9, .8, .6, .4, .2, .1)


def loss(scores, truth):
    assert len(scores) == len(truth)
    return sum((s - t) ** 2 / 2 for s, t in zip(scores, truth))


def errors(scores, truth):
    return sum((s > .5) != t for s, t in zip(scores, truth))


def position(t):
    return t["s"], t["token"]


def name(t):
    side = "Q" if t["s"] is None else f"S{t['s'] + 1}"
    return f"{side}[{t['token']}]·{t['word']}·{t['room']}"


def analyze(x):
    y, baseline, truth = x["scores"], x["loss"], x["truth"]
    assert math.isclose(loss(y, truth), baseline, abs_tol=1e-12)
    err = errors(y, truth)
    assert (err == 0) == (x["coarse"] == x["gold"])
    trials = x["trials"]
    groups = defaultdict(list)
    for t in trials:
        assert tuple(c[0] for c in t["curve"]) == FACTORS
        for _, value, scores in t["curve"]:
            assert math.isclose(loss(scores, truth), value, abs_tol=1e-12)
        groups[position(t)].append(t)

    def candidates(floor):
        for group in groups.values():
            for t in group:
                for f, value, scores in t["curve"]:
                    if f >= floor:
                        yield value, f, t, scores, errors(scores, truth)

    runs = list(candidates(.1))
    best, f, t, scores, remaining = min(runs, key=lambda r: r[0])
    # Directional conflict at the same word position under a fixed 20% attenuation.
    mixed = any(min(gains) < -1e-9 and max(gains) > 1e-9
                for group in groups.values()
                for gains in [[r["curve"][2][1] - baseline for r in group]])
    fixes = [r for r in runs if err and not r[4] and r[0] < baseline]
    assert len(fixes) == len(x["verified"])
    retained = [f for _, f, ans in x["verified"] if ans == x["gold"]]
    mild = list(candidates(.8))
    wrong = x["answer"] != x["gold"]
    row = dict(seed=x["seed"], set=x["set"], title=x["title"], question=x["q"],
               wrong=wrong, coarse_errors=err, trials=len(trials), mixed=mixed,
               loss=baseline, best_loss=best, drop=1-best/baseline,
               best=name(t), factor=f, remaining=remaining,
               mild_drop=1-min(r[0] for r in mild)/baseline,
               fewer=any(r[4] < err and r[0] < baseline for r in runs),
               exact=bool(fixes), mild_exact=any(r[1] >= .8 for r in fixes),
               best_exact=bool(err and not remaining and best < baseline),
               verified_exact=bool(retained), mild_verified=any(f>=.8 for f in retained),
               best_final=x["best_answer"]==x["gold"], best_answer=x["best_answer"],
               improved_at_80=sum(t["curve"][2][1]<baseline for t in trials),
               multi_best=len(groups[position(t)]) > 1,
               best_scores=str(scores), scores=str(y), gold=x["gold"], answer=x["answer"],
               coarse=x["coarse"], **{f"loss_{int(100*v)}":c[1] for v,c in zip(FACTORS,t["curve"])})
    return row


def main():
    items = []
    for seed in SEEDS:
        data = [json.loads(line) for line in (ROOT/f"{seed}.jsonl").read_text(encoding="utf8").splitlines()]
        assert all(x["seed"] == seed for x in data)
        counts = Counter(x["set"] for x in data)
        assert (counts["review"], counts["transfer"], counts["swap"]) == (32,16,4)
        items.extend(data)
    rows = [analyze(x) for x in items]
    with (ROOT/"questions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for label in ("review", "transfer", "swap", "all"):
        for wrong in (True, False):
            group = [r for r in rows if (label=="all" or label==r["set"]) and r["wrong"]==wrong]
            if not group:
                continue
            print(label, "wrong" if wrong else "control", len(group),
                  "atoms", sum(r["trials"] for r in group),
                  "pre-correct", sum(not r["coarse_errors"] for r in group),
                  "loss", round(sum(r["loss"] for r in group),5),
                  "oracle", round(sum(r["best_loss"] for r in group),5),
                  "median drop%, mild / all", *(round(median(r[k] for r in group)*100,2) for k in ("mild_drop","drop")),
                  "drop>=10%",sum(r["drop"]>=.1 for r in group),
                  {k:sum(r[k] for r in group) for k in ("mixed","multi_best","fewer","exact","mild_exact",
                      "best_exact","verified_exact","mild_verified","best_final","improved_at_80")})
    wrong = [x for x in items if x["answer"] != x["gold"]]
    for index, f in enumerate(FACTORS):
        drops, fewer, exact = [], 0, 0
        for x in wrong:
            err = errors(x["scores"], x["truth"])
            pairs = [(l,errors(y,x["truth"])) for t in x["trials"] for _,l,y in [t["curve"][index]]]
            drops.append(1-min(pairs)[0]/x["loss"])
            fewer += any(l<x["loss"] and n<err for l,n in pairs)
            exact += any(l<x["loss"] and n==0 and err for l,n in pairs)
        print(f, "median best drop%", round(median(drops)*100,2), "fewer", fewer, "exact", exact)


if __name__ == "__main__":
    main()
