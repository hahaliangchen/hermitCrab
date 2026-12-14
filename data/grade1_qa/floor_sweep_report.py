"""Paired floor diagnostics and sentence-level overrides. Never used by training."""
from collections import Counter
import csv
import json
from statistics import median

from cumulative_report import ROOT as PREVIOUS, read, summarize, verify
from attenuation_report import SEEDS, FACTORS

ROOT = PREVIOUS.parent / "m1_floor_sweep"
LEVELS = FACTORS + (0.05, 0.01, 0.001)
FLOORS = LEVELS[6:]


def export(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_groups():
    groups = {v: [] for v in FLOORS}
    for seed in SEEDS:
        batch = read(ROOT, seed)
        assert len(batch) == 52 * len(FLOORS)
        previous = read(PREVIOUS, seed) if (PREVIOUS/f"{seed}.jsonl").exists() else None
        for i, x in enumerate(batch):
            k = i % len(FLOORS)
            assert x["floor"] == FLOORS[k] and x["seed"] == seed
            verify(x, None, LEVELS[:7+k])
            base = batch[i-k]
            for key in ("title","q","set","gold","answer","truth","loss","scores","initial_trace","atoms"):
                assert x[key] == base[key]
            if previous and k == 0:
                assert all(x[key] == val for key,val in previous[i//4].items())
            groups[x["floor"]].append(x)
    return groups


def analyze_reread(x, initial=False):
    phase = "initial" if initial else "end"
    trace = x["initial_trace" if initial else "final_trace"]
    result = x if initial else x["steps"][-1]
    before = [v > .5 for v in result["scores"]]
    after = before.copy()
    changes = []
    for depth, step in enumerate(trace["history"], 1):
        for i, proposal in enumerate(step["proposals"]):
            if proposal is None:
                continue
            low, high = step["lower"][i], step["upper"][i]
            assert (low > .5) == proposal == (high > .5)
            assert min(abs(low-.5),abs(high-.5)) > trace["veto"][int(proposal)]
            assert trace["disputed"][i]
            if proposal != after[i]:
                causes = []
                if not any(before):
                    causes.append("empty")
                if (trace["base"][i] > .5) != before[i]:
                    causes.append("upper")
                if (before[i] or trace["pulled"][i] is not None) and (trace["low"][i] > .5) != before[i]:
                    causes.append("lower")
                assert causes
                changes.append(dict(seed=x["seed"], group=x["set"], title=x["title"], question=x["q"],
                    phase=phase, floor=x["floor"], sentence=i+1, text=x["text"][i],
                    target=x["truth"][i], initial_score=result["scores"][i],
                    before=before[i], after=proposal, helped=proposal == x["truth"][i],
                    triggered_by="+".join(causes), upper_base=trace["base"][i], lower_base=trace["low"][i],
                    depth=depth, cuts=json.dumps(step["cuts"],ensure_ascii=False),
                    detail_lower=low, detail_upper=high, veto=trace["veto"][int(proposal)],
                    uncut_answer=trace["uncut"], final_answer=result["answer"], gold=x["gold"]))
            after[i] = proposal
    assert "".join(s for s,b in zip(x["text"],after) if b) == result["answer"]
    return dict(initial=before==x["truth"], uncut=trace["uncut"]==x["gold"],
                final=after==x["truth"], requested=any(trace["disputed"]),
                split=bool(trace["history"]), changed=before!=after), changes


def main():
    groups = read_groups()
    all_rows, all_changes = [], []
    old = groups[FLOORS[0]]
    for floor, batch in groups.items():
        rows = []
        for x, base in zip(batch, old):
            r = summarize(x)
            first = r["first_correct"]
            r["floor"] = floor
            r["vs10"] = int(r["end_correct"]) - int(base["steps"][-1]["answer"]==x["gold"])
            r["floor_steps"] = sum(t["factor"]==floor for t in x["steps"])
            r["before_hit"] = first or 0
            r["floor_before_hit"] = sum(t["factor"]==floor for t in x["steps"][:first or 0])
            summary, changes = analyze_reread(x)
            r.update(summary)
            all_changes.extend(changes)
            if floor==FLOORS[0]:
                all_changes.extend(analyze_reread(x,True)[1])
            rows.append(r)
        all_rows.extend(rows)
        wrong = [r for r in rows if r["wrong"]]
        correct = [r for r in rows if not r["wrong"]]
        print("floor",floor, "by set",Counter(r["group"] for r in wrong if r["final"]),
              "by seed",Counter(r["seed"] for r in wrong if r["final"]))
        print("initial",sum(r["initial"] for r in wrong),"ever",sum(bool(r["first_correct"]) for r in wrong),
              "end",sum(r["final"] for r in wrong),"controls",sum(r["final"] for r in correct),
              "vs10",Counter(r["vs10"] for r in wrong),"loss",sum(r["end_loss"] for r in wrong),
              "median drop",median(r["drop"] for r in wrong),"tests",sum(r["tests"] for r in wrong))
        print("steps",sum(r["steps"] for r in wrong), "min",sum(r["floor_steps"] for r in wrong),
              "to first",sum(r["before_hit"] for r in wrong if r["final"]),
              "min to first",sum(r["floor_before_hit"] for r in wrong if r["final"]))
        print("reread wrong",Counter((r["initial"],r["uncut"],r["final"]) for r in wrong),
              "controls",Counter((r["initial"],r["uncut"],r["final"]) for r in correct))
    print("unaltered",Counter(tuple(analyze_reread(x,True)[0][k] for k in ("initial","uncut","final")) for x in old))
    export("questions.csv", all_rows)
    export("overrides.csv", all_changes)


if __name__ == "__main__":
    main()
