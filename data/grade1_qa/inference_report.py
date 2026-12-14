"""Score the B27 frozen interventions. No teacher key is passed to the reader."""
import csv
import json
import math
from collections import Counter, defaultdict

from assembly_report import DATA, KEYS, OUT as ASSEMBLY, sentence_ids, verify_geometry

OUT = ASSEMBLY.parent / "inference_audit"


def show_path(trace):
    words = {(p["row"], p["at"]): p["text"] for p in trace["positions"]}
    proposals = trace["inference"]["proposals"]
    if not proposals:
        return ""

    def show(atom):
        row, at = atom["row"], atom["at"]
        location = "Q" if row is None else f"S{row + 1}"
        return f"{location}[{at}] {words[row, at]} ({atom['slot']})"

    for p in proposals:
        if p["root"]["row"] is not None or p["via"]["row"] == p["target"]["row"]:
            raise ValueError("bad direction")
        if any((a["row"], a["at"]) not in words for a in (p["root"], p["via"], p["target"])):
            raise ValueError("invalid occurrence")
        if not (p["first"] > 0 and p["relay"] > 0 and 0 < p["gate"] <= 1):
            raise ValueError("invalid activation")
        if not math.isclose(math.hypot(*p["direction"]), 1, abs_tol=1e-6):
            raise ValueError("invalid projection")
    best = max(proposals, key=lambda p: p["first"] * p["relay"] * p["gate"])
    return " → ".join(show(best[k]) for k in ("root", "via", "target"))


def verify_messages(rep):
    seen = {}
    for i, p in enumerate(rep["proposals"]):
        key = (json.dumps(p["root"], sort_keys=True), json.dumps(p["via"], sort_keys=True),
               p["target"]["row"], p["target"]["slot"], p["target"]["channel"])
        prev = rep["proposals"][seen.setdefault(key, i)]
        if (p["direction"], p["gate"]) != (prev["direction"], prev["gate"]):
            raise ValueError("different projections collapsed")
    if list(seen.values()) != rep["messages"]:
        raise ValueError("missing or duplicated projected direction")
    return len(seen)


def compare_first(table):
    """Optional check against archived runs before repeated messages were merged."""
    folder = OUT.parent / "inference_first"
    if not (folder / "questions.csv").exists():
        return False
    for seed in (31, 57, 101, 2048, 20261213):
        a, b = [json.loads((d / f"{seed}.json").read_text(encoding="utf8")) for d in (folder, OUT)]
        for first, now in zip(a, b, strict=True):
            if any(first[k] != now[k] for k in ("title", "q", "old", "sentences")):
                raise ValueError("first run is not a paired control")
            old, new = [r["trace"]["inference"] for r in (first, now)]
            if old["proposals"] != new["proposals"] or old["before"] != new["before"]:
                raise ValueError("proposal or original score changed")
    with (folder / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
        historical = list(csv.DictReader(f))
    separate = OUT.parent / "inference_separate"
    isolated = {}
    if (separate / "questions.csv").exists():
        with (separate / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
            isolated = {r["编号"]: r for r in csv.DictReader(f)}
        for seed in (31, 57, 101, 2048, 20261213):
            controls, runs = [json.loads((d / f"{seed}.json").read_text(encoding="utf8"))
                              for d in (separate, OUT)]
            for control, run in zip(controls, runs, strict=True):
                prev, now = [r["trace"]["inference"] for r in (control, run)]
                if any(now[k] != prev[k] for k in ("proposals", "messages", "before", "after")):
                    raise ValueError("joint review changed an earlier inference stage")
                if not now["joint_review"] and control["answer"] != run["answer"]:
                    raise ValueError("changed answer outside joint review")
    with (OUT / "changes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("编号 课文 问题 标准 原装配 重复回送 分开重读 联合半量 联合全量 原始选句 去重后初选 候选数 回送数 联合重读 最强候选路径".split())
        for first, row in zip(historical, table, strict=True):
            if first["编号"] != row[0]:
                raise ValueError("question order changed")
            separate_answer = isolated[row[0]]["完整回送"] if isolated else None
            answers = {first["完整回送"], *row[4:7]}
            if separate_answer is not None:
                answers.add(separate_answer)
            if len(answers) > 1:
                writer.writerow([*row[:5], first["完整回送"], separate_answer, *row[5:7],
                                 row[14], row[16], *row[8:10], *row[-2:]])
    return True


def grade():
    prior = {}
    if (ASSEMBLY / "questions.csv").exists():
        with (ASSEMBLY / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
            prior = {r["编号"]: r for r in csv.DictReader(f)}
    keys = []
    for group, name in KEYS.items():
        lines = (DATA / (name + ".tsv")).read_text(encoding="utf8").splitlines()
        keys.extend((group, i, *s.split("\t")) for i, s in enumerate(lines, 1))

    summaries = defaultdict(Counter)
    table = []
    for seed in (31, 57, 101, 2048, 20261213):
        records = json.loads((OUT / f"{seed}.json").read_text(encoding="utf8"))
        for record, (group, i, title, q, gold) in zip(records, keys, strict=True):
            uid = f"{seed}-{group}-{i:02}"
            if (record["set"], record["title"], record["q"]) != (group, title, q):
                raise ValueError(f"misaligned key {uid}")
            old, half, new = (record[k] for k in ("old", "half", "answer"))
            sentences = record["sentences"]
            labels = [sentence_ids(sentences, x) for x in (gold, old, half, new)]
            if prior:
                ref = prior[uid]
                if [ref["课文"], ref["问题"], ref["标准"], ref["装配后"]] != [title, q, *labels[:2]]:
                    raise ValueError(f"assembly control changed {uid}")
            tr = record["trace"]
            verify_geometry(uid, tr["positions"], tr["bridges"])
            rep = tr["inference"]
            example = show_path(tr)
            scores = [rep["before"], record["half_scores"], rep["after"]]
            if not all(len(y) == len(sentences) and all(map(math.isfinite, y)) for y in scores):
                raise ValueError(f"malformed scores {uid}")
            predictions = ["".join(s for s, v in zip(sentences, y) if v > 0.5) for y in scores]
            if record["control"] is not None and record["control"][0] != predictions[-1]:
                raise ValueError(f"matrix output not consumed {uid}")
            target = [int(s in gold) for s in sentences]
            losses = [sum(0.5 * (v-t)**2 for v, t in zip(y, target)) for y in scores]
            delta = max(abs(a-b) for a, b in zip(scores[0], scores[2]))
            count = len(rep["proposals"])
            unique = verify_messages(rep)
            stats = dict(joint=rep["joint_review"], messages=unique, n=1, old=old == gold, half=half == gold, new=new == gold,
                         proposed=count > 0, atoms=count, changed_score=delta > 1e-12,
                         changed_choice=predictions[0] != predictions[2],
                         initial_before=predictions[0] == gold, initial_after=predictions[2] == gold,
                         lower_loss=losses[0] - losses[2] > 1e-12,
                         higher_loss=losses[2] - losses[0] > 1e-12,
                         loss_before=losses[0], loss_half=losses[1], loss_after=losses[2],
                         changed=old != new, fixed=old != gold == new, harmed=old == gold != new,
                         half_fixed=old != gold == half, half_harmed=old == gold != half,
                         dose_change=half != new, closed=tr["stage"] == "closed",
                         checks=rep["first_checks"] + rep["relay_checks"])
            for name in [group, "all"] + (["held_out", f"seed_{seed}"] if group != "train" else []):
                summaries[name].update(stats)
            table.append([uid, title, q, *labels, tr["stage"], count, unique, delta, *losses,
                          *(sentence_ids(sentences, p) for p in predictions), int(rep["joint_review"]), example])
    with (OUT / "questions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("编号 课文 问题 标准 原装配 保留一半 完整回送 篇内装配阶段 候选数 回送数 最大分差 初始损失 半量损失 完整损失 初始选句 半量选句 完整选句 联合重读 最强候选路径".split())
        writer.writerows(table)
    result = json.dumps({"checked_assembly": bool(prior), "checked_first": compare_first(table),
                         "groups": summaries}, indent=2)
    (OUT / "summary.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    grade()
