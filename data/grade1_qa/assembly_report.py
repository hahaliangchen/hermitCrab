"""Grade already frozen assembly trials. Never imported by the reader."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent
OUT = DATA.parents[1] / "outputs" / "assembly_audit"
KEYS = {"train": "train", "review": "teacher/review",
        "transfer": "teacher/transfer", "swap": "life/teacher/check"}


def sentence_ids(sentences, answer):
    selected = [i for i, s in enumerate(sentences) if s in answer]
    if "".join(sentences[i] for i in selected) != answer:
        raise ValueError(answer)
    return " ".join(f"S{i+1}" for i in selected) or "空"


def verify_geometry(uid, positions, bridges):
    for p in positions:
        if len(p["lexical"]) != 3 or not all(map(math.isfinite, p["lexical"])):
            raise ValueError(f"{uid} invalid lexical vector")
    for bridge in bridges:
        for matrix in (bridge["rotation"], bridge["into_top"]):
            a, b, c = matrix
            det = sum(a[i] * (b[(i+1) % 3] * c[(i+2) % 3] - b[(i+2) % 3] * c[(i+1) % 3])
                      for i in range(3))
            if not abs(det - 1) < 1e-6:
                raise ValueError(f"{uid} invalid rotation determinant")
            for i, row in enumerate(matrix):
                for j, other in enumerate(matrix):
                    dot = sum(x * y for x, y in zip(row, other, strict=True))
                    if not abs(dot - int(i == j)) < 1e-6:
                        raise ValueError(f"{uid} non-orthogonal rotation")


def grade():
    historical = OUT.parent / "chain_audit" / "questions.csv"
    prior = {}
    if historical.exists():
        with historical.open(encoding="utf-8-sig", newline="") as f:
            prior = {r["编号"]: r for r in csv.DictReader(f)}
    keys = []
    for group, name in KEYS.items():
        for i, line in enumerate((DATA / (name + ".tsv")).read_text(encoding="utf8").splitlines(), 1):
            keys.append((group, i, *line.split("\t")))

    totals = defaultdict(Counter)
    rows = []
    for seed in (31, 57, 101, 2048, 20261213):
        records = json.loads((OUT / f"{seed}.json").read_text(encoding="utf8"))
        for record, (group, i, title, q, gold) in zip(records, keys, strict=True):
            uid = f"{seed}-{group}-{i:02}"
            if (record["set"], record["title"], record["q"]) != (group, title, q):
                raise ValueError(f"{uid} key order")
            old, answer = record["old"], record["answer"]
            tr, sentences = record["trace"], record["sentences"]
            stage = tr["stage"]
            closed = stage == "closed"
            if not closed and old != answer:
                raise ValueError(f"{uid} fallback changed")
            pos = tr["positions"]
            labels = [sentence_ids(sentences, s) for s in (gold, old, answer)]
            if prior:
                ref = prior[uid]
                if [ref["课文"], ref["问题"], ref["标准"], ref["提交"]] != [title, q, *labels[:2]]:
                    raise ValueError(f"{uid} baseline differs from B20")
            checks = tr["contrast_checks"]
            repaired = [c for c in checks if c["after"] is not None]
            if any(c["after"] > 1e-6 or c["after"] >= c["before"] for c in repaired):
                raise ValueError(f"{uid} unverified projection")
            addresses = {(p["row"], p["at"]) for p in pos}
            if len(addresses) != len(pos):
                raise ValueError(f"{uid} duplicate positions")
            verify_geometry(uid, pos, tr["bridges"])
            visits = tr["visits"]
            if any(pos[j]["row"] != v["row"] for v in visits for j in v["targets"]):
                raise ValueError(f"{uid} wrong row in visited target")
            visited = {v["row"] for v in visits}
            if closed:
                if not tr["bridges"] or not tr["root"] or not visits:
                    raise ValueError(f"{uid} missing evidence")
                if "".join(sentences[j] for j in sorted(visited)) != answer:
                    raise ValueError(f"{uid} answer outside visited rows")
            for key in [group, "all"] + (["held_out"] if group != "train" else []):
                counter = totals[key]
                counter.update(n=1, baseline=int(old == gold), trial=int(answer == gold),
                               changed=int(old != answer), fixed=int(old != gold == answer),
                               harmed=int(old == gold != answer), routed=int(closed),
                               routed_correct=int(closed and answer == gold),
                               fallback_correct=int(not closed and answer == gold),
                               positions=len(pos), projected=sum(bool(p["roles"]) for p in pos),
                               local_checks=tr["qk_checks"], visited_rows=len(visited))
                counter["rechecked"] += len(checks)
                counter["projected_rooms"] += len(repaired)
                counter[stage] += 1
            rows.append([uid, title, q, *labels, stage, len(pos), sum(bool(p["roles"]) for p in pos),
                         tr["frames"], tr["candidate_links"], tr["query_spaces"], len(tr["bridges"]),
                         " ".join(f"S{j+1}" for j in sorted(visited)), tr["qk_checks"],
                         " | ".join(" ".join(pos[j]["text"] for j in v["targets"]) for v in visits),
                         max((c["before"] for c in checks), default=""),
                         max((c["after"] for c in repaired), default="")])
    with (OUT / "questions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        table = csv.writer(f)
        table.writerow("编号 课文 问题 标准 原答 装配后 停止阶段 词位 有顶层角色 对比组 候选桥 问句命中空间 已用桥 下潜访问 局部核验 返回词位 PV原残差 PV修复残差".split())
        table.writerows(rows)
    result = json.dumps({"checked_B20": bool(prior), "groups": totals}, indent=2, ensure_ascii=False)
    (OUT / "summary.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    grade()
