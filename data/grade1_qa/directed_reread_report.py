"""Grade the 3-way paired audit: assemble vs infer-relations vs directed-reread
across standard Grade-1 splits, post-Grade1 primer retention, and unseen follow-up material.
No teacher keys are passed to the reader; all keys are loaded independently after freezing."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from assembly_report import DATA, KEYS, sentence_ids, verify_geometry

OUT = Path(__file__).resolve().parents[2] / "outputs" / "directed_reread_audit"
SEEDS = (31, 57, 101, 2048, 20261213)
ALL_KEYS = {
    **KEYS,
    "primer_retest": "primer/check_key",
    "unseen_follow": "primer/follow_key",
}


def _hr_causal_ok(v):
    """Strict causal-independence check matching Rust `DescentVerification::causal_independent`."""
    a_ok = (
        v.get("isolated_dag_a", 0.0) > 1e-9
        and v.get("nomination_matches_forward_a") is True
        if v.get("branch_a_is_deep_dag")
        else v.get("marginal_a", 0.0) > 1e-9 and v.get("isolated_dag_a", 0.0) > 1e-9
    )
    b_ok = (
        v.get("isolated_dag_b", 0.0) > 1e-9
        and v.get("nomination_matches_forward_b") is True
        if v.get("branch_b_is_deep_dag")
        else v.get("marginal_b", 0.0) > 1e-9 and v.get("isolated_dag_b", 0.0) > 1e-9
    )
    return (
        a_ok
        and b_ok
        and v.get("without_a_survives") is True
        and v.get("without_b_survives") is True
        and v.get("shared_root_causal") is True
    )


def classify_gold_higher(higher_relations, gold_rows):
    """Return `(verified_on_gold, candidate_causal_only_on_gold)` strictly separating tiers."""
    verified_on_gold = any(
        hr["status"] == "verified"
        and _hr_causal_ok(hr["verification"])
        and hr["verification"].get("recursive_descent_verified", False) is True
        and hr["shared_target_row"] in gold_rows
        for hr in higher_relations
    )
    candidate_only_on_gold = int(
        not verified_on_gold
        and any(
            hr["status"] == "candidate_only"
            and _hr_causal_ok(hr["verification"])
            and hr["shared_target_row"] in gold_rows
            for hr in higher_relations
        )
    )
    return verified_on_gold, candidate_only_on_gold


def verify_pre_pairing_exclusion(uid, exp):
    """Verify invariant B31/B34: no verified relation from round k ever re-enters round > k,
    and every HigherRelation's branch rotation is a valid rigid SO(3) matrix."""
    verified_so_far = set()
    for r in exp["rounds"]:
        entered = set(r["entered_relation_ids"])
        overlap = entered & verified_so_far
        if overlap:
            raise ValueError(f"{uid} round {r['round']}: verified relations re-entered matrix: {overlap}")
        for vp in exp["verified_paths"]:
            if vp["round"] == r["round"]:
                verified_so_far.update(vp["relation_ids"])
    for hr in exp["higher_relations"]:
        if hr["status"] == "verified":
            v = hr["verification"]
            if not (v["cross_direction_align"] >= 0.45 and _hr_causal_ok(v)
                    and v.get("concrete_recovery_both") is True
                    and v.get("role_swap_rejected") is True
                    and v.get("recursive_descent_verified", False) is True):
                raise ValueError(f"{uid} higher relation {hr['id']} verified without passing checks")
        for b in hr["branches"]:
            m = b["rotation_to_common"]
            a, row_b, c = m
            det = sum(a[i] * (row_b[(i + 1) % 3] * c[(i + 2) % 3] - row_b[(i + 2) % 3] * c[(i + 1) % 3])
                      for i in range(3))
            orth_err = max(
                abs(sum(m[k][i] * m[k][j] for k in range(3)) - (1.0 if i == j else 0.0))
                for i in range(3) for j in range(3)
            )
            if not (abs(det - 1.0) < 1e-5 and orth_err < 1e-5):
                raise ValueError(f"{uid} invalid SO(3) det={det} orth_err={orth_err}")
    for trace in exp.get("recursive_descents", []):
        if trace.get("acyclic") is not True or trace.get("all_so3_valid") is not True:
            raise ValueError(f"{uid} invalid recursive descent trace {trace}")
        active = trace.get("currently_active")
        verified = trace.get("verified")
        if type(active) is not bool or type(verified) is not bool:
            raise ValueError(f"{uid} missing boolean active/verified in trace {trace}")
        if active and not verified:
            raise ValueError(f"{uid} active recursive descent trace failed verification {trace}")
        if not active and verified:
            raise ValueError(f"{uid} revoked recursive descent trace marked verified {trace}")


def grade():
    keys = []
    for group, name in ALL_KEYS.items():
        lines = (DATA / f"{name}.tsv").read_text(encoding="utf8").splitlines()
        keys.extend((group, i, *s.split("\t")) for i, s in enumerate(lines, 1))

    summaries = defaultdict(Counter)
    timing = Counter()
    term_counts = defaultdict(Counter)
    rows = []
    changes = []

    for seed in SEEDS:
        payload = json.loads((OUT / f"{seed}.json").read_text(encoding="utf8"))
        for k, v in payload["timing_ms"].items():
            timing[k] += v
        records = payload["records"]
        for rec, (group, i, title, q, gold) in zip(records, keys, strict=True):
            uid = f"{seed}-{group}-{i:02}"
            if (rec["set"], rec["title"], rec["q"]) != (group, title, q):
                raise ValueError(f"misaligned key {uid}")
            sentences = rec["sentences"]
            a_orig = rec["assemble"]
            a_inf = rec["infer"]
            a_dir = rec["directed"]
            exp = rec["directed_trace"]["exploration"]
            inf = rec["infer_trace"]["inference"]
            verify_geometry(
                uid,
                rec["directed_trace"]["positions"],
                rec["directed_trace"]["bridges"],
            )
            verify_pre_pairing_exclusion(uid, exp)

            target = [int(s in gold) for s in sentences]
            loss_before = sum(0.5 * (v - t) ** 2 for v, t in zip(exp["before"], target))
            loss_inf = sum(0.5 * (v - t) ** 2 for v, t in zip(inf["after"], target))
            loss_dir = sum(0.5 * (v - t) ** 2 for v, t in zip(exp["after"], target))

            inf_checks = inf["first_checks"] + inf["relay_checks"]
            dir_checks = exp["total_actual_checks"]
            recall_checks = exp["consolidation_recall_checks"]
            verif_checks = exp["verification_checks"]
            proposed = sum(r["proposed"] for r in exp["rounds"])
            evaluated = sum(r["evaluated"] for r in exp["rounds"])
            verified_n = exp["distinct_verified_paths_count"]
            convergent_n = exp["convergent_target_pairs_count"]
            causal_n = exp["causal_independent_pairs_count"]
            material_only_n = exp["material_only_count"]
            higher_cand_n = exp["higher_candidates_count"]
            higher_verified_n = exp["descent_verified_total"]
            higher_reused = exp["higher_reused_total"]
            consolidated_hits_n = len(exp["consolidated_hits"])
            est_bypassed = exp["estimated_lower_pairings_bypassed"]
            physical_qk_reads = exp["physical_qk_reads_total"]
            gained_ind = int(exp["gained_independent_path"])
            before_pred = "".join(s for s, v in zip(sentences, exp["before"]) if v > 0.5)
            # Only count initial-correct + causally verified new path if a verified higher relation
            # actually targets a sentence belonging to the gold answer!
            gold_rows = {idx for idx, s in enumerate(sentences) if s in gold}
            causal_on_gold, candidate_causal_only_on_gold = classify_gold_higher(
                exp["higher_relations"], gold_rows
            )
            truly_correct_initial_and_new = int(
                before_pred == gold and a_dir == gold and causal_on_gold
            )
            term = exp["termination"]

            stats = dict(
                n=1,
                assemble_exact=int(a_orig == gold),
                infer_exact=int(a_inf == gold),
                directed_exact=int(a_dir == gold),
                dir_vs_asm_fixed=int(a_orig != gold and a_dir == gold),
                dir_vs_asm_harmed=int(a_orig == gold and a_dir != gold),
                dir_vs_inf_fixed=int(a_inf != gold and a_dir == gold),
                dir_vs_inf_harmed=int(a_inf == gold and a_dir != gold),
                inf_vs_asm_fixed=int(a_orig != gold and a_inf == gold),
                inf_vs_asm_harmed=int(a_orig == gold and a_inf != gold),
                loss_before=loss_before,
                loss_infer=loss_inf,
                loss_directed=loss_dir,
                inf_checks=inf_checks,
                dir_checks=dir_checks,
                recall_checks=recall_checks,
                verif_checks=verif_checks,
                report_descent_checks=exp.get("report_descent_checks", 0),
                rounds=len(exp["rounds"]),
                proposed=proposed,
                evaluated=evaluated,
                physical_qk_reads=physical_qk_reads,
                verified_paths=verified_n,
                convergent_pairs=convergent_n,
                causal_independent_pairs=causal_n,
                candidate_causal_only_pairs=exp.get("candidate_causal_only_count", 0),
                candidate_causal_only_on_gold=candidate_causal_only_on_gold,
                material_only=material_only_n,
                independent_repro=gained_ind,
                higher_candidates=higher_cand_n,
                higher_verified=higher_verified_n,
                higher_reused=higher_reused,
                consolidated_hits=consolidated_hits_n,
                est_bypassed=est_bypassed,
                truly_correct_initial_gained_new=truly_correct_initial_and_new,
                unchanged_nonempty_new=int(exp["unchanged_nonempty_with_new_path"]),
                falsified_edges=exp["falsified_edges_count"],
                suspended_edges=exp["suspended_edges_count"],
                duplicate_edges=exp["duplicate_edges_count"],
                accepted_flips=exp["accepted_flips"],
                vetoed_flips=exp["vetoed_flips"],
                directed_atoms=exp["directed_atoms_added"],
            )
            buckets = [group, "all"]
            if group in ("review", "transfer", "swap"):
                buckets.append("held_out")
                buckets.append(f"held_out_seed_{seed}")
            for b in buckets:
                summaries[b].update(stats)
                term_counts[b][term] += 1

            row = [
                uid,
                group,
                title,
                q,
                sentence_ids(sentences, gold),
                sentence_ids(sentences, a_orig),
                sentence_ids(sentences, a_inf),
                sentence_ids(sentences, a_dir),
                len(exp["rounds"]),
                proposed,
                evaluated,
                physical_qk_reads,
                verified_n,
                convergent_n,
                causal_n,
                material_only_n,
                higher_cand_n,
                higher_verified_n,
                higher_reused,
                consolidated_hits_n,
                recall_checks,
                verif_checks,
                est_bypassed,
                gained_ind,
                truly_correct_initial_and_new,
                exp["falsified_edges_count"],
                exp["suspended_edges_count"],
                exp["accepted_flips"],
                exp["vetoed_flips"],
                inf_checks,
                dir_checks,
                term,
            ]
            rows.append(row)
            if len({a_orig, a_inf, a_dir}) > 1:
                changes.append(row)

    header = (
        "编号 组别 课文 问题 标准 原装配 联合重读 定向探索 轮数 提名 实查 物理QK读 "
        "严验路径 候选汇聚 因果独立 仅材料 高层候选 严验高层 高层复用 沉淀命中 召回检查 验证检查 "
        "估算省配对 独立复现 初答真对不变获新路 冲突边 挂起边 接受改判 拦截改判 联合配对数 定向实际总检查 停机原因"
    ).split()
    with (OUT / "questions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    with (OUT / "changes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(changes)

    out_summary = {
        "timing_ms": dict(timing),
        "groups": {k: dict(v) for k, v in summaries.items()},
        "terminations": {k: dict(v) for k, v in term_counts.items()},
    }
    (OUT / "summary.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(json.dumps(out_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    grade()
