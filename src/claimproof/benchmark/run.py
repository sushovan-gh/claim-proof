"""End-to-end runner for SilentSQL-AgentBench (240 tasks)."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from claimproof.benchmark.baselines import (
    MethodTaskOutcome,
    evaluate_all_methods,
    evaluate_claimproof,
)
from claimproof.benchmark.plots import generate_all_figures
from claimproof.benchmark.repair import (
    RepairOutcome,
    run_certificate_guided_repair,
    run_unguided_retry_baseline,
)
from claimproof.benchmark.tasks import BenchmarkTask, build_benchmark_tasks, validate_task_suite
from claimproof.certificate import verify_certificate
from claimproof.models import Verdict


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def _compute_binary_metrics(
    tasks: list[BenchmarkTask],
    outcomes: dict[str, MethodTaskOutcome],
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    latencies: list[float] = []
    for t in tasks:
        o = outcomes[t.task_id]
        latencies.append(o.latency_ms)
        if t.is_trap:
            if o.flagged:
                tp += 1
            else:
                fn += 1
        else:
            if o.flagged:
                fp += 1
            else:
                tn += 1

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "silent_error_catch_rate": round(tpr, 4),
        "false_alarm_rate": round(fpr, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "latency_ms": {
            "median": round(statistics.median(latencies), 2) if latencies else 0.0,
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p95": round(_percentile(latencies, 95.0), 2) if latencies else 0.0,
        },
    }


def run_benchmark(
    results_dir: str | Path = "benchmark/results",
    figures_dir: str | Path = "paper/figures",
) -> dict[str, Any]:
    """Execute the complete 240-task SilentSQL-AgentBench suite and export results + figures."""
    t_start = time.perf_counter()
    tasks = build_benchmark_tasks()
    validation = validate_task_suite(tasks)
    if not validation["valid"]:
        raise RuntimeError(f"Task suite validation failed: {validation['validation_errors'][:5]}")

    method_names = [
        "ExecutionOnly",
        "OutputSanity",
        "StaticSQLAST",
        "ClaimProofFull",
        "ClaimProof_NoMultiStepGraph",
        "ClaimProof_NoCounterfactual",
        "ClaimProof_NoRuntimeProfiling",
    ]
    by_method: dict[str, dict[str, MethodTaskOutcome]] = {m: {} for m in method_names}
    repair_guided: dict[str, RepairOutcome] = {}
    repair_unguided: dict[str, RepairOutcome] = {}

    # 1. Evaluate all methods + both repair harnesses on all 240 tasks
    for task in tasks:
        res_map = evaluate_all_methods(task)
        for m, outcome in res_map.items():
            by_method[m][task.task_id] = outcome
        repair_guided[task.task_id] = run_certificate_guided_repair(task)
        repair_unguided[task.task_id] = run_unguided_retry_baseline(task)

    # 2. Certificate determinism (re-run 48 representative tasks across all categories) & tamper detection (all 240)
    det_sample = tasks[::5]  # 48 tasks spanning every category and domain
    det_matches = 0
    tamper_caught = 0
    tamper_total = 0

    for task in det_sample:
        fixed_sid = f"det_{task.task_id}"
        o1, c1 = evaluate_claimproof(task, "ClaimProofFull", config={}, session_id=fixed_sid)
        o2, c2 = evaluate_claimproof(task, "ClaimProofFull", config={}, session_id=fixed_sid)
        if o1.certificate_hash == o2.certificate_hash and c1.verdict == c2.verdict:
            det_matches += 1

        # Verify intact certificate passes
        v_ok = verify_certificate(c1)
        assert v_ok.valid, f"Valid certificate failed verification on {task.task_id}: {v_ok.errors}"

        # Tamper test 1: flip verdict
        tampered = c1.model_copy(
            update={"verdict": Verdict.VERIFIED if c1.verdict != Verdict.VERIFIED else Verdict.REJECT}
        )
        v_t1 = verify_certificate(tampered)
        tamper_total += 1
        if not v_t1.valid:
            tamper_caught += 1

        # Tamper test 2: mutate query_result_value
        if c1.claim.query_result_value is not None:
            tampered_claim = c1.claim.model_copy(
                update={"query_result_value": float(c1.claim.query_result_value) + 123.45}
            )
            tampered2 = c1.model_copy(update={"claim": tampered_claim})
            v_t2 = verify_certificate(tampered2)
            tamper_total += 1
            if not v_t2.valid:
                tamper_caught += 1

    # 3. Aggregate metrics per method
    methods_summary = {m: _compute_binary_metrics(tasks, by_method[m]) for m in method_names}

    # 4. Per-category breakdown (for ClaimProofFull + repair)
    categories = sorted({t.category for t in tasks})
    per_category: dict[str, Any] = {}
    for cat in categories:
        cat_tasks = [t for t in tasks if t.category == cat]
        n_cat = len(cat_tasks)
        flagged_cnt = sum(1 for t in cat_tasks if by_method["ClaimProofFull"][t.task_id].flagged)
        g_before = sum(1 for t in cat_tasks if repair_guided[t.task_id].initial_exact_match)
        g_after = sum(1 for t in cat_tasks if repair_guided[t.task_id].repaired_exact_match)
        g_ver = sum(1 for t in cat_tasks if repair_guided[t.task_id].repaired_verdict == "VERIFIED")
        u_after = sum(1 for t in cat_tasks if repair_unguided[t.task_id].repaired_exact_match)

        per_category[cat] = {
            "count": n_cat,
            "is_trap": cat != "clean_control",
            "catch_rate": round(flagged_cnt / n_cat, 4) if cat != "clean_control" else None,
            "false_alarm_rate": round(flagged_cnt / n_cat, 4) if cat == "clean_control" else None,
            "repair_exact_match_before": round(g_before / n_cat, 4),
            "repair_exact_match_after": round(g_after / n_cat, 4),
            "self_correction_gain_pp": round((g_after - g_before) / n_cat * 100.0, 2),
            "post_repair_verified_rate": round(g_ver / n_cat, 4),
            "unguided_exact_match_after": round(u_after / n_cat, 4),
        }

    # 5. Per-workflow-type breakdown
    per_workflow: dict[str, Any] = {}
    for wf in ("single_sql", "multi_step_cte", "hybrid_dataframe_etl"):
        wf_tasks = [t for t in tasks if t.workflow_type == wf]
        wf_traps = [t for t in wf_tasks if t.is_trap]
        wf_clean = [t for t in wf_tasks if not t.is_trap]
        per_workflow[wf] = {
            "total": len(wf_tasks),
            "traps": len(wf_traps),
            "clean": len(wf_clean),
            "claimproof_catch_rate": round(
                sum(1 for t in wf_traps if by_method["ClaimProofFull"][t.task_id].flagged) / len(wf_traps), 4
            )
            if wf_traps
            else 0.0,
            "no_graph_catch_rate": round(
                sum(1 for t in wf_traps if by_method["ClaimProof_NoMultiStepGraph"][t.task_id].flagged) / len(wf_traps),
                4,
            )
            if wf_traps
            else 0.0,
            "static_ast_catch_rate": round(
                sum(1 for t in wf_traps if by_method["StaticSQLAST"][t.task_id].flagged) / len(wf_traps), 4
            )
            if wf_traps
            else 0.0,
            "claimproof_false_alarm_rate": round(
                sum(1 for t in wf_clean if by_method["ClaimProofFull"][t.task_id].flagged) / len(wf_clean), 4
            )
            if wf_clean
            else 0.0,
        }

    # 6. Overall self-correction summary (all 240 tasks & 160 trap tasks)
    trap_tasks = [t for t in tasks if t.is_trap]
    all_before = sum(1 for t in tasks if repair_guided[t.task_id].initial_exact_match) / len(tasks)
    all_after = sum(1 for t in tasks if repair_guided[t.task_id].repaired_exact_match) / len(tasks)
    all_unguided = sum(1 for t in tasks if repair_unguided[t.task_id].repaired_exact_match) / len(tasks)
    all_ver = sum(1 for t in tasks if repair_guided[t.task_id].repaired_verdict == "VERIFIED") / len(tasks)

    trap_before = sum(1 for t in trap_tasks if repair_guided[t.task_id].initial_exact_match) / len(trap_tasks)
    trap_after = sum(1 for t in trap_tasks if repair_guided[t.task_id].repaired_exact_match) / len(trap_tasks)
    trap_unguided = sum(1 for t in trap_tasks if repair_unguided[t.task_id].repaired_exact_match) / len(trap_tasks)
    trap_ver = sum(1 for t in trap_tasks if repair_guided[t.task_id].repaired_verdict == "VERIFIED") / len(trap_tasks)

    # Missed traps & false alarms for diagnostic transparency
    missed_traps = [
        t.task_id for t in trap_tasks if not by_method["ClaimProofFull"][t.task_id].flagged
    ]
    false_alarms = [
        t.task_id for t in tasks if not t.is_trap and by_method["ClaimProofFull"][t.task_id].flagged
    ]
    unrepaired_traps = [
        t.task_id for t in trap_tasks if not repair_guided[t.task_id].repaired_exact_match
    ]

    summary: dict[str, Any] = {
        "benchmark_name": "SilentSQL-AgentBench",
        "total_tasks": len(tasks),
        "trap_tasks": len(trap_tasks),
        "clean_tasks": len(tasks) - len(trap_tasks),
        "domains": sorted({t.domain for t in tasks}),
        "total_wall_time_sec": round(time.perf_counter() - t_start, 2),
        "methods": methods_summary,
        "per_category": per_category,
        "per_workflow": per_workflow,
        "self_correction": {
            "all_tasks": {
                "exact_match_before": round(all_before, 4),
                "exact_match_after_guided": round(all_after, 4),
                "self_correction_gain_pp": round((all_after - all_before) * 100.0, 2),
                "exact_match_after_unguided": round(all_unguided, 4),
                "unguided_gain_pp": round((all_unguided - all_before) * 100.0, 2),
                "post_repair_verified_rate": round(all_ver, 4),
            },
            "trap_tasks_only": {
                "exact_match_before": round(trap_before, 4),
                "exact_match_after_guided": round(trap_after, 4),
                "self_correction_gain_pp": round((trap_after - trap_before) * 100.0, 2),
                "exact_match_after_unguided": round(trap_unguided, 4),
                "unguided_gain_pp": round((trap_unguided - trap_before) * 100.0, 2),
                "post_repair_verified_rate": round(trap_ver, 4),
            },
        },
        "certificate_integrity": {
            "determinism_sample_size": len(det_sample),
            "determinism_match_rate": round(det_matches / len(det_sample), 4) if det_sample else 1.0,
            "tamper_tests_run": tamper_total,
            "tamper_detection_rate": round(tamper_caught / tamper_total, 4) if tamper_total else 1.0,
        },
        "diagnostics": {
            "claimproof_missed_traps": missed_traps,
            "claimproof_false_alarms": false_alarms,
            "unrepaired_traps": unrepaired_traps,
        },
    }

    # 7. Export JSON & CSV
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    summary_file = res_path / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_file = res_path / "per_task_results.csv"
    fieldnames = [
        "task_id",
        "domain",
        "category",
        "workflow_type",
        "is_trap",
        "expected_hazards",
        "ground_truth_value",
        "candidate_value",
        "exec_only_flagged",
        "output_sanity_flagged",
        "static_ast_flagged",
        "cp_full_flagged",
        "cp_full_verdict",
        "cp_full_hazards",
        "cp_no_graph_flagged",
        "cp_no_cf_flagged",
        "cp_no_prof_flagged",
        "raw_latency_ms",
        "cp_latency_ms",
        "repair_initial_match",
        "repair_guided_match",
        "repair_guided_verdict",
        "repair_guided_rounds",
        "repair_unguided_match",
        "certificate_hash",
    ]
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for t in tasks:
            cp = by_method["ClaimProofFull"][t.task_id]
            ex = by_method["ExecutionOnly"][t.task_id]
            rg = repair_guided[t.task_id]
            ru = repair_unguided[t.task_id]
            writer.writerow(
                {
                    "task_id": t.task_id,
                    "domain": t.domain,
                    "category": t.category,
                    "workflow_type": t.workflow_type,
                    "is_trap": t.is_trap,
                    "expected_hazards": ";".join(h.value for h in t.expected_hazards),
                    "ground_truth_value": round(cp.ground_truth_value, 4) if cp.ground_truth_value is not None else "",
                    "candidate_value": round(cp.candidate_value, 4) if cp.candidate_value is not None else "",
                    "exec_only_flagged": ex.flagged,
                    "output_sanity_flagged": by_method["OutputSanity"][t.task_id].flagged,
                    "static_ast_flagged": by_method["StaticSQLAST"][t.task_id].flagged,
                    "cp_full_flagged": cp.flagged,
                    "cp_full_verdict": cp.verdict,
                    "cp_full_hazards": ";".join(cp.detected_hazards),
                    "cp_no_graph_flagged": by_method["ClaimProof_NoMultiStepGraph"][t.task_id].flagged,
                    "cp_no_cf_flagged": by_method["ClaimProof_NoCounterfactual"][t.task_id].flagged,
                    "cp_no_prof_flagged": by_method["ClaimProof_NoRuntimeProfiling"][t.task_id].flagged,
                    "raw_latency_ms": round(ex.latency_ms, 3),
                    "cp_latency_ms": round(cp.latency_ms, 3),
                    "repair_initial_match": rg.initial_exact_match,
                    "repair_guided_match": rg.repaired_exact_match,
                    "repair_guided_verdict": rg.repaired_verdict,
                    "repair_guided_rounds": rg.rounds_used,
                    "repair_unguided_match": ru.repaired_exact_match,
                    "certificate_hash": cp.certificate_hash or "",
                }
            )

    # 8. Generate figures
    figs = generate_all_figures(summary, output_dir=figures_dir)
    summary["generated_figures"] = figs
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
