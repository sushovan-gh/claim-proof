"""Tests for SilentSQL-AgentBench task suite, baselines, repair harness, and artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from claimproof.benchmark.baselines import evaluate_all_methods, evaluate_claimproof
from claimproof.benchmark.repair import run_certificate_guided_repair, run_unguided_retry_baseline
from claimproof.benchmark.tasks import build_benchmark_tasks, validate_task_suite


def test_benchmark_suite_size_and_balance() -> None:
    tasks = build_benchmark_tasks()
    assert len(tasks) >= 240
    traps = [t for t in tasks if t.is_trap]
    cleans = [t for t in tasks if not t.is_trap]
    assert len(traps) == 160
    assert len(cleans) == 80
    assert len({t.task_id for t in tasks}) == len(tasks)
    assert len({t.domain for t in tasks}) == 6
    assert {t.workflow_type for t in tasks} == {"single_sql", "multi_step_cte", "hybrid_dataframe_etl"}


def test_benchmark_suite_contracts_all_valid() -> None:
    report = validate_task_suite()
    assert report["valid"] is True, f"Validation errors: {report['validation_errors'][:5]}"
    assert report["total_tasks"] == 240
    assert report["trap_tasks"] == 160
    assert report["clean_tasks"] == 80


def test_benchmark_generation_and_execution_determinism() -> None:
    tasks_a = build_benchmark_tasks()
    tasks_b = build_benchmark_tasks()
    assert [t.task_id for t in tasks_a] == [t.task_id for t in tasks_b]
    assert [t.seed for t in tasks_a] == [t.seed for t in tasks_b]

    sample = [tasks_a[0], tasks_a[25], tasks_a[165]]
    for t in sample:
        sid = f"test_det_{t.task_id}"
        o1, c1 = evaluate_claimproof(t, "ClaimProofFull", config={}, session_id=sid)
        o2, c2 = evaluate_claimproof(t, "ClaimProofFull", config={}, session_id=sid)
        assert o1.certificate_hash == o2.certificate_hash
        assert c1.verdict == c2.verdict
        assert o1.candidate_value == o2.candidate_value
        assert o1.ground_truth_value == o2.ground_truth_value


def test_baselines_and_repair_on_representative_tasks() -> None:
    tasks = {t.task_id: t for t in build_benchmark_tasks()}

    # Positive trap task: ClaimProof catches and repairs it, ExecutionOnly misses it
    trap = tasks["jf_ecommerce_01"]
    res = evaluate_all_methods(trap)
    assert res["ExecutionOnly"].flagged is False
    assert res["ClaimProofFull"].flagged is True

    guided = run_certificate_guided_repair(trap)
    unguided = run_unguided_retry_baseline(trap)
    assert guided.initial_exact_match is False
    assert guided.repaired_exact_match is True
    assert guided.repaired_verdict == "VERIFIED"
    assert unguided.repaired_exact_match is False

    # Hybrid DataFrame ETL trap: StaticSQLAST misses it, ClaimProofFull catches & repairs it
    hyb = tasks["hyb_fintech_11"]
    hyb_res = evaluate_all_methods(hyb)
    assert hyb_res["StaticSQLAST"].flagged is False
    assert hyb_res["ClaimProofFull"].flagged is True
    hyb_rep = run_certificate_guided_repair(hyb)
    assert hyb_rep.repaired_exact_match is True

    # Clean control task: ClaimProofFull does not false-alarm
    clean = tasks["clean_preagg_join_ecommerce_01"]
    clean_res = evaluate_all_methods(clean)
    assert clean_res["ClaimProofFull"].flagged is False
    assert clean_res["ClaimProofFull"].verdict == "VERIFIED"


def test_exported_results_and_figures_present() -> None:
    root = Path(__file__).resolve().parent.parent
    summary_path = root / "benchmark" / "results" / "summary.json"
    csv_path = root / "benchmark" / "results" / "per_task_results.csv"
    assert summary_path.exists()
    assert csv_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_tasks"] == 240
    assert summary["methods"]["ClaimProofFull"]["silent_error_catch_rate"] >= 0.90
    assert summary["methods"]["ClaimProofFull"]["false_alarm_rate"] <= 0.05

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 240

    fig_dir = root / "paper" / "figures"
    for stem in (
        "fig1_baseline_comparison",
        "fig2_per_hazard_breakdown",
        "fig3_ablation_and_overhead",
    ):
        for ext in ("pdf", "png"):
            p = fig_dir / f"{stem}.{ext}"
            assert p.exists() and p.stat().st_size > 1000
