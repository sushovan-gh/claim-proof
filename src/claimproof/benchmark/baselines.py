"""Baselines and ClaimProof ablations for SilentSQL-AgentBench."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp

from claimproof.benchmark.tasks import BenchmarkTask, execute_task_steps
from claimproof.models import HazardType, Verdict
from claimproof.runtime import ClaimProofSession


@dataclass
class MethodTaskOutcome:
    """Single-task evaluation outcome for one detector/baseline method."""

    method: str
    task_id: str
    flagged: bool
    verdict: str
    detected_hazards: list[str] = field(default_factory=list)
    candidate_value: float | None = None
    ground_truth_value: float | None = None
    latency_ms: float = 0.0
    certificate_hash: str | None = None


def _final_sql_of(task: BenchmarkTask) -> str:
    for step in reversed(task.candidate_steps):
        if step.kind == "sql" and step.sql:
            return step.sql
    return ""


def evaluate_execution_only(task: BenchmarkTask) -> MethodTaskOutcome:
    """Baseline 1: Flags only runtime SQL/execution exceptions."""
    sess = ClaimProofSession()
    try:
        task.setup(sess)
        gt = float(sess.adapter.execute_scalar(task.ground_truth_sql))
        t0 = time.perf_counter()
        flagged = False
        cand_val: float | None = None
        try:
            val, _ = execute_task_steps(sess, task.candidate_steps, run_detectors=False)
            cand_val = float(val) if val is not None else None
        except Exception:
            flagged = True
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return MethodTaskOutcome(
            method="ExecutionOnly",
            task_id=task.task_id,
            flagged=flagged,
            verdict="REJECT" if flagged else "VERIFIED",
            candidate_value=cand_val,
            ground_truth_value=gt,
            latency_ms=dt_ms,
        )
    finally:
        sess.close()


def evaluate_output_sanity(task: BenchmarkTask) -> MethodTaskOutcome:
    """Baseline 2: Checks output non-emptiness, non-NULL, finite, and > 0."""
    sess = ClaimProofSession()
    try:
        task.setup(sess)
        gt = float(sess.adapter.execute_scalar(task.ground_truth_sql))
        t0 = time.perf_counter()
        flagged = False
        cand_val: float | None = None
        try:
            val, _ = execute_task_steps(sess, task.candidate_steps, run_detectors=False)
            if val is None:
                flagged = True
            else:
                cand_val = float(val)
                if not math.isfinite(cand_val) or cand_val <= 0.0:
                    flagged = True
        except Exception:
            flagged = True
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return MethodTaskOutcome(
            method="OutputSanity",
            task_id=task.task_id,
            flagged=flagged,
            verdict="REJECT" if flagged else "VERIFIED",
            candidate_value=cand_val,
            ground_truth_value=gt,
            latency_ms=dt_ms,
        )
    finally:
        sess.close()


def evaluate_static_sql_ast(task: BenchmarkTask) -> MethodTaskOutcome:
    """Baseline 3: Static sqlglot AST linter on the final SQL string only (no runtime state)."""
    sql = _final_sql_of(task)
    t0 = time.perf_counter()
    detected: list[str] = []

    try:
        parsed = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return MethodTaskOutcome(
            method="StaticSQLAST",
            task_id=task.task_id,
            flagged=True,
            verdict="REJECT",
            detected_hazards=["PARSE_ERROR"],
            latency_ms=dt_ms,
        )

    sql_lower = sql.lower()

    # 1. NOT IN with subquery
    for not_node in parsed.find_all(exp.Not):
        if isinstance(not_node.this, exp.In) and isinstance(not_node.this.args.get("query"), exp.Subquery):
            detected.append(HazardType.NULL_ATTRITION.value)

    # 2. != / <> in WHERE
    if list(parsed.find_all(exp.NEQ)):
        detected.append(HazardType.NULL_ATTRITION.value)

    # 3. Case-sensitive LIKE or strict > / <
    if list(parsed.find_all(exp.Like)):
        detected.append(HazardType.FILTER_SENSITIVITY.value)
    for where_node in parsed.find_all(exp.Where):
        if list(where_node.find_all(exp.GT, exp.LT)):
            detected.append(HazardType.FILTER_SENSITIVITY.value)

    # 4. LIMIT inside a subquery
    for subq in parsed.find_all(exp.Subquery):
        if isinstance(subq.this, exp.Select) and subq.this.args.get("limit") is not None:
            detected.append(HazardType.FILTER_SENSITIVITY.value)

    # 5. SCD2 table name heuristic without is_current or BETWEEN
    joins = list(parsed.find_all(exp.Join))
    for j in joins:
        tname = j.this.name.lower() if isinstance(j.this, exp.Table) else ""
        if "scd2" in tname and "is_current" not in sql_lower and "between" not in sql_lower:
            detected.append(HazardType.SCD2_LEAKAGE.value)

    # 6. SUM over multi-table join without GROUP BY in outer query
    if isinstance(parsed, exp.Select):
        has_sum = any(isinstance(a, exp.Sum) for a in parsed.find_all(exp.Sum))
        outer_joins = list(parsed.args.get("joins") or [])
        has_group = parsed.args.get("group") is not None
        if has_sum and outer_joins and not has_group:
            # Static heuristic flags ungrouped SUM over joins (cannot check runtime multiplicity)
            detected.append(HazardType.JOIN_FANOUT.value)

    detected_unique = sorted(set(detected))
    flagged = len(detected_unique) > 0
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return MethodTaskOutcome(
        method="StaticSQLAST",
        task_id=task.task_id,
        flagged=flagged,
        verdict="REJECT" if flagged else "VERIFIED",
        detected_hazards=detected_unique,
        latency_ms=dt_ms,
    )


def evaluate_claimproof(
    task: BenchmarkTask,
    method_name: str = "ClaimProofFull",
    config: dict[str, Any] | None = None,
    session_id: str | None = None,
) -> tuple[MethodTaskOutcome, Any]:
    """Run ClaimProof (full or ablated) on a single task and return (outcome, certificate)."""
    sess = ClaimProofSession(config=config, session_id=session_id)
    try:
        task.setup(sess)
        gt = float(sess.adapter.execute_scalar(task.ground_truth_sql))
        t0 = time.perf_counter()
        val, step_id = execute_task_steps(sess, task.candidate_steps, run_detectors=True)
        cert = sess.issue_certificate(
            claim_description=task.claim_description,
            claimed_value=val,
            step_id=step_id,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        detected = sorted({h.hazard_type.value for h in cert.hazards})
        flagged = cert.verdict in (Verdict.REJECT, Verdict.WARN)
        outcome = MethodTaskOutcome(
            method=method_name,
            task_id=task.task_id,
            flagged=flagged,
            verdict=cert.verdict.value,
            detected_hazards=detected,
            candidate_value=float(val) if val is not None else None,
            ground_truth_value=gt,
            latency_ms=dt_ms,
            certificate_hash=cert.certificate_hash,
        )
        return outcome, cert
    finally:
        sess.close()


def evaluate_all_methods(task: BenchmarkTask) -> dict[str, MethodTaskOutcome]:
    """Evaluate all baselines and ClaimProof ablations on a single task."""
    results: dict[str, MethodTaskOutcome] = {}
    results["ExecutionOnly"] = evaluate_execution_only(task)
    results["OutputSanity"] = evaluate_output_sanity(task)
    results["StaticSQLAST"] = evaluate_static_sql_ast(task)
    results["ClaimProofFull"], _ = evaluate_claimproof(task, "ClaimProofFull", config={})
    results["ClaimProof_NoMultiStepGraph"], _ = evaluate_claimproof(
        task, "ClaimProof_NoMultiStepGraph", config={"disable_multi_step_graph": True}
    )
    results["ClaimProof_NoCounterfactual"], _ = evaluate_claimproof(
        task, "ClaimProof_NoCounterfactual", config={"disable_counterfactual": True}
    )
    results["ClaimProof_NoRuntimeProfiling"], _ = evaluate_claimproof(
        task, "ClaimProof_NoRuntimeProfiling", config={"disable_runtime_profiling": True}
    )
    return results
