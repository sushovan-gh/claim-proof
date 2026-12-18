"""Silent semantic hazard detectors for ClaimProof."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

from claimproof.adapters import DatabaseAdapter
from claimproof.models import (
    HazardFinding,
    SQLAnalysis,
    TableMetadata,
    TableProfile,
)


@dataclass
class DetectorContext:
    """Runtime context passed to every hazard detector for a SQL step."""

    step_id: str
    sql: str
    analysis: SQLAnalysis
    adapter: DatabaseAdapter
    input_profiles: dict[str, TableProfile]
    metadata: dict[str, TableMetadata]
    result_df: pd.DataFrame | None = None
    join_cardinalities: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    def table_ref_sql(self, name: str) -> str:
        """Return a SQL FROM-clause reference for a base table, temp table, or CTE."""
        key = name.lower()
        if key in self.analysis.cte_sql_map:
            # Build a self-contained WITH prefix for all CTEs up to `key`
            cte_defs: list[str] = []
            for cname in self.analysis.ctes:
                cte_defs.append(f"{cname} AS ({self.analysis.cte_sql_map[cname]})")
                if cname == key:
                    break
            return f"(WITH {', '.join(cte_defs)} SELECT * FROM {key})"
        return key

    def get_metadata(self, table_name: str) -> TableMetadata | None:
        return self.metadata.get(table_name.lower())

    def get_profile(self, table_name: str) -> TableProfile | None:
        return self.input_profiles.get(table_name.lower())

    def max_witnesses(self) -> int:
        return int(self.config.get("max_witness_rows", 5))


class HazardDetector(Protocol):
    """Protocol implemented by all ClaimProof hazard detectors."""

    name: str

    def detect(self, ctx: DetectorContext) -> list[HazardFinding]: ...


def _run_ast_only_fallback(ctx: DetectorContext) -> list[HazardFinding]:
    """AST-only fallback when runtime profiling is disabled (for ablation studies)."""
    from claimproof.models import HazardType, Severity

    findings: list[HazardFinding] = []
    analysis = ctx.analysis

    # Static SCD2 heuristic: join to a table with 'scd2' in name without is_current / BETWEEN
    sql_lower = ctx.sql.lower()
    for j in analysis.joins:
        for tbl in (j.left_table, j.right_table):
            if "scd2" in tbl and "is_current" not in sql_lower and not j.has_temporal_predicate:
                findings.append(
                    HazardFinding(
                        hazard_type=HazardType.SCD2_LEAKAGE,
                        severity=Severity.ERROR,
                        step_id=ctx.step_id,
                        message=f"Static AST heuristic: join to '{tbl}' without visible SCD2 guard.",
                        metrics={"table": tbl},
                    )
                )

    # Static NOT IN / != heuristic
    for p in analysis.predicates:
        if p.operator == "NOT IN" and p.is_subquery:
            findings.append(
                HazardFinding(
                    hazard_type=HazardType.NULL_ATTRITION,
                    severity=Severity.ERROR,
                    step_id=ctx.step_id,
                    message="Static AST heuristic: NOT IN subquery may drop rows on NULLs.",
                    metrics={"column": p.column},
                )
            )
        elif p.operator in ("!=", "<>"):
            findings.append(
                HazardFinding(
                    hazard_type=HazardType.NULL_ATTRITION,
                    severity=Severity.WARN,
                    step_id=ctx.step_id,
                    message=f"Static AST heuristic: '{p.operator}' predicate may silently exclude NULLs.",
                    metrics={"column": p.column},
                )
            )

    # Static join + SUM without GROUP BY heuristic
    has_sum = any(a.func == "SUM" for a in analysis.aggregates)
    if has_sum and analysis.joins and not analysis.group_by_columns:
        findings.append(
            HazardFinding(
                hazard_type=HazardType.JOIN_FANOUT,
                severity=Severity.WARN,
                step_id=ctx.step_id,
                message="Static AST heuristic: SUM over multi-table join without runtime multiplicity check.",
                metrics={"tables": list(analysis.source_tables)},
            )
        )

    return findings


def run_all_detectors(ctx: DetectorContext) -> list[HazardFinding]:
    """Run all six deterministic silent semantic hazard detectors."""
    if ctx.config.get("disable_runtime_profiling"):
        return _run_ast_only_fallback(ctx)

    from claimproof.detectors.duplicate_keys import DuplicateKeysDetector
    from claimproof.detectors.filter_sensitivity import FilterSensitivityDetector
    from claimproof.detectors.grain_mismatch import GrainMismatchDetector
    from claimproof.detectors.join_fanout import JoinFanoutDetector
    from claimproof.detectors.null_attrition import NullAttritionDetector
    from claimproof.detectors.scd2_leakage import SCD2LeakageDetector

    detectors: list[HazardDetector] = [
        JoinFanoutDetector(),
        NullAttritionDetector(),
        SCD2LeakageDetector(),
        DuplicateKeysDetector(),
        GrainMismatchDetector(),
    ]
    if not ctx.config.get("disable_counterfactual"):
        detectors.append(FilterSensitivityDetector())

    findings: list[HazardFinding] = []
    for det in detectors:
        findings.extend(det.detect(ctx))
    return findings
