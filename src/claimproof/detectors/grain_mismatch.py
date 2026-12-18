"""Detector 5: Grain Mismatch (joining different granularities and aggregating coarse-grain measures)."""

from __future__ import annotations

from typing import Any

from claimproof.detectors import DetectorContext
from claimproof.models import (
    HazardFinding,
    HazardType,
    Severity,
    Witness,
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class GrainMismatchDetector:
    """Detects N:1 fine-to-coarse joins that duplicate and aggregate coarse-grain measures."""

    name = "grain_mismatch"

    def detect(self, ctx: DetectorContext) -> list[HazardFinding]:
        findings: list[HazardFinding] = []
        if not ctx.analysis.joins or not ctx.analysis.aggregates:
            return findings

        for edge in ctx.analysis.joins:
            if not edge.left_keys or not edge.right_keys:
                continue

            left_ref = ctx.table_ref_sql(edge.left_table)
            right_ref = ctx.table_ref_sql(edge.right_table)
            left_prof = ctx.get_profile(edge.left_table)
            right_prof = ctx.get_profile(edge.right_table)
            if left_prof is None or right_prof is None:
                continue
            if left_prof.row_count == 0 or right_prof.row_count == 0:
                continue

            # Measure key multiplicities on both sides of the join
            lk_group = ", ".join(edge.left_keys)
            rk_group = ", ".join(edge.right_keys)
            lk_not_null = " AND ".join(f"{k} IS NOT NULL" for k in edge.left_keys)
            rk_not_null = " AND ".join(f"{k} IS NOT NULL" for k in edge.right_keys)

            try:
                max_left_mult = int(
                    ctx.adapter.execute_scalar(
                        f"SELECT COALESCE(MAX(cnt), 0) FROM ("
                        f"SELECT COUNT(*) AS cnt FROM {left_ref} WHERE {lk_not_null} GROUP BY {lk_group}"
                        f") _t"
                    )
                    or 0
                )
                max_right_mult = int(
                    ctx.adapter.execute_scalar(
                        f"SELECT COALESCE(MAX(cnt), 0) FROM ("
                        f"SELECT COUNT(*) AS cnt FROM {right_ref} WHERE {rk_not_null} GROUP BY {rk_group}"
                        f") _t"
                    )
                    or 0
                )
            except Exception:
                continue

            # Case A: Fine-grain LEFT (max_left_mult > 1) joined to Coarse-grain RIGHT (max_right_mult == 1)
            # and query SUMs or AVGs a column from RIGHT without DISTINCT.
            if max_left_mult > 1 and max_right_mult == 1:
                self._check_coarse_side_aggregation(
                    ctx=ctx,
                    fine_table=edge.left_table,
                    fine_alias=edge.left_alias,
                    fine_ref=left_ref,
                    fine_keys=edge.left_keys,
                    coarse_table=edge.right_table,
                    coarse_alias=edge.right_alias,
                    coarse_ref=right_ref,
                    coarse_keys=edge.right_keys,
                    coarse_prof=right_prof,
                    max_fine_mult=max_left_mult,
                    join_type=edge.join_type,
                    findings=findings,
                )

            # Case B: Coarse-grain LEFT (max_left_mult == 1) joined to Fine-grain RIGHT (max_right_mult > 1)
            # with explicit different grain_columns contracts and SUM/AVG on LEFT measure.
            # Skip if temporal range predicate in ON resolves 1:N SCD2 versions to 1:1 at runtime.
            left_meta = ctx.get_metadata(edge.left_table)
            right_meta = ctx.get_metadata(edge.right_table)
            if (
                max_right_mult > 1
                and max_left_mult == 1
                and not edge.has_temporal_predicate
                and left_meta
                and right_meta
                and left_meta.grain_columns
                and right_meta.grain_columns
                and set(left_meta.grain_columns) != set(right_meta.grain_columns)
            ):
                self._check_coarse_side_aggregation(
                    ctx=ctx,
                    fine_table=edge.right_table,
                    fine_alias=edge.right_alias,
                    fine_ref=right_ref,
                    fine_keys=edge.right_keys,
                    coarse_table=edge.left_table,
                    coarse_alias=edge.left_alias,
                    coarse_ref=left_ref,
                    coarse_keys=edge.left_keys,
                    coarse_prof=left_prof,
                    max_fine_mult=max_right_mult,
                    join_type=edge.join_type,
                    findings=findings,
                )

        return findings

    def _check_coarse_side_aggregation(
        self,
        ctx: DetectorContext,
        fine_table: str,
        fine_alias: str,
        fine_ref: str,
        fine_keys: list[str],
        coarse_table: str,
        coarse_alias: str,
        coarse_ref: str,
        coarse_keys: list[str],
        coarse_prof: Any,
        max_fine_mult: int,
        join_type: str,
        findings: list[HazardFinding],
    ) -> None:
        coarse_cols = set(coarse_prof.columns.keys())
        fine_prof = ctx.get_profile(fine_table)
        fine_cols = set(fine_prof.columns.keys()) if fine_prof else set()

        duplicated_aggs = []
        for agg in ctx.analysis.aggregates:
            if agg.distinct:
                continue
            if agg.func not in ("SUM", "AVG"):
                continue
            if not agg.column or agg.column == "*":
                continue
            if agg.table_ref in (coarse_table, coarse_alias):
                duplicated_aggs.append(agg)
            elif agg.table_ref is None and agg.column in coarse_cols and agg.column not in fine_cols:
                duplicated_aggs.append(agg)

        coarse_meta = ctx.get_metadata(coarse_table)
        coarse_measures = set(coarse_meta.measure_columns) if coarse_meta else set()
        projected_coarse_measures: list[str] = []
        if not duplicated_aggs and not ctx.analysis.group_by_columns and not ctx.analysis.has_distinct:
            for _, src_refs in ctx.analysis.column_lineage.items():
                for ref in src_refs:
                    parts = ref.split(".")
                    col_part = parts[-1]
                    tbl_part = parts[0] if len(parts) > 1 else ""
                    if col_part in coarse_measures and (
                        not tbl_part or tbl_part in (coarse_table, coarse_alias)
                    ):
                        if col_part not in projected_coarse_measures:
                            projected_coarse_measures.append(col_part)

        if not duplicated_aggs and not projected_coarse_measures:
            return

        # Compute concrete witness keys where fine_table has >1 rows matching a single coarse_table row
        eq_clauses = " AND ".join(
            f"f.{fk} = c.{ck}" for fk, ck in zip(fine_keys, coarse_keys)
        )
        ck_select = ", ".join(f"c.{ck}" for ck in coarse_keys)
        try:
            witness_rows = ctx.adapter.execute_rows(
                f"SELECT {ck_select}, COUNT(*) AS fine_rows_per_coarse_row "
                f"FROM {fine_ref} AS f INNER JOIN {coarse_ref} AS c ON {eq_clauses} "
                f"GROUP BY {ck_select} HAVING COUNT(*) > 1 "
                f"ORDER BY fine_rows_per_coarse_row DESC LIMIT {ctx.max_witnesses()}"
            )
        except Exception:
            witness_rows = []

        if not witness_rows:
            # No actual joined key was duplicated at runtime
            return

        witnesses: list[Witness] = [
            Witness(
                kind="grain_mismatch_key",
                description=(
                    f"Coarse-grain keys in '{coarse_table}' duplicated across multiple "
                    f"fine-grain rows in '{fine_table}' (max {max_fine_mult}x)."
                ),
                sample_rows=witness_rows,
            )
        ]

        # Compute exact inflation delta for first SUM aggregate on coarse table
        delta: float | None = None
        true_coarse_sum: float | None = None
        inflated_sum: float | None = None
        for agg in duplicated_aggs:
            if agg.func == "SUM" and agg.column:
                try:
                    true_coarse_sum = _safe_float(
                        ctx.adapter.execute_scalar(
                            f"SELECT SUM(c.{agg.column}) FROM {coarse_ref} AS c "
                            f"WHERE EXISTS (SELECT 1 FROM {fine_ref} AS f WHERE {eq_clauses})"
                        )
                    )
                    inflated_sum = _safe_float(
                        ctx.adapter.execute_scalar(
                            f"SELECT SUM(c.{agg.column}) FROM {fine_ref} AS f "
                            f"INNER JOIN {coarse_ref} AS c ON {eq_clauses}"
                        )
                    )
                    if (
                        true_coarse_sum is not None
                        and inflated_sum is not None
                        and abs(inflated_sum - true_coarse_sum) > 1e-9
                    ):
                        delta = round(inflated_sum - true_coarse_sum, 6)
                        witnesses.append(
                            Witness(
                                kind="coarse_measure_inflation",
                                description=(
                                    f"SUM({coarse_table}.{agg.column}) inflated from true coarse-grain "
                                    f"total {true_coarse_sum:.4f} to {inflated_sum:.4f} (delta = +{delta:.4f})."
                                ),
                                sample_rows=[
                                    {
                                        "column": agg.column,
                                        "true_coarse_sum": true_coarse_sum,
                                        "inflated_sum": inflated_sum,
                                        "delta": delta,
                                    }
                                ],
                                delta=delta,
                            )
                        )
                        break
                except Exception:
                    pass

        metrics: dict[str, Any] = {
            "fine_table": fine_table,
            "coarse_table": coarse_table,
            "join_keys": list(zip(fine_keys, coarse_keys)),
            "max_fine_rows_per_coarse_row": max_fine_mult,
            "affected_aggregates": [a.expression_sql for a in duplicated_aggs],
        }
        if delta is not None:
            metrics["true_coarse_sum"] = true_coarse_sum
            metrics["inflated_sum"] = inflated_sum
            metrics["inflation_delta"] = delta

        findings.append(
            HazardFinding(
                hazard_type=HazardType.GRAIN_MISMATCH,
                severity=Severity.ERROR,
                step_id=ctx.step_id,
                message=(
                    (
                        f"Grain mismatch: fine-grain '{fine_table}' joined to coarse-grain '{coarse_table}' "
                        f"(up to {max_fine_mult} fine rows per coarse row) and aggregated coarse measure(s): "
                        f"{', '.join(a.expression_sql for a in duplicated_aggs)} without prior roll-up or DISTINCT."
                        if duplicated_aggs
                        else f"Grain mismatch: fine-grain '{fine_table}' joined to coarse-grain '{coarse_table}' "
                        f"(up to {max_fine_mult} fine rows per coarse row) and projected coarse measure(s): "
                        f"{', '.join(projected_coarse_measures)} at fine grain without prior roll-up."
                    )
                ),
                metrics=metrics,
                witnesses=witnesses,
            )
        )
