"""Detector 2: Silent NULL Attrition (NULL join keys, NOT IN with NULLs, !=/<> NULL drops, inner-join measure loss)."""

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


class NullAttritionDetector:
    """Detects silent row and measure loss caused by NULL semantics or inner joins."""

    name = "null_attrition"

    def detect(self, ctx: DetectorContext) -> list[HazardFinding]:
        findings: list[HazardFinding] = []
        row_thresh = float(ctx.config.get("null_attrition_row_threshold", 0.05))
        measure_thresh = float(ctx.config.get("null_attrition_measure_threshold", 0.05))

        # 1. Check JOINs for NULL join keys and INNER JOIN row/measure attrition
        for edge in ctx.analysis.joins:
            if not edge.left_keys or not edge.right_keys:
                continue
            left_ref = ctx.table_ref_sql(edge.left_table)
            right_ref = ctx.table_ref_sql(edge.right_table)
            try:
                left_rows = int(ctx.adapter.execute_scalar(f"SELECT COUNT(*) FROM {left_ref}") or 0)
            except Exception:
                continue
            if left_rows == 0:
                continue

            null_key_cond = " OR ".join(f"{k} IS NULL" for k in edge.left_keys)
            try:
                null_key_rows = int(
                    ctx.adapter.execute_scalar(
                        f"SELECT COUNT(*) FROM {left_ref} WHERE {null_key_cond}"
                    )
                    or 0
                )
            except Exception:
                null_key_rows = 0

            # Identify a representative measure column on left table
            left_meta = ctx.get_metadata(edge.left_table)
            measure_col = left_meta.measure_columns[0] if (left_meta and left_meta.measure_columns) else None
            if measure_col is None:
                for agg in ctx.analysis.aggregates:
                    if agg.func == "SUM" and agg.column and agg.column != "*":
                        measure_col = agg.column
                        break

            total_measure: float | None = None
            null_lost_measure: float | None = None
            null_lost_measure_frac: float = 0.0
            if measure_col:
                try:
                    total_measure = _safe_float(
                        ctx.adapter.execute_scalar(f"SELECT SUM({measure_col}) FROM {left_ref}")
                    )
                    null_lost_measure = _safe_float(
                        ctx.adapter.execute_scalar(
                            f"SELECT COALESCE(SUM({measure_col}), 0) FROM {left_ref} WHERE {null_key_cond}"
                        )
                    )
                    if total_measure and abs(total_measure) > 1e-12 and null_lost_measure is not None:
                        null_lost_measure_frac = abs(null_lost_measure) / abs(total_measure)
                except Exception:
                    pass

            if edge.join_type == "INNER":
                # Check total dropped rows (both NULL keys and unmatched keys)
                eq_clauses = " AND ".join(
                    f"l.{lk} = r.{rk}" for lk, rk in zip(edge.left_keys, edge.right_keys)
                )
                try:
                    matched_left_rows = int(
                        ctx.adapter.execute_scalar(
                            f"SELECT COUNT(*) FROM {left_ref} AS l "
                            f"WHERE EXISTS (SELECT 1 FROM {right_ref} AS r WHERE {eq_clauses})"
                        )
                        or 0
                    )
                except Exception:
                    matched_left_rows = left_rows

                dropped_rows = max(0, left_rows - matched_left_rows)
                dropped_row_frac = dropped_rows / left_rows if left_rows > 0 else 0.0

                dropped_measure: float | None = None
                dropped_measure_frac = 0.0
                if measure_col and total_measure and abs(total_measure) > 1e-12:
                    try:
                        matched_measure = _safe_float(
                            ctx.adapter.execute_scalar(
                                f"SELECT COALESCE(SUM(l.{measure_col}), 0) FROM {left_ref} AS l "
                                f"WHERE EXISTS (SELECT 1 FROM {right_ref} AS r WHERE {eq_clauses})"
                            )
                        )
                        if matched_measure is not None:
                            dropped_measure = round(total_measure - matched_measure, 6)
                            dropped_measure_frac = abs(dropped_measure) / abs(total_measure)
                    except Exception:
                        pass

                if (
                    null_key_rows > 0
                    or dropped_row_frac >= row_thresh
                    or dropped_measure_frac >= measure_thresh
                ):
                    try:
                        witness_rows = ctx.adapter.execute_rows(
                            f"SELECT l.* FROM {left_ref} AS l "
                            f"WHERE NOT EXISTS (SELECT 1 FROM {right_ref} AS r WHERE {eq_clauses}) "
                            f"LIMIT {ctx.max_witnesses()}"
                        )
                    except Exception:
                        witness_rows = []

                    sev = (
                        Severity.ERROR
                        if (
                            dropped_row_frac >= row_thresh
                            or dropped_measure_frac >= measure_thresh
                            or (null_key_rows > 0 and null_lost_measure_frac >= measure_thresh)
                        )
                        else Severity.WARN
                    )
                    metrics: dict[str, Any] = {
                        "left_table": edge.left_table,
                        "right_table": edge.right_table,
                        "left_rows": left_rows,
                        "null_key_rows": null_key_rows,
                        "dropped_rows": dropped_rows,
                        "dropped_row_fraction": round(dropped_row_frac, 4),
                    }
                    if measure_col:
                        metrics["measure_column"] = measure_col
                        metrics["total_measure"] = total_measure
                        metrics["dropped_measure"] = dropped_measure
                        metrics["dropped_measure_fraction"] = round(dropped_measure_frac, 4)

                    findings.append(
                        HazardFinding(
                            hazard_type=HazardType.NULL_ATTRITION,
                            severity=sev,
                            step_id=ctx.step_id,
                            message=(
                                f"INNER JOIN {edge.left_table} -> {edge.right_table} silently dropped "
                                f"{dropped_rows}/{left_rows} rows ({dropped_row_frac:.1%}, "
                                f"{null_key_rows} with NULL join keys)"
                                + (
                                    f" and {dropped_measure_frac:.1%} of {measure_col} mass."
                                    if measure_col and dropped_measure is not None
                                    else "."
                                )
                            ),
                            metrics=metrics,
                            witnesses=[
                                Witness(
                                    kind="dropped_join_rows",
                                    description=f"Sample rows from '{edge.left_table}' dropped by INNER JOIN.",
                                    sample_rows=witness_rows,
                                    delta=-dropped_measure if dropped_measure is not None else None,
                                )
                            ],
                        )
                    )
            elif edge.join_type == "LEFT" and null_key_rows > 0:
                null_frac = null_key_rows / left_rows
                if null_frac >= row_thresh or null_lost_measure_frac >= measure_thresh:
                    # Only WARN if the query actually projects or aggregates right-side columns;
                    # otherwise LEFT JOIN preserves 100% of left rows and left measures.
                    uses_right_col = False
                    for agg in ctx.analysis.aggregates:
                        if agg.table_ref in (edge.right_table, edge.right_alias):
                            uses_right_col = True
                            break
                    if not uses_right_col:
                        for _, refs in ctx.analysis.column_lineage.items():
                            for r in refs:
                                if r.startswith(f"{edge.right_table}.") or r.startswith(f"{edge.right_alias}."):
                                    uses_right_col = True
                                    break
                    if not uses_right_col:
                        continue
                    try:
                        witness_rows = ctx.adapter.execute_rows(
                            f"SELECT * FROM {left_ref} WHERE {null_key_cond} LIMIT {ctx.max_witnesses()}"
                        )
                    except Exception:
                        witness_rows = []
                    findings.append(
                        HazardFinding(
                            hazard_type=HazardType.NULL_ATTRITION,
                            severity=Severity.WARN,
                            step_id=ctx.step_id,
                            message=(
                                f"LEFT JOIN {edge.left_table} -> {edge.right_table} has "
                                f"{null_key_rows}/{left_rows} ({null_frac:.1%}) NULL join keys on left side, "
                                f"producing unmatched NULL right-side attributes."
                            ),
                            metrics={
                                "left_table": edge.left_table,
                                "right_table": edge.right_table,
                                "null_key_rows": null_key_rows,
                                "null_key_fraction": round(null_frac, 4),
                            },
                            witnesses=[
                                Witness(
                                    kind="null_key_rows",
                                    description=f"Sample rows in '{edge.left_table}' with NULL join key(s).",
                                    sample_rows=witness_rows,
                                )
                            ],
                        )
                    )

        # 2. Check NOT IN subqueries for NULL poisoning
        for pred in ctx.analysis.predicates:
            if pred.operator == "NOT IN" and pred.is_subquery and pred.subquery_sql:
                try:
                    subq_rows = ctx.adapter.execute_rows(
                        f"SELECT COUNT(*) AS total_cnt, "
                        f"SUM(CASE WHEN sub_col IS NULL THEN 1 ELSE 0 END) AS null_cnt "
                        f"FROM (SELECT * FROM ({pred.subquery_sql}) _s(sub_col)) _t"
                    )
                    null_cnt = int(subq_rows[0]["null_cnt"] or 0) if subq_rows else 0
                except Exception:
                    # Fallback if alias syntax differs
                    try:
                        df_sub = ctx.adapter.execute_df(pred.subquery_sql)
                        null_cnt = int(df_sub.iloc[:, 0].isna().sum()) if not df_sub.empty else 0
                    except Exception:
                        null_cnt = 0

                if null_cnt > 0:
                    findings.append(
                        HazardFinding(
                            hazard_type=HazardType.NULL_ATTRITION,
                            severity=Severity.ERROR,
                            step_id=ctx.step_id,
                            message=(
                                f"NOT IN subquery `{pred.expression_sql}` returns {null_cnt} NULL value(s), "
                                f"causing SQL three-valued logic to silently filter out ALL rows."
                            ),
                            metrics={
                                "operator": "NOT IN",
                                "subquery_null_count": null_cnt,
                                "predicate": pred.expression_sql,
                            },
                            witnesses=[
                                Witness(
                                    kind="not_in_null_poisoning",
                                    description="Subquery contains NULL, making NOT IN evaluate to UNKNOWN for every row.",
                                    sample_rows=[{"subquery_sql": pred.subquery_sql, "null_count": null_cnt}],
                                    query_sql=pred.subquery_sql,
                                )
                            ],
                        )
                    )

        # 3. Check != / <> predicates silently dropping NULLs
        sql_lower = ctx.analysis.normalized_sql.lower()
        for pred in ctx.analysis.predicates:
            if pred.clause == "WHERE" and pred.operator in ("!=", "<>") and pred.column:
                # Skip if the query explicitly handles NULLs on this column
                if f"{pred.column} is null" in sql_lower or f"coalesce({pred.column}" in sql_lower:
                    continue
                target_tbl = pred.table_ref
                if not target_tbl:
                    # Find which source table owns this column
                    for tname, prof in ctx.input_profiles.items():
                        if pred.column in prof.columns:
                            target_tbl = tname
                            break
                if not target_tbl:
                    continue

                tref = ctx.table_ref_sql(target_tbl)
                try:
                    total_rows = int(ctx.adapter.execute_scalar(f"SELECT COUNT(*) FROM {tref}") or 0)
                    null_rows = int(
                        ctx.adapter.execute_scalar(
                            f"SELECT COUNT(*) FROM {tref} WHERE {pred.column} IS NULL"
                        )
                        or 0
                    )
                except Exception:
                    continue

                if total_rows > 0 and null_rows > 0:
                    null_frac = null_rows / total_rows
                    try:
                        witness_rows = ctx.adapter.execute_rows(
                            f"SELECT * FROM {tref} WHERE {pred.column} IS NULL LIMIT {ctx.max_witnesses()}"
                        )
                    except Exception:
                        witness_rows = []
                    sev = Severity.ERROR if null_frac >= row_thresh else Severity.WARN
                    findings.append(
                        HazardFinding(
                            hazard_type=HazardType.NULL_ATTRITION,
                            severity=sev,
                            step_id=ctx.step_id,
                            message=(
                                f"Predicate `{pred.expression_sql}` silently drops {null_rows}/{total_rows} "
                                f"({null_frac:.1%}) rows in '{target_tbl}' where `{pred.column}` IS NULL."
                            ),
                            metrics={
                                "table": target_tbl,
                                "column": pred.column,
                                "null_rows_dropped": null_rows,
                                "total_rows": total_rows,
                                "dropped_fraction": round(null_frac, 4),
                            },
                            witnesses=[
                                Witness(
                                    kind="neq_null_drop",
                                    description=f"Sample rows in '{target_tbl}' silently excluded because `{pred.column}` IS NULL.",
                                    sample_rows=witness_rows,
                                )
                            ],
                        )
                    )

        return findings
