"""Detector 1: Join Fan-Out and Silent Measure Inflation."""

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


class JoinFanoutDetector:
    """Detects 1:N and M:N join fan-out that silently inflates rows or aggregates."""

    name = "join_fanout"

    def detect(self, ctx: DetectorContext) -> list[HazardFinding]:
        findings: list[HazardFinding] = []
        if not ctx.analysis.joins:
            return findings

        for idx, edge in enumerate(ctx.analysis.joins):
            left_ref = ctx.table_ref_sql(edge.left_table)
            right_ref = ctx.table_ref_sql(edge.right_table)

            try:
                left_rows = int(ctx.adapter.execute_scalar(f"SELECT COUNT(*) FROM {left_ref}") or 0)
                right_rows = int(ctx.adapter.execute_scalar(f"SELECT COUNT(*) FROM {right_ref}") or 0)
            except Exception:
                continue

            if left_rows == 0 or right_rows == 0:
                continue

            # Build join condition for runtime cardinality probe
            if edge.join_type == "CROSS":
                post_join_rows = left_rows * right_rows
                max_right_mult = right_rows
                max_left_mult = left_rows
                fanout_keys: list[dict[str, Any]] = []
            elif edge.left_keys and edge.right_keys:
                eq_clauses = " AND ".join(
                    f"l.{lk} = r.{rk}" for lk, rk in zip(edge.left_keys, edge.right_keys)
                )
                join_kw = "LEFT JOIN" if edge.join_type == "LEFT" else "INNER JOIN"
                probe_sql = (
                    f"SELECT COUNT(*) FROM {left_ref} AS l "
                    f"{join_kw} {right_ref} AS r ON {eq_clauses}"
                )
                try:
                    post_join_rows = int(ctx.adapter.execute_scalar(probe_sql) or 0)
                except Exception:
                    continue

                rk_group = ", ".join(edge.right_keys)
                lk_group = ", ".join(edge.left_keys)
                rk_not_null = " AND ".join(f"{k} IS NOT NULL" for k in edge.right_keys)
                lk_not_null = " AND ".join(f"{k} IS NOT NULL" for k in edge.left_keys)
                try:
                    max_right_mult = int(
                        ctx.adapter.execute_scalar(
                            f"SELECT COALESCE(MAX(cnt), 0) FROM ("
                            f"SELECT COUNT(*) AS cnt FROM {right_ref} WHERE {rk_not_null} GROUP BY {rk_group}"
                            f") t"
                        )
                        or 0
                    )
                    max_left_mult = int(
                        ctx.adapter.execute_scalar(
                            f"SELECT COALESCE(MAX(cnt), 0) FROM ("
                            f"SELECT COUNT(*) AS cnt FROM {left_ref} WHERE {lk_not_null} GROUP BY {lk_group}"
                            f") t"
                        )
                        or 0
                    )
                except Exception:
                    max_right_mult = 1
                    max_left_mult = 1

                witness_sql = (
                    f"SELECT {', '.join(f'r.{k}' for k in edge.right_keys)}, COUNT(*) AS right_multiplicity "
                    f"FROM {right_ref} AS r "
                    f"WHERE {' AND '.join(f'r.{k} IS NOT NULL' for k in edge.right_keys)} "
                    f"GROUP BY {', '.join(f'r.{k}' for k in edge.right_keys)} "
                    f"HAVING COUNT(*) > 1 "
                    f"ORDER BY right_multiplicity DESC "
                    f"LIMIT {ctx.max_witnesses()}"
                )
                try:
                    fanout_keys = ctx.adapter.execute_rows(witness_sql)
                except Exception:
                    fanout_keys = []
            else:
                continue

            fanout_ratio = round(post_join_rows / left_rows, 4) if left_rows > 0 else 1.0
            ctx.join_cardinalities.append(
                {
                    "join_index": idx,
                    "left_table": edge.left_table,
                    "right_table": edge.right_table,
                    "join_type": edge.join_type,
                    "left_rows": left_rows,
                    "right_rows": right_rows,
                    "post_join_rows": post_join_rows,
                    "fanout_ratio": fanout_ratio,
                    "max_left_multiplicity": max_left_mult,
                    "max_right_multiplicity": max_right_mult,
                }
            )

            if post_join_rows <= left_rows or max_right_mult <= 1:
                continue

            # If an SCD2 current-record filter in WHERE resolves 1:N SCD2 versions to <=1 row per left row,
            # measure actual post-join count WITH that current-record filter!
            right_prof = ctx.get_profile(edge.right_table)
            right_meta = ctx.get_metadata(edge.right_table)
            is_scd2_right = bool(
                (right_prof and right_prof.scd2_detected_columns)
                or (right_meta and right_meta.scd2_columns)
            )
            if is_scd2_right:
                sql_low = ctx.sql.lower()
                for flag_col in ("is_current", "current_flag", "is_latest", "is_active_version"):
                    if flag_col in sql_low and (
                        right_prof is not None and flag_col in right_prof.columns
                    ):
                        try:
                            join_kw = "LEFT JOIN" if edge.join_type == "LEFT" else "INNER JOIN"
                            on_expr = edge.condition_sql or " AND ".join(
                                f"{edge.left_alias}.{lk} = {edge.right_alias}.{rk}"
                                for lk, rk in zip(edge.left_keys, edge.right_keys)
                            )
                            curr_sql = (
                                f"SELECT COUNT(*) FROM {left_ref} AS {edge.left_alias} "
                                f"{join_kw} (SELECT * FROM {right_ref} WHERE {flag_col} = TRUE) AS {edge.right_alias} "
                                f"ON {on_expr}"
                            )
                            actual_post = int(ctx.adapter.execute_scalar(curr_sql) or 0)
                            if actual_post <= left_rows:
                                ctx.join_cardinalities[-1]["post_join_rows"] = actual_post
                                ctx.join_cardinalities[-1]["fanout_ratio"] = round(actual_post / left_rows, 4)
                                post_join_rows = actual_post
                                break
                        except Exception:
                            pass
                if post_join_rows <= left_rows:
                    continue

            # If temporal predicate in ON resolves 1:N SCD2 versions to <=1 row per left row,
            # check actual post-join count WITH the full ON condition!
            if edge.condition_sql and edge.has_temporal_predicate:
                try:
                    join_kw = "LEFT JOIN" if edge.join_type == "LEFT" else "INNER JOIN"
                    full_cond_sql = (
                        f"SELECT COUNT(*) FROM {left_ref} AS {edge.left_alias} "
                        f"{join_kw} {right_ref} AS {edge.right_alias} ON {edge.condition_sql}"
                    )
                    actual_post = int(ctx.adapter.execute_scalar(full_cond_sql) or 0)
                    if actual_post <= left_rows:
                        # Temporal range predicate prevented fan-out
                        ctx.join_cardinalities[-1]["post_join_rows"] = actual_post
                        ctx.join_cardinalities[-1]["fanout_ratio"] = round(actual_post / left_rows, 4)
                        continue
                    post_join_rows = actual_post
                    fanout_ratio = round(post_join_rows / left_rows, 4)
                except Exception:
                    pass

            # Determine whether left table has measures and whether aggregates inflate them
            left_meta = ctx.get_metadata(edge.left_table)
            left_measures = set(left_meta.measure_columns) if left_meta else set()
            left_profile = ctx.get_profile(edge.left_table)
            left_cols = set(left_profile.columns.keys()) if left_profile else set()

            inflating_aggs = []
            for agg in ctx.analysis.aggregates:
                if agg.distinct:
                    continue
                if agg.func in ("SUM", "AVG", "COUNT"):
                    if agg.func == "COUNT" and agg.column == "*":
                        inflating_aggs.append(agg)
                    elif agg.table_ref in (edge.left_table, edge.left_alias):
                        inflating_aggs.append(agg)
                    elif agg.table_ref is None and agg.column and (
                        agg.column in left_measures or agg.column in left_cols
                    ):
                        inflating_aggs.append(agg)

            # Check if left measure columns are projected in an unaggregated query
            projected_left_measures: list[str] = []
            if left_measures:
                for out_col, src_refs in ctx.analysis.column_lineage.items():
                    for ref in src_refs:
                        parts = ref.split(".")
                        col_part = parts[-1]
                        tbl_part = parts[0] if len(parts) > 1 else ""
                        if col_part in left_measures and (
                            not tbl_part or tbl_part in (edge.left_table, edge.left_alias)
                        ):
                            projected_left_measures.append(col_part)

            is_many_to_many = max_left_mult > 1 and max_right_mult > 1

            witnesses: list[Witness] = []
            if fanout_keys:
                witnesses.append(
                    Witness(
                        kind="fanout_key",
                        description=(
                            f"Top keys in '{edge.right_table}' causing row multiplication "
                            f"(max right multiplicity = {max_right_mult}x)."
                        ),
                        sample_rows=fanout_keys,
                    )
                )

            # Compute exact measure inflation delta if a left measure is SUMmed
            measure_delta: float | None = None
            for agg in inflating_aggs:
                if agg.func == "SUM" and agg.column and agg.column != "*" and edge.left_keys:
                    try:
                        true_sum = _safe_float(
                            ctx.adapter.execute_scalar(
                                f"SELECT SUM({agg.column}) FROM {left_ref}"
                            )
                        )
                        eq_clauses = " AND ".join(
                            f"l.{lk} = r.{rk}" for lk, rk in zip(edge.left_keys, edge.right_keys)
                        )
                        join_kw = "LEFT JOIN" if edge.join_type == "LEFT" else "INNER JOIN"
                        fanned_sum = _safe_float(
                            ctx.adapter.execute_scalar(
                                f"SELECT SUM(l.{agg.column}) FROM {left_ref} AS l "
                                f"{join_kw} {right_ref} AS r ON {eq_clauses}"
                            )
                        )
                        if true_sum is not None and fanned_sum is not None and abs(fanned_sum - true_sum) > 1e-9:
                            measure_delta = round(fanned_sum - true_sum, 6)
                            witnesses.append(
                                Witness(
                                    kind="measure_inflation",
                                    description=(
                                        f"SUM({edge.left_table}.{agg.column}) inflated from "
                                        f"{true_sum:.4f} to {fanned_sum:.4f} (delta = +{measure_delta:.4f})."
                                    ),
                                    sample_rows=[
                                        {
                                            "column": agg.column,
                                            "true_sum": true_sum,
                                            "fanned_sum": fanned_sum,
                                            "delta": measure_delta,
                                        }
                                    ],
                                    delta=measure_delta,
                                )
                            )
                            break
                    except Exception:
                        pass

            metrics: dict[str, Any] = {
                "left_table": edge.left_table,
                "right_table": edge.right_table,
                "join_type": edge.join_type,
                "left_rows": left_rows,
                "right_rows": right_rows,
                "post_join_rows": post_join_rows,
                "fanout_ratio": fanout_ratio,
                "max_left_multiplicity": max_left_mult,
                "max_right_multiplicity": max_right_mult,
                "is_many_to_many": is_many_to_many,
                "inflating_aggregates": [a.expression_sql for a in inflating_aggs],
            }
            if measure_delta is not None:
                metrics["measure_inflation_delta"] = measure_delta

            if inflating_aggs:
                findings.append(
                    HazardFinding(
                        hazard_type=HazardType.JOIN_FANOUT,
                        severity=Severity.ERROR,
                        step_id=ctx.step_id,
                        message=(
                            f"Join fan-out on {edge.left_table} {edge.join_type} JOIN {edge.right_table} "
                            f"multiplied rows from {left_rows} to {post_join_rows} ({fanout_ratio}x) "
                            f"under aggregate(s): {', '.join(a.expression_sql for a in inflating_aggs)}."
                        ),
                        metrics=metrics,
                        witnesses=witnesses,
                    )
                )
            elif is_many_to_many or projected_left_measures:
                reason = (
                    "many-to-many join expansion"
                    if is_many_to_many
                    else f"projected left measure column(s) {sorted(set(projected_left_measures))} duplicated across 1:N join"
                )
                findings.append(
                    HazardFinding(
                        hazard_type=HazardType.JOIN_FANOUT,
                        severity=Severity.WARN,
                        step_id=ctx.step_id,
                        message=(
                            f"Join fan-out ({reason}) on {edge.left_table} {edge.join_type} JOIN "
                            f"{edge.right_table}: rows expanded from {left_rows} to {post_join_rows} ({fanout_ratio}x)."
                        ),
                        metrics=metrics,
                        witnesses=witnesses,
                    )
                )
            # Clean intentional 1:N detail expansion (unique left key, no left measures projected, no inflation aggregates)
            # produces no false alarm.

        return findings
