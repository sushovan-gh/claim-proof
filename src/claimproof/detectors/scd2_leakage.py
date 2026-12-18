"""Detector 3: Slowly Changing Dimension Type-2 (SCD2) History Leakage."""

from __future__ import annotations

from typing import Any

from claimproof.detectors import DetectorContext
from claimproof.models import (
    HazardFinding,
    HazardType,
    Severity,
    Witness,
)

CURRENT_FLAG_COLS = {"is_current", "current_flag", "is_latest", "is_active_version"}
END_DATE_COLS = {"valid_to", "effective_to", "effective_end", "end_date", "valid_end", "eff_to"}
START_DATE_COLS = {"valid_from", "effective_from", "effective_start", "start_date", "valid_start", "eff_from"}


class SCD2LeakageDetector:
    """Detects queries or joins on SCD Type-2 tables missing current-record or point-in-time filters."""

    name = "scd2_leakage"

    def detect(self, ctx: DetectorContext) -> list[HazardFinding]:
        findings: list[HazardFinding] = []
        # Candidate tables referenced in this query (source tables + CTEs used as sources)
        referenced_tables = list(dict.fromkeys(ctx.analysis.source_tables))
        for edge in ctx.analysis.joins:
            if edge.left_table not in referenced_tables:
                referenced_tables.append(edge.left_table)
            if edge.right_table not in referenced_tables:
                referenced_tables.append(edge.right_table)

        sql_lower = ctx.analysis.normalized_sql.lower()
        has_window_dedup = any("row_number(" in w.lower() for w in ctx.analysis.window_functions)

        for tbl in referenced_tables:
            prof = ctx.get_profile(tbl)
            meta = ctx.get_metadata(tbl)
            if prof is None:
                continue

            scd2_cols = list(dict.fromkeys(
                (meta.scd2_columns if meta else []) + prof.scd2_detected_columns
            ))
            if not scd2_cols:
                continue

            # Check if query guards this SCD2 table with current-record filter or temporal range
            has_current_guard = self._has_current_filter(ctx, tbl, scd2_cols, sql_lower)
            has_temporal_guard = self._has_temporal_range_guard(ctx, tbl, scd2_cols, sql_lower)
            if has_current_guard or has_temporal_guard or has_window_dedup:
                continue

            # Runtime verification: confirm historical/multi-version rows actually exist
            tref = ctx.table_ref_sql(tbl)
            business_keys = self._pick_business_keys(ctx, tbl, prof, meta)

            historical_rows = 0
            multi_version_keys: list[dict[str, Any]] = []
            distinct_multi_keys = 0

            # Check multi-version keys if we know a business key
            if business_keys:
                bk_list = ", ".join(business_keys)
                bk_not_null = " AND ".join(f"{k} IS NOT NULL" for k in business_keys)
                try:
                    distinct_multi_keys = int(
                        ctx.adapter.execute_scalar(
                            f"SELECT COUNT(*) FROM ("
                            f"SELECT {bk_list} FROM {tref} WHERE {bk_not_null} "
                            f"GROUP BY {bk_list} HAVING COUNT(*) > 1"
                            f") _t"
                        )
                        or 0
                    )
                    if distinct_multi_keys > 0:
                        multi_version_keys = ctx.adapter.execute_rows(
                            f"SELECT {bk_list}, COUNT(*) AS version_count "
                            f"FROM {tref} WHERE {bk_not_null} "
                            f"GROUP BY {bk_list} HAVING COUNT(*) > 1 "
                            f"ORDER BY version_count DESC LIMIT {ctx.max_witnesses()}"
                        )
                except Exception:
                    pass

            # Also count explicitly expired rows (is_current = FALSE or end_date IS NOT NULL)
            flag_col = next((c for c in scd2_cols if c in CURRENT_FLAG_COLS), None)
            end_col = next((c for c in scd2_cols if c in END_DATE_COLS), None)
            if flag_col:
                try:
                    historical_rows = int(
                        ctx.adapter.execute_scalar(
                            f"SELECT COUNT(*) FROM {tref} WHERE {flag_col} = FALSE"
                        )
                        or 0
                    )
                except Exception:
                    pass
            elif end_col:
                try:
                    historical_rows = int(
                        ctx.adapter.execute_scalar(
                            f"SELECT COUNT(*) FROM {tref} WHERE {end_col} IS NOT NULL"
                        )
                        or 0
                    )
                except Exception:
                    pass

            if distinct_multi_keys == 0 and historical_rows == 0:
                continue

            witnesses: list[Witness] = []
            if multi_version_keys:
                witnesses.append(
                    Witness(
                        kind="scd2_duplicate_key",
                        description=(
                            f"Business keys in '{tbl}' with multiple SCD2 versions "
                            f"({distinct_multi_keys} key(s) have >1 version)."
                        ),
                        sample_rows=multi_version_keys,
                    )
                )
            elif historical_rows > 0:
                cond = f"{flag_col} = FALSE" if flag_col else f"{end_col} IS NOT NULL"
                try:
                    sample_hist = ctx.adapter.execute_rows(
                        f"SELECT * FROM {tref} WHERE {cond} LIMIT {ctx.max_witnesses()}"
                    )
                except Exception:
                    sample_hist = []
                witnesses.append(
                    Witness(
                        kind="scd2_historical_rows",
                        description=f"Expired historical rows in '{tbl}' leaked into query.",
                        sample_rows=sample_hist,
                    )
                )

            findings.append(
                HazardFinding(
                    hazard_type=HazardType.SCD2_LEAKAGE,
                    severity=Severity.ERROR,
                    step_id=ctx.step_id,
                    message=(
                        f"SCD Type-2 history leakage on '{tbl}' (temporal columns: {scd2_cols}): "
                        f"queried without a current-record filter or point-in-time range predicate. "
                        f"Detected {distinct_multi_keys} multi-version business key(s) and "
                        f"{historical_rows} historical row(s)."
                    ),
                    metrics={
                        "table": tbl,
                        "scd2_columns": scd2_cols,
                        "business_keys": business_keys,
                        "multi_version_key_count": distinct_multi_keys,
                        "historical_row_count": historical_rows,
                        "total_rows": prof.row_count,
                    },
                    witnesses=witnesses,
                )
            )

        return findings

    def _pick_business_keys(self, ctx: DetectorContext, tbl: str, prof: Any, meta: Any) -> list[str]:
        # Prefer join keys used on this table
        for edge in ctx.analysis.joins:
            if edge.right_table == tbl and edge.right_keys:
                return list(edge.right_keys)
            if edge.left_table == tbl and edge.left_keys:
                return list(edge.left_keys)
        if meta and meta.grain_columns:
            return list(meta.grain_columns)
        if meta and meta.primary_key:
            # Exclude SCD2 columns from PK to get business key
            bks = [c for c in meta.primary_key if c not in (meta.scd2_columns or [])]
            if bks:
                return bks
        return list(prof.inferred_business_keys)

    def _has_current_filter(
        self, ctx: DetectorContext, tbl: str, scd2_cols: list[str], sql_lower: str
    ) -> bool:
        for pred in ctx.analysis.predicates:
            if pred.table_ref and pred.table_ref != tbl:
                continue
            col = pred.column or ""
            if col in CURRENT_FLAG_COLS and pred.operator in ("=", "IS"):
                if pred.literal_value in (True, 1, "1", "true", "TRUE", "Y", "y"):
                    return True
            if col in END_DATE_COLS and pred.operator == "IS NULL":
                return True
            if col in END_DATE_COLS and pred.operator in (">", ">="):
                return True
        # Also catch `WHERE is_current` boolean shorthand
        for c in scd2_cols:
            if c in CURRENT_FLAG_COLS and (
                f"{c} = true" in sql_lower
                or f"{c} is true" in sql_lower
                or f"{c} = 1" in sql_lower
                or f"where {c}" in sql_lower
                or f"and {c}" in sql_lower
            ):
                return True
        return False

    def _has_temporal_range_guard(
        self, ctx: DetectorContext, tbl: str, scd2_cols: list[str], sql_lower: str
    ) -> bool:
        # Check join edges involving this table
        for edge in ctx.analysis.joins:
            if tbl in (edge.left_table, edge.right_table) and edge.has_temporal_predicate:
                return True
        # Check WHERE BETWEEN or >= start AND <= end
        has_start = any(c in sql_lower for c in scd2_cols if c in START_DATE_COLS)
        has_end = any(c in sql_lower for c in scd2_cols if c in END_DATE_COLS)
        if has_start and has_end:
            has_between = any(p.operator == "BETWEEN" for p in ctx.analysis.predicates)
            has_ge = any(p.operator in (">=", ">") for p in ctx.analysis.predicates)
            has_le = any(p.operator in ("<=", "<") for p in ctx.analysis.predicates)
            if has_between or (has_ge and has_le):
                return True
        return False
