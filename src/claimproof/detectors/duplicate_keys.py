"""Detector 4: Duplicate Keys where Uniqueness is Assumed."""

from __future__ import annotations

from typing import Any

from claimproof.detectors import DetectorContext
from claimproof.models import (
    HazardFinding,
    HazardType,
    Severity,
    Witness,
)


def _singular_stem(table_name: str) -> str:
    base = table_name.split(".")[-1].lower()
    for prefix in ("dim_", "fact_", "fct_", "stg_", "raw_", "lkp_", "ref_", "lookup_"):
        if base.startswith(prefix):
            base = base[len(prefix) :]
            break
    if base.endswith("ies") and len(base) > 3:
        return base[:-3] + "y"
    if base.endswith("s") and not base.endswith("ss") and len(base) > 2:
        return base[:-1]
    return base


class DuplicateKeysDetector:
    """Detects non-unique primary, entity, or lookup join keys at runtime."""

    name = "duplicate_keys"

    def detect(self, ctx: DetectorContext) -> list[HazardFinding]:
        findings: list[HazardFinding] = []
        checked: set[tuple[str, tuple[str, ...]]] = set()

        has_window_dedup = any("row_number(" in w.lower() for w in ctx.analysis.window_functions)
        # If the query explicitly deduplicates via ROW_NUMBER() or SELECT DISTINCT on single table,
        # don't flag raw source duplicates unless it's a join key.
        is_dedup_query = (
            has_window_dedup
            or ctx.analysis.has_distinct
            or "DISTINCT ON" in ctx.sql.upper()
            or "QUALIFY ROW_NUMBER" in ctx.sql.upper()
        )

        # 1. Check declared primary keys & entity keys on all referenced source tables
        referenced = list(dict.fromkeys(ctx.analysis.source_tables))
        for tbl in referenced:
            prof = ctx.get_profile(tbl)
            meta = ctx.get_metadata(tbl)
            if prof is None or prof.row_count == 0:
                continue
            # Skip SCD2 tables (handled by SCD2LeakageDetector)
            if prof.scd2_detected_columns or (meta and meta.scd2_columns):
                continue

            key_cols: list[str] = []
            key_reason = ""
            if meta and meta.primary_key and not meta.is_inferred:
                key_cols = list(meta.primary_key)
                key_reason = "declared primary key"
            elif not is_dedup_query:
                # Check if table has a canonical entity ID column matching its own name (e.g. order_id in orders)
                stem = _singular_stem(tbl)
                candidates = [f"{stem}_id", "id"]
                for cand in candidates:
                    if cand in prof.columns:
                        key_cols = [cand]
                        key_reason = "entity primary key"
                        break

            if key_cols and not is_dedup_query:
                # If the query groups by the exact key_cols, it may be aggregating/deduping intentionally
                if set(key_cols).issubset(set(ctx.analysis.group_by_columns)) and not ctx.analysis.joins:
                    continue
                self._check_key_uniqueness(
                    ctx, tbl, key_cols, key_reason, checked, findings
                )

        # 2. Check right-side join keys on lookup/dimension tables
        for edge in ctx.analysis.joins:
            if not edge.right_keys:
                continue
            rtbl = edge.right_table
            rprof = ctx.get_profile(rtbl)
            rmeta = ctx.get_metadata(rtbl)
            if rprof is None or rprof.row_count == 0:
                continue
            # Skip SCD2 tables (handled by SCD2LeakageDetector)
            if rprof.scd2_detected_columns or (rmeta and rmeta.scd2_columns):
                continue

            is_lookup = False
            if rmeta and rmeta.primary_key and set(edge.right_keys) == set(rmeta.primary_key):
                is_lookup = True
            elif any(rtbl.startswith(p) for p in ("dim_", "lookup_", "lkp_", "ref_")):
                is_lookup = True
            else:
                # If right_keys matches right table's entity ID (e.g. customer_id in customers)
                stem = _singular_stem(rtbl)
                id_cols = [c for c in rprof.columns if c == "id" or c.endswith("_id")]
                if set(edge.right_keys) == {f"{stem}_id"} or (
                    len(id_cols) == 1 and set(edge.right_keys) == set(id_cols)
                ):
                    is_lookup = True

            if is_lookup and not is_dedup_query:
                self._check_key_uniqueness(
                    ctx, rtbl, list(edge.right_keys), "lookup/dimension join key", checked, findings
                )

        return findings

    def _check_key_uniqueness(
        self,
        ctx: DetectorContext,
        tbl: str,
        key_cols: list[str],
        reason: str,
        checked: set[tuple[str, tuple[str, ...]]],
        findings: list[HazardFinding],
    ) -> None:
        sig = (tbl.lower(), tuple(sorted(key_cols)))
        if sig in checked:
            return
        checked.add(sig)

        tref = ctx.table_ref_sql(tbl)
        k_list = ", ".join(key_cols)
        k_not_null = " AND ".join(f"{k} IS NOT NULL" for k in key_cols)

        try:
            total_non_null = int(
                ctx.adapter.execute_scalar(
                    f"SELECT COUNT(*) FROM {tref} WHERE {k_not_null}"
                )
                or 0
            )
            if total_non_null == 0:
                return
            distinct_keys = int(
                ctx.adapter.execute_scalar(
                    f"SELECT COUNT(*) FROM (SELECT DISTINCT {k_list} FROM {tref} WHERE {k_not_null}) _t"
                )
                or 0
            )
        except Exception:
            return

        if distinct_keys >= total_non_null:
            return

        dup_row_excess = total_non_null - distinct_keys
        dup_rate = dup_row_excess / total_non_null

        try:
            dup_key_count = int(
                ctx.adapter.execute_scalar(
                    f"SELECT COUNT(*) FROM ("
                    f"SELECT {k_list} FROM {tref} WHERE {k_not_null} "
                    f"GROUP BY {k_list} HAVING COUNT(*) > 1"
                    f") _t"
                )
                or 0
            )
            witness_rows = ctx.adapter.execute_rows(
                f"SELECT {k_list}, COUNT(*) AS duplicate_count "
                f"FROM {tref} WHERE {k_not_null} "
                f"GROUP BY {k_list} HAVING COUNT(*) > 1 "
                f"ORDER BY duplicate_count DESC LIMIT {ctx.max_witnesses()}"
            )
        except Exception:
            dup_key_count = 0
            witness_rows = []

        findings.append(
            HazardFinding(
                hazard_type=HazardType.DUPLICATE_KEYS,
                severity=Severity.ERROR,
                step_id=ctx.step_id,
                message=(
                    f"Duplicate {reason} ({', '.join(key_cols)}) in '{tbl}': "
                    f"{dup_key_count} key(s) appear multiple times "
                    f"({dup_row_excess} excess row(s), duplicate rate {dup_rate:.1%})."
                ),
                metrics={
                    "table": tbl,
                    "key_columns": key_cols,
                    "reason": reason,
                    "total_non_null_rows": total_non_null,
                    "distinct_keys": distinct_keys,
                    "duplicate_key_count": dup_key_count,
                    "excess_rows": dup_row_excess,
                    "duplicate_rate": round(dup_rate, 4),
                },
                witnesses=[
                    Witness(
                        kind="duplicate_key",
                        description=f"Top duplicated ({', '.join(key_cols)}) values in '{tbl}'.",
                        sample_rows=witness_rows,
                    )
                ],
            )
        )
