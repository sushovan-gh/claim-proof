"""ClaimProofSession runtime execution proxy, table profiler, and DataFrame tracker."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from claimproof.adapters import DatabaseAdapter, DuckDBAdapter
from claimproof.detectors import DetectorContext, run_all_detectors
from claimproof.graph import ExecutionGraph, ExecutionStep
from claimproof.models import (
    ColumnProfile,
    HazardFinding,
    HazardType,
    Severity,
    StepKind,
    TableMetadata,
    TableProfile,
    Witness,
)
from claimproof.sql_analysis import analyze_sql

SCD2_MARKER_COLS = {
    "valid_from",
    "valid_to",
    "effective_from",
    "effective_to",
    "effective_start",
    "effective_end",
    "start_date",
    "end_date",
    "valid_start",
    "valid_end",
    "eff_from",
    "eff_to",
    "is_current",
    "current_flag",
    "is_latest",
    "is_active_version",
}

MEASURE_NAME_HINTS = (
    "amount",
    "revenue",
    "sales",
    "price",
    "cost",
    "budget",
    "target",
    "total",
    "qty",
    "quantity",
    "profit",
    "margin",
    "spend",
    "balance",
    "fee",
    "value",
    "score",
    "net",
    "gross",
    "payout",
    "salary",
    "units",
)

NON_MEASURE_EXACT = {"id", "year", "month", "day", "quarter", "week", "version", "seq", "rank"}


def _is_numeric_dtype(dtype_str: str) -> bool:
    d = dtype_str.upper()
    return any(
        tok in d
        for tok in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "REAL", "BIGINT", "SMALLINT", "HUGEINT")
    )


def _is_float_dtype(dtype_str: str) -> bool:
    d = dtype_str.upper()
    return any(tok in d for tok in ("DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "REAL"))


def _extract_scalar_claim_value(df: pd.DataFrame | None) -> float | int | str | None:
    if df is None or df.empty:
        return None
    if len(df) == 1 and len(df.columns) == 1:
        val = df.iloc[0, 0]
        if pd.isna(val):
            return None
        if hasattr(val, "item"):
            return val.item()
        return val
    # If single row with numeric columns, pick the last numeric column (typical for `SELECT ..., SUM(x)`)
    if len(df) == 1:
        num_cols = [c for c in df.columns if df[c].dtype.kind in ("i", "u", "f")]
        if num_cols:
            val = df[num_cols[-1]].iloc[0]
            if pd.isna(val):
                return None
            return val.item() if hasattr(val, "item") else val
    return None


@dataclass
class ExecutionResult:
    """Result of executing a SQL step through ClaimProofSession."""

    step: ExecutionStep
    dataframe: pd.DataFrame | None
    hazards: list[HazardFinding]
    claim_value: float | int | str | None = None


class DataFrameTracker:
    """Lightweight tracked wrapper around a pandas DataFrame in a ClaimProofSession."""

    def __init__(
        self,
        session: ClaimProofSession,
        name: str,
        df: pd.DataFrame,
        step_id: str,
    ) -> None:
        self._session = session
        self.name = name
        self.df = df
        self.step_id = step_id

    def transform(
        self,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        output_name: str,
        operation: str = "transform",
    ) -> DataFrameTracker:
        new_df = fn(self.df.copy())
        return self._session.register_dataframe(
            name=output_name,
            df=new_df,
            parents=[self.name],
            operation=operation,
        )

    def filter_rows(
        self,
        predicate: Callable[[pd.DataFrame], pd.Series],
        output_name: str,
    ) -> DataFrameTracker:
        return self.transform(
            lambda d: d.loc[predicate(d)].reset_index(drop=True),
            output_name=output_name,
            operation="filter_rows",
        )

    def merge(
        self,
        other: DataFrameTracker,
        output_name: str,
        on: str | list[str] | None = None,
        how: str = "inner",
    ) -> DataFrameTracker:
        merged = self.df.merge(other.df, on=on, how=how)
        merge_hazards: list[HazardFinding] = []

        if (
            not self._session.config.get("disable_multi_step_graph")
            and not self._session.config.get("disable_runtime_profiling")
            and on is not None
        ):
            keys = [on] if isinstance(on, str) else list(on)
            keys_present = all(k in self.df.columns and k in other.df.columns for k in keys)
            if keys_present and len(self.df) > 0 and len(other.df) > 0:
                # 1. SCD2 leakage check on right-hand DataFrame
                right_cols_lower = {str(c).lower() for c in other.df.columns}
                scd2_cols = sorted(right_cols_lower & SCD2_MARKER_COLS)
                right_counts = other.df.dropna(subset=keys).groupby(keys).size()
                right_max_mult = int(right_counts.max()) if len(right_counts) > 0 else 1

                if scd2_cols and right_max_mult > 1:
                    merge_hazards.append(
                        HazardFinding(
                            hazard_type=HazardType.SCD2_LEAKAGE,
                            severity=Severity.ERROR,
                            step_id="",
                            message=(
                                f"DataFrame merge on '{other.name}' includes unfiltered SCD2 columns "
                                f"{scd2_cols} with up to {right_max_mult} versions per key {keys}."
                            ),
                            metrics={
                                "join_keys": keys,
                                "right_max_multiplicity": right_max_mult,
                                "scd2_columns": scd2_cols,
                            },
                        )
                    )
                elif right_max_mult > 1 and len(merged) > len(self.df):
                    # 2. Join fan-out / duplicate key check
                    left_num_cols = [
                        str(c)
                        for c in self.df.columns
                        if str(c) not in keys
                        and self.df[c].dtype.kind in ("i", "u", "f")
                        and any(h in str(c).lower() for h in MEASURE_NAME_HINTS)
                    ]
                    if left_num_cols:
                        mcol = left_num_cols[0]
                        orig_sum = float(self.df[mcol].sum())
                        merged_col = mcol if mcol in merged.columns else f"{mcol}_x"
                        new_sum = float(merged[merged_col].sum()) if merged_col in merged.columns else orig_sum
                        if abs(orig_sum) > 1e-9 and abs(new_sum - orig_sum) / abs(orig_sum) > 0.01:
                            ratio = round(new_sum / orig_sum, 4)
                            dup_keys = right_counts[right_counts > 1].head(3)
                            witnesses = [
                                Witness(
                                    kind="row_sample",
                                    description=f"Key {k} appears {int(cnt)}x in '{other.name}'",
                                    sample_rows=[{"key": str(k), "right_count": int(cnt)}],
                                )
                                for k, cnt in dup_keys.items()
                            ]
                            merge_hazards.append(
                                HazardFinding(
                                    hazard_type=HazardType.JOIN_FANOUT,
                                    severity=Severity.ERROR,
                                    step_id="",
                                    message=(
                                        f"DataFrame merge({how}) of '{self.name}' with '{other.name}' on {keys} "
                                        f"fanned out rows ({len(self.df)} -> {len(merged)}) and inflated "
                                        f"'{mcol}' by {ratio}x ({orig_sum:.2f} -> {new_sum:.2f})."
                                    ),
                                    witnesses=witnesses,
                                    metrics={
                                        "left_table": self.name,
                                        "right_table": other.name,
                                        "join_keys": keys,
                                        "measure_column": mcol,
                                        "original_sum": round(orig_sum, 4),
                                        "inflated_sum": round(new_sum, 4),
                                        "inflation_ratio": ratio,
                                        "right_max_multiplicity": right_max_mult,
                                    },
                                )
                            )

                # 3. Null attrition check on inner merge
                if how.lower() == "inner":
                    left_null_mask = self.df[keys].isna().any(axis=1)
                    null_rows = int(left_null_mask.sum())
                    null_rate = null_rows / len(self.df) if len(self.df) > 0 else 0.0
                    row_thresh = float(self._session.config.get("null_attrition_row_threshold", 0.05))
                    if null_rows > 0 and null_rate >= row_thresh:
                        merge_hazards.append(
                            HazardFinding(
                                hazard_type=HazardType.NULL_ATTRITION,
                                severity=Severity.ERROR,
                                step_id="",
                                message=(
                                    f"DataFrame inner merge of '{self.name}' on {keys} silently dropped "
                                    f"{null_rows}/{len(self.df)} rows ({null_rate:.1%}) with NULL join keys."
                                ),
                                metrics={
                                    "null_rows_dropped": null_rows,
                                    "total_left_rows": len(self.df),
                                    "null_drop_rate": round(null_rate, 4),
                                    "join_keys": keys,
                                },
                            )
                        )

        return self._session.register_dataframe(
            name=output_name,
            df=merged,
            parents=[self.name, other.name],
            operation=f"merge(how={how}, on={on})",
            hazards=merge_hazards,
        )

    def groupby_agg(
        self,
        by: str | list[str],
        agg_spec: dict[str, Any],
        output_name: str,
    ) -> DataFrameTracker:
        grouped = self.df.groupby(by, as_index=False).agg(agg_spec)
        return self._session.register_dataframe(
            name=output_name,
            df=grouped,
            parents=[self.name],
            operation=f"groupby_agg(by={by})",
        )


class ClaimProofSession:
    """Execution-time provenance and silent-assumption auditing proxy."""

    def __init__(
        self,
        adapter: DatabaseAdapter | None = None,
        session_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.adapter: DatabaseAdapter = adapter or DuckDBAdapter(":memory:")
        self.session_id: str = session_id or f"cp_{uuid.uuid4().hex[:12]}"
        self.config: dict[str, Any] = dict(config or {})
        self.graph: ExecutionGraph = ExecutionGraph(session_id=self.session_id)
        self.metadata: dict[str, TableMetadata] = {}
        self._step_results: dict[str, pd.DataFrame] = {}

    def register_table_contract(
        self,
        table_name: str,
        primary_key: list[str] | None = None,
        grain_columns: list[str] | None = None,
        scd2_columns: list[str] | None = None,
        measure_columns: list[str] | None = None,
    ) -> TableMetadata:
        """Register an explicit schema/table contract for a table or view."""
        key = table_name.strip().lower()
        meta = TableMetadata(
            table_name=key,
            primary_key=[c.lower() for c in (primary_key or [])],
            grain_columns=[c.lower() for c in (grain_columns or [])],
            scd2_columns=[c.lower() for c in (scd2_columns or [])],
            measure_columns=[c.lower() for c in (measure_columns or [])],
            is_inferred=False,
        )
        self.metadata[key] = meta
        return meta

    def get_metadata(self, table_name: str) -> TableMetadata | None:
        return self.metadata.get(table_name.lower())

    def profile_table(
        self,
        table_name: str,
        table_ref_sql: str | None = None,
    ) -> TableProfile:
        """Profile a base table, temp table, view, or CTE at runtime."""
        key = table_name.lower()
        ref = table_ref_sql or key
        row_count = int(self.adapter.execute_scalar(f"SELECT COUNT(*) FROM {ref}") or 0)

        if table_ref_sql is None:
            col_specs = self.adapter.get_columns(key)
        else:
            # Introspect CTE/subquery columns via DuckDB DESCRIBE SELECT ...
            try:
                rows = self.adapter.execute_rows(f"DESCRIBE SELECT * FROM {ref}")
                col_specs = [(str(r["column_name"]).lower(), str(r["column_type"])) for r in rows]
            except Exception:
                sample_df = self.adapter.execute_df(f"SELECT * FROM {ref} LIMIT 0")
                col_specs = [(str(c).lower(), str(sample_df[c].dtype)) for c in sample_df.columns]

        columns: dict[str, ColumnProfile] = {}
        scd2_detected: list[str] = []
        inferred_bks: list[str] = []
        inferred_measures: list[str] = []
        inferred_pks: list[str] = []

        for col_name, dtype in col_specs:
            if col_name in SCD2_MARKER_COLS:
                scd2_detected.append(col_name)

            if row_count == 0:
                columns[col_name] = ColumnProfile(name=col_name, dtype=dtype)
                continue

            is_num = _is_numeric_dtype(dtype)
            sum_expr = f", SUM({col_name}) AS col_sum" if is_num else ""
            try:
                stat_rows = self.adapter.execute_rows(
                    f"SELECT "
                    f"SUM(CASE WHEN {col_name} IS NULL THEN 1 ELSE 0 END) AS null_cnt, "
                    f"COUNT(DISTINCT {col_name}) AS dist_cnt"
                    f"{sum_expr} "
                    f"FROM {ref}"
                )
                stat = stat_rows[0] if stat_rows else {}
                null_cnt = int(stat.get("null_cnt") or 0)
                dist_cnt = int(stat.get("dist_cnt") or 0)
                raw_sum = stat.get("col_sum") if is_num else None
                num_sum = float(raw_sum) if (raw_sum is not None and raw_sum == raw_sum) else None
            except Exception:
                null_cnt = 0
                dist_cnt = 0
                num_sum = None

            null_rate = round(null_cnt / row_count, 4) if row_count > 0 else 0.0
            is_unique = (null_cnt == 0 and dist_cnt == row_count and row_count > 0)

            columns[col_name] = ColumnProfile(
                name=col_name,
                dtype=dtype,
                null_count=null_cnt,
                null_rate=null_rate,
                distinct_count=dist_cnt,
                is_unique=is_unique,
                numeric_sum=num_sum,
            )

            # Heuristic metadata inference
            is_key_like = (
                col_name == "id"
                or col_name.endswith("_id")
                or col_name.endswith("_key")
                or col_name.endswith("_code")
            )
            is_surrogate = col_name.endswith("_sk") or col_name.startswith("surrogate_")
            if is_key_like and not is_surrogate:
                inferred_bks.append(col_name)
                if is_unique and not inferred_pks:
                    inferred_pks.append(col_name)

            if (
                is_num
                and not is_key_like
                and not is_surrogate
                and col_name not in SCD2_MARKER_COLS
                and col_name not in NON_MEASURE_EXACT
                and not col_name.startswith("is_")
            ):
                if _is_float_dtype(dtype) or any(h in col_name for h in MEASURE_NAME_HINTS):
                    inferred_measures.append(col_name)

        # Store inferred metadata only if no explicit contract exists
        existing = self.metadata.get(key)
        if existing is None or existing.is_inferred:
            self.metadata[key] = TableMetadata(
                table_name=key,
                primary_key=inferred_pks,
                grain_columns=inferred_pks if inferred_pks else inferred_bks[:1],
                scd2_columns=scd2_detected,
                measure_columns=inferred_measures,
                is_inferred=True,
            )

        return TableProfile(
            table_name=key,
            row_count=row_count,
            columns=columns,
            scd2_detected_columns=scd2_detected,
            inferred_business_keys=inferred_bks,
        )

    def register_dataframe(
        self,
        name: str,
        df: pd.DataFrame,
        parents: list[str] | None = None,
        operation: str | None = None,
        hazards: list[HazardFinding] | None = None,
    ) -> DataFrameTracker:
        """Register a pandas DataFrame into the session and record it in the ExecutionGraph."""
        clean_name = name.strip().lower()
        self.adapter.register_dataframe(clean_name, df)
        profile = self.profile_table(clean_name)

        parent_tables = [p.strip().lower() for p in (parents or [])]
        kind = StepKind.DATAFRAME_TRANSFORM if (parent_tables or operation) else StepKind.DATAFRAME_REGISTER
        step_id = self.graph.next_step_id()

        col_lineage: dict[str, list[str]] = {}
        for col in df.columns:
            cname = str(col).lower()
            if parent_tables:
                col_lineage[cname] = [f"{p}.{cname}" for p in parent_tables]
            else:
                col_lineage[cname] = [f"{clean_name}.{cname}"]

        bound_hazards = [
            h.model_copy(update={"step_id": step_id}) if not h.step_id else h
            for h in (hazards or [])
        ]
        step = ExecutionStep(
            step_id=step_id,
            name=f"df:{clean_name}",
            kind=kind,
            input_tables=parent_tables,
            output_table=clean_name,
            operation=operation or ("register" if not parent_tables else "transform"),
            output_row_count=profile.row_count,
            output_columns=[str(c).lower() for c in df.columns],
            column_lineage=col_lineage,
            hazards=bound_hazards,
        )
        self.graph.add_step(step)
        self._step_results[step_id] = df.copy()
        return DataFrameTracker(self, clean_name, df.copy(), step_id)

    def execute_sql(
        self,
        sql: str,
        step_name: str | None = None,
        run_detectors: bool = True,
    ) -> ExecutionResult:
        """Parse, profile, execute, and audit a SQL statement."""
        analysis = analyze_sql(sql, dialect=self.adapter.dialect)

        # Pure DDL / DML without query (e.g. CREATE TABLE x (...), INSERT INTO x VALUES (...))
        if analysis.statement_type == "OTHER" or (
            analysis.statement_type in ("CREATE_TABLE", "CREATE_VIEW", "INSERT")
            and not analysis.source_tables
            and not analysis.ctes
        ):
            self.adapter.execute_ddl(sql)
            # If a table was created/populated, profile it so metadata is ready
            if analysis.target_table and self.adapter.table_exists(analysis.target_table):
                self.profile_table(analysis.target_table)
            step = ExecutionStep(
                step_id=self.graph.next_step_id(),
                name=step_name or f"ddl:{analysis.target_table or 'statement'}",
                kind=(
                    StepKind.TEMP_TABLE
                    if analysis.is_temp_target
                    else StepKind.MATERIALIZED_TABLE
                ),
                output_table=analysis.target_table,
                sql=sql,
                analysis=analysis,
                output_row_count=(
                    int(self.adapter.execute_scalar(f"SELECT COUNT(*) FROM {analysis.target_table}") or 0)
                    if (analysis.target_table and self.adapter.table_exists(analysis.target_table))
                    else 0
                ),
            )
            self.graph.add_step(step)
            return ExecutionResult(step=step, dataframe=None, hazards=[], claim_value=None)

        # Profile all referenced base/temp source tables
        input_profiles: dict[str, TableProfile] = {}
        for tbl in analysis.source_tables:
            if self.adapter.table_exists(tbl):
                input_profiles[tbl] = self.profile_table(tbl)

        # Record & profile CTEs as first-class DAG nodes
        cte_step_ids: list[str] = []
        cte_defs_so_far: list[str] = []
        for cte_name in analysis.ctes:
            cte_sql = analysis.cte_sql_map[cte_name]
            cte_defs_so_far.append(f"{cte_name} AS ({cte_sql})")
            cte_ref = f"(WITH {', '.join(cte_defs_so_far)} SELECT * FROM {cte_name})"
            cte_analysis = analyze_sql(cte_sql, dialect=self.adapter.dialect)

            try:
                cte_prof = self.profile_table(cte_name, table_ref_sql=cte_ref)
                input_profiles[cte_name] = cte_prof
            except Exception:
                cte_prof = TableProfile(table_name=cte_name, row_count=0)

            cte_deps = analysis.cte_dependencies.get(cte_name, [])
            cte_step_id = self.graph.next_step_id()

            # Run detectors on each CTE too so hazards hidden inside CTEs are caught!
            cte_hazards: list[HazardFinding] = []
            cte_join_cards: list[dict[str, Any]] = []
            if run_detectors and not self.config.get("disable_multi_step_graph"):
                cte_full_sql = f"WITH {', '.join(cte_defs_so_far)} SELECT * FROM {cte_name}"
                # Analyze the CTE's own SELECT with prior CTEs available
                cte_ctx = DetectorContext(
                    step_id=cte_step_id,
                    sql=cte_sql if len(cte_defs_so_far) == 1 else f"WITH {', '.join(cte_defs_so_far[:-1])} {cte_sql}",
                    analysis=cte_analysis,
                    adapter=self.adapter,
                    input_profiles=input_profiles,
                    metadata=self.metadata,
                    join_cardinalities=cte_join_cards,
                    config=self.config,
                )
                # Ensure CTE ctx can resolve prior CTEs
                cte_ctx.analysis.ctes = list(analysis.ctes[: analysis.ctes.index(cte_name)])
                cte_ctx.analysis.cte_sql_map = {
                    k: analysis.cte_sql_map[k] for k in cte_ctx.analysis.ctes
                }
                cte_hazards = run_all_detectors(cte_ctx)

            cte_step = ExecutionStep(
                step_id=cte_step_id,
                name=f"cte:{cte_name}",
                kind=StepKind.CTE,
                input_tables=cte_deps,
                output_table=cte_name,
                sql=cte_sql,
                analysis=cte_analysis,
                input_profiles={d: input_profiles[d] for d in cte_deps if d in input_profiles},
                output_row_count=cte_prof.row_count,
                output_columns=list(cte_prof.columns.keys()),
                column_lineage=cte_analysis.column_lineage,
                join_cardinalities=cte_join_cards,
                hazards=cte_hazards,
            )
            self.graph.add_step(cte_step)
            cte_step_ids.append(cte_step_id)

        # Execute the main statement
        result_df: pd.DataFrame | None = None
        if analysis.statement_type == "SELECT":
            result_df = self.adapter.execute_df(sql)
            output_rows = len(result_df)
            output_cols = [str(c).lower() for c in result_df.columns]
            step_kind = StepKind.SQL_QUERY
        else:
            self.adapter.execute_ddl(sql)
            if analysis.target_table and self.adapter.table_exists(analysis.target_table):
                out_prof = self.profile_table(analysis.target_table)
                output_rows = out_prof.row_count
                output_cols = list(out_prof.columns.keys())
            else:
                output_rows = 0
                output_cols = []
            step_kind = (
                StepKind.TEMP_TABLE
                if analysis.is_temp_target
                else StepKind.MATERIALIZED_TABLE
            )

        step_id = self.graph.next_step_id()
        join_cards: list[dict[str, Any]] = []
        hazards: list[HazardFinding] = []
        if run_detectors:
            ctx = DetectorContext(
                step_id=step_id,
                sql=sql,
                analysis=analysis,
                adapter=self.adapter,
                input_profiles=input_profiles,
                metadata=self.metadata,
                result_df=result_df,
                join_cardinalities=join_cards,
                config=self.config,
            )
            hazards = run_all_detectors(ctx)

        # Input tables for the main step include base tables + CTEs referenced in the main query
        main_inputs = list(dict.fromkeys(analysis.source_tables + analysis.ctes))
        step = ExecutionStep(
            step_id=step_id,
            name=step_name or (analysis.target_table or f"query_{step_id}"),
            kind=step_kind,
            parent_step_ids=cte_step_ids,
            input_tables=main_inputs,
            output_table=analysis.target_table,
            sql=sql,
            analysis=analysis,
            input_profiles=input_profiles,
            output_row_count=output_rows,
            output_columns=output_cols,
            column_lineage=analysis.column_lineage,
            join_cardinalities=join_cards,
            hazards=hazards,
        )
        self.graph.add_step(step)
        if result_df is not None:
            self._step_results[step_id] = result_df

        claim_val = _extract_scalar_claim_value(result_df)
        return ExecutionResult(
            step=step,
            dataframe=result_df,
            hazards=hazards,
            claim_value=claim_val,
        )

    def get_step_dataframe(self, step_id: str) -> pd.DataFrame | None:
        return self._step_results.get(step_id)

    def issue_certificate(
        self,
        claim_description: str,
        claimed_value: float | int | str | None = None,
        step_id: str | None = None,
        tolerance: float = 1e-6,
    ):
        """Issue a deterministic ClaimProofCertificate for the given (or latest) step."""
        from claimproof.certificate import issue_certificate

        return issue_certificate(
            session=self,
            claim_description=claim_description,
            claimed_value=claimed_value,
            step_id=step_id,
            tolerance=tolerance,
        )

    def close(self) -> None:
        self.adapter.close()
