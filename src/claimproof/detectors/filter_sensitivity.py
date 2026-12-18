"""Detector 6: Implicit Filter Sensitivity via Bounded Counterfactual Probes."""

from __future__ import annotations

from typing import Any

import sqlglot
from sqlglot import exp

from claimproof.detectors import DetectorContext
from claimproof.models import (
    HazardFinding,
    HazardType,
    Severity,
    Witness,
)


def _extract_numeric_metric(adapter: Any, sql: str) -> tuple[float | None, int]:
    """Run a query and return (primary_numeric_value, row_count)."""
    df = adapter.execute_df(sql)
    row_count = len(df)
    if df.empty:
        return 0.0, 0
    # If single row, pick the first numeric column; else sum the first numeric column or use row_count
    numeric_cols = [c for c in df.columns if df[c].dtype.kind in ("i", "u", "f")]
    if not numeric_cols:
        return float(row_count), row_count
    if row_count == 1:
        val = df[numeric_cols[0]].iloc[0]
        return (0.0 if val is None or val != val else float(val)), row_count
    val = df[numeric_cols[0]].sum()
    return (0.0 if val is None or val != val else float(val)), row_count


def _relative_delta(baseline: float, counterfactual: float) -> float:
    denom = abs(baseline) if abs(baseline) > 1e-12 else (abs(counterfactual) if abs(counterfactual) > 1e-12 else 1.0)
    return abs(counterfactual - baseline) / denom


class FilterSensitivityDetector:
    """Detects high local sensitivity in strict boundary, LIKE, and LIMIT predicates."""

    name = "filter_sensitivity"

    def detect(self, ctx: DetectorContext) -> list[HazardFinding]:
        findings: list[HazardFinding] = []
        if ctx.analysis.statement_type != "SELECT":
            return findings

        threshold = float(ctx.config.get("filter_sensitivity_threshold", 0.10))
        max_probes = int(ctx.config.get("max_counterfactual_probes", 4))

        try:
            parsed = sqlglot.parse_one(ctx.sql, read=ctx.adapter.dialect)
        except Exception:
            return findings

        if not isinstance(parsed, exp.Select):
            return findings

        try:
            baseline_val, baseline_rows = _extract_numeric_metric(ctx.adapter, ctx.sql)
        except Exception:
            return findings

        if baseline_val is None:
            return findings

        probes_run = 0

        # 1. Strict boundary relaxation probes: > -> >= and < -> <=
        where = parsed.args.get("where")
        if isinstance(where, exp.Where):
            strict_nodes = list(where.find_all(exp.GT, exp.LT))
            for idx, node in enumerate(strict_nodes):
                if probes_run >= max_probes:
                    break
                # Skip temporal SCD2 range predicates if already handled
                orig_sql = node.sql(dialect=ctx.adapter.dialect)
                cloned = parsed.copy()
                cloned_where = cloned.args.get("where")
                if not isinstance(cloned_where, exp.Where):
                    continue
                cloned_nodes = list(cloned_where.find_all(exp.GT, exp.LT))
                if idx >= len(cloned_nodes):
                    continue
                target = cloned_nodes[idx]
                replacement = (
                    exp.GTE(this=target.this.copy(), expression=target.expression.copy())
                    if isinstance(target, exp.GT)
                    else exp.LTE(this=target.this.copy(), expression=target.expression.copy())
                )
                target.replace(replacement)
                probe_sql = cloned.sql(dialect=ctx.adapter.dialect)
                probes_run += 1

                try:
                    cf_val, cf_rows = _extract_numeric_metric(ctx.adapter, probe_sql)
                except Exception:
                    continue
                if cf_val is None:
                    continue

                rel = _relative_delta(baseline_val, cf_val)
                if rel >= threshold and abs(cf_val - baseline_val) > 1e-9:
                    delta = round(cf_val - baseline_val, 6)
                    sev = Severity.ERROR if rel >= 0.25 else Severity.WARN
                    findings.append(
                        HazardFinding(
                            hazard_type=HazardType.FILTER_SENSITIVITY,
                            severity=sev,
                            step_id=ctx.step_id,
                            message=(
                                f"Boundary filter sensitivity on `{orig_sql}`: relaxing strict inequality "
                                f"to `{replacement.sql(dialect=ctx.adapter.dialect)}` changes the result "
                                f"from {baseline_val:.4f} to {cf_val:.4f} ({rel:.1%} shift)."
                            ),
                            metrics={
                                "probe_kind": "strict_boundary",
                                "original_predicate": orig_sql,
                                "counterfactual_predicate": replacement.sql(dialect=ctx.adapter.dialect),
                                "baseline_value": baseline_val,
                                "counterfactual_value": cf_val,
                                "delta": delta,
                                "relative_delta": round(rel, 4),
                                "baseline_rows": baseline_rows,
                                "counterfactual_rows": cf_rows,
                            },
                            witnesses=[
                                Witness(
                                    kind="counterfactual_delta",
                                    description=(
                                        f"Relaxing `{orig_sql}` changed result by {delta:+.4f} ({rel:.1%})."
                                    ),
                                    sample_rows=[
                                        {
                                            "original_predicate": orig_sql,
                                            "counterfactual_predicate": replacement.sql(dialect=ctx.adapter.dialect),
                                            "baseline_value": baseline_val,
                                            "counterfactual_value": cf_val,
                                            "delta": delta,
                                            "relative_delta": round(rel, 4),
                                        }
                                    ],
                                    query_sql=probe_sql,
                                    delta=delta,
                                )
                            ],
                        )
                    )

            # 2. Case-sensitive LIKE -> ILIKE probes
            like_nodes = list(where.find_all(exp.Like))
            for idx, node in enumerate(like_nodes):
                if probes_run >= max_probes:
                    break
                orig_sql = node.sql(dialect=ctx.adapter.dialect)
                cloned = parsed.copy()
                cloned_where = cloned.args.get("where")
                if not isinstance(cloned_where, exp.Where):
                    continue
                cloned_likes = list(cloned_where.find_all(exp.Like))
                if idx >= len(cloned_likes):
                    continue
                target = cloned_likes[idx]
                replacement = exp.ILike(this=target.this.copy(), expression=target.expression.copy())
                target.replace(replacement)
                probe_sql = cloned.sql(dialect=ctx.adapter.dialect)
                probes_run += 1

                try:
                    cf_val, cf_rows = _extract_numeric_metric(ctx.adapter, probe_sql)
                except Exception:
                    continue
                if cf_val is None:
                    continue

                rel = _relative_delta(baseline_val, cf_val)
                if rel >= threshold and abs(cf_val - baseline_val) > 1e-9:
                    delta = round(cf_val - baseline_val, 6)
                    sev = Severity.ERROR if rel >= 0.25 else Severity.WARN
                    findings.append(
                        HazardFinding(
                            hazard_type=HazardType.FILTER_SENSITIVITY,
                            severity=sev,
                            step_id=ctx.step_id,
                            message=(
                                f"Case-sensitive LIKE sensitivity on `{orig_sql}`: switching to ILIKE "
                                f"changes the result from {baseline_val:.4f} to {cf_val:.4f} ({rel:.1%} shift)."
                            ),
                            metrics={
                                "probe_kind": "case_sensitive_like",
                                "original_predicate": orig_sql,
                                "counterfactual_predicate": replacement.sql(dialect=ctx.adapter.dialect),
                                "baseline_value": baseline_val,
                                "counterfactual_value": cf_val,
                                "delta": delta,
                                "relative_delta": round(rel, 4),
                            },
                            witnesses=[
                                Witness(
                                    kind="counterfactual_delta",
                                    description=f"Case-insensitive ILIKE shifted result by {delta:+.4f} ({rel:.1%}).",
                                    sample_rows=[
                                        {
                                            "original_predicate": orig_sql,
                                            "baseline_value": baseline_val,
                                            "counterfactual_value": cf_val,
                                            "delta": delta,
                                            "relative_delta": round(rel, 4),
                                        }
                                    ],
                                    query_sql=probe_sql,
                                    delta=delta,
                                )
                            ],
                        )
                    )

        # 3. Implicit LIMIT truncation probe
        if ctx.analysis.has_limit and probes_run < max_probes:
            cloned = parsed.copy()
            cloned.set("limit", None)
            probe_sql = cloned.sql(dialect=ctx.adapter.dialect)
            probes_run += 1
            try:
                cf_val, cf_rows = _extract_numeric_metric(ctx.adapter, probe_sql)
            except Exception:
                cf_val, cf_rows = None, baseline_rows

            if cf_rows > baseline_rows:
                truncated_rows = cf_rows - baseline_rows
                has_order_by = parsed.args.get("order") is not None
                trunc_frac = truncated_rows / cf_rows if cf_rows > 0 else 0.0
                delta = round((cf_val - baseline_val), 6) if cf_val is not None else float(truncated_rows)
                sev = Severity.ERROR if (not has_order_by or trunc_frac >= 0.25) else Severity.WARN
                findings.append(
                    HazardFinding(
                        hazard_type=HazardType.FILTER_SENSITIVITY,
                        severity=sev,
                        step_id=ctx.step_id,
                        message=(
                            f"Implicit LIMIT {ctx.analysis.limit_value} silently truncated "
                            f"{truncated_rows}/{cf_rows} rows ({trunc_frac:.1%})"
                            + (" without ORDER BY." if not has_order_by else ".")
                        ),
                        metrics={
                            "probe_kind": "implicit_limit",
                            "limit_value": ctx.analysis.limit_value,
                            "has_order_by": has_order_by,
                            "baseline_rows": baseline_rows,
                            "unbounded_rows": cf_rows,
                            "truncated_rows": truncated_rows,
                            "truncated_fraction": round(trunc_frac, 4),
                        },
                        witnesses=[
                            Witness(
                                kind="counterfactual_delta",
                                description=f"Removing LIMIT {ctx.analysis.limit_value} returned {cf_rows} rows instead of {baseline_rows}.",
                                sample_rows=[
                                    {
                                        "limit_value": ctx.analysis.limit_value,
                                        "returned_rows": baseline_rows,
                                        "unbounded_rows": cf_rows,
                                        "truncated_rows": truncated_rows,
                                    }
                                ],
                                query_sql=probe_sql,
                                delta=delta,
                            )
                        ],
                    )
                )

        # 4. Implicit LIMIT inside inner subqueries (e.g., FROM (SELECT ... LIMIT N) sub)
        if probes_run < max_probes:
            inner_subqs = [
                sq for sq in parsed.find_all(exp.Subquery)
                if isinstance(sq.this, exp.Select) and sq.this.args.get("limit") is not None
            ]
            for idx, sq in enumerate(inner_subqs):
                if probes_run >= max_probes:
                    break
                cloned = parsed.copy()
                cloned_sqs = [
                    csq for csq in cloned.find_all(exp.Subquery)
                    if isinstance(csq.this, exp.Select) and csq.this.args.get("limit") is not None
                ]
                if idx >= len(cloned_sqs):
                    continue
                inner_sel = cloned_sqs[idx].this
                lim_node = inner_sel.args.get("limit")
                lim_val = lim_node.sql(dialect=ctx.adapter.dialect) if lim_node else "LIMIT"
                has_order_by = inner_sel.args.get("order") is not None
                inner_sel.set("limit", None)
                cf_sql = cloned.sql(dialect=ctx.adapter.dialect)
                probes_run += 1
                try:
                    cf_val, _ = _extract_numeric_metric(ctx.adapter, cf_sql)
                except Exception:
                    continue
                if cf_val is not None:
                    rel = _relative_delta(baseline_val, cf_val)
                    if rel >= threshold:
                        delta = cf_val - baseline_val
                        findings.append(
                            HazardFinding(
                                hazard_type=HazardType.FILTER_SENSITIVITY,
                                severity=Severity.ERROR if (not has_order_by or rel >= 0.25) else Severity.WARN,
                                step_id=ctx.step_id,
                                message=(
                                    f"Implicit subquery {lim_val} truncated upstream rows and shifted "
                                    f"the aggregated metric from {baseline_val:.4f} to {cf_val:.4f} ({rel:.1%} shift)."
                                ),
                                metrics={
                                    "probe_kind": "implicit_limit",
                                    "limit_clause": lim_val,
                                    "has_order_by": has_order_by,
                                    "baseline_value": baseline_val,
                                    "counterfactual_value": cf_val,
                                    "delta": delta,
                                    "relative_delta": round(rel, 4),
                                },
                                witnesses=[
                                    Witness(
                                        kind="counterfactual_delta",
                                        description=f"Removing inner {lim_val} shifts metric by {delta:+.4f} ({rel:.1%}).",
                                        query_sql=cf_sql,
                                        delta=delta,
                                    )
                                ],
                            )
                        )

        return findings
