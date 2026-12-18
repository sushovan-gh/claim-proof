"""Tests for multi-step SQL + CTE + temp table + pandas DataFrame hybrid provenance graphs."""

from __future__ import annotations

import pandas as pd

from claimproof import ClaimProofSession, HazardType, StepKind, Verdict


def test_hybrid_sql_and_dataframe_provenance_clean(session: ClaimProofSession) -> None:
    # Step 1: Register raw pandas DataFrame via DataFrameTracker
    raw_orders = session.register_dataframe(
        "raw_orders",
        pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "customer_id": [10, 10, 20, 30],
                "amount": [100.0, 150.0, 200.0, -50.0],
                "status": ["completed", "completed", "completed", "refunded"],
            }
        ),
    )

    # Step 2: Pandas transform via DataFrameTracker
    valid_orders = raw_orders.filter_rows(
        lambda df: df["status"] == "completed",
        output_name="valid_orders",
    )

    # Step 3: Materialize temp table in SQL with a CTE
    session.execute_sql(
        "CREATE TEMP TABLE customer_totals AS "
        "WITH per_cust AS ("
        "  SELECT customer_id, SUM(amount) AS total_spend "
        "  FROM valid_orders GROUP BY customer_id"
        ") "
        "SELECT customer_id, total_spend FROM per_cust",
        step_name="materialize_customer_totals",
    )

    # Step 4: Final SQL claim over the materialized temp table
    final_res = session.execute_sql(
        "SELECT SUM(total_spend) AS grand_total FROM customer_totals",
        step_name="final_revenue_claim",
    )

    assert final_res.claim_value == 450.0
    assert valid_orders.step_id in [s.step_id for s in session.graph.steps]

    # Verify causal upstream DAG connects all the way back to raw_orders
    upstream = session.graph.upstream_steps(final_res.step.step_id)
    kinds = [s.kind for s in upstream]
    assert StepKind.DATAFRAME_REGISTER in kinds
    assert StepKind.DATAFRAME_TRANSFORM in kinds
    assert StepKind.CTE in kinds
    assert StepKind.TEMP_TABLE in kinds
    assert StepKind.SQL_QUERY in kinds

    cert = session.issue_certificate("Grand total completed revenue", claimed_value=450.0)
    assert cert.verdict == Verdict.VERIFIED
    assert len(cert.steps) == len(upstream)
    assert cert.steps[0]["output_table"] == "raw_orders"
    assert cert.steps[-1]["name"] == "final_revenue_claim"


def test_upstream_cte_hazard_propagates_to_final_certificate(session: ClaimProofSession) -> None:
    """A silent hazard inside an upstream temp table / CTE must reject the downstream claim."""
    session.register_dataframe(
        "orders",
        pd.DataFrame({"order_id": [1, 2], "customer_id": [10, 20], "revenue": [100.0, 200.0]}),
    )
    session.register_dataframe(
        "dim_customer_scd2",
        pd.DataFrame(
            {
                "customer_id": [10, 10, 20],
                "tier": ["silver", "gold", "bronze"],
                "valid_from": pd.to_datetime(["2025-01-01", "2026-01-01", "2025-01-01"]),
                "valid_to": pd.to_datetime(["2025-12-31", None, None]),
                "is_current": [False, True, True],
            }
        ),
    )

    # Upstream temp table silently leaks SCD2 history
    session.execute_sql(
        "CREATE TEMP TABLE enriched_orders AS "
        "SELECT o.order_id, o.revenue, d.tier "
        "FROM orders o INNER JOIN dim_customer_scd2 d ON o.customer_id = d.customer_id"
    )

    # Downstream final query looks completely innocent on its own!
    final_res = session.execute_sql("SELECT SUM(revenue) AS total_rev FROM enriched_orders")
    assert final_res.claim_value == 400.0  # Silently inflated from 300.0!
    assert len(final_res.hazards) == 0  # Final SQL string alone looks clean

    # Certificate walks the execution DAG and catches the upstream SCD2 leakage!
    cert = session.issue_certificate("Total revenue", claimed_value=400.0)
    assert cert.verdict == Verdict.REJECT
    assert any(h.hazard_type == HazardType.SCD2_LEAKAGE for h in cert.hazards)
