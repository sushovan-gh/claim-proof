"""Positive trap and clean negative control tests for all six ClaimProof hazard detectors."""

from __future__ import annotations

import pandas as pd

from claimproof import ClaimProofSession, HazardType, Severity, Verdict


# ---------------------------------------------------------------------------
# 1. Join Fan-Out Detector
# ---------------------------------------------------------------------------

def test_join_fanout_positive_measure_inflation(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame(
            {
                "order_id": [1, 2, 3],
                "customer_id": [10, 20, 30],
                "revenue": [100.0, 200.0, 300.0],
            }
        ),
    )
    session.register_dataframe(
        "shipments",
        pd.DataFrame(
            {
                "shipment_id": [101, 102, 103, 104, 105],
                "order_id": [1, 1, 2, 2, 3],
                "carrier": ["ups", "fedex", "ups", "dhl", "ups"],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(o.revenue) AS total_revenue "
        "FROM orders o INNER JOIN shipments s ON o.order_id = s.order_id"
    )
    fanout = [h for h in res.hazards if h.hazard_type == HazardType.JOIN_FANOUT]
    assert len(fanout) == 1
    assert fanout[0].severity == Severity.ERROR
    assert fanout[0].metrics["left_rows"] == 3
    assert fanout[0].metrics["post_join_rows"] == 5
    assert fanout[0].metrics["measure_inflation_delta"] == 300.0
    assert any(w.kind == "fanout_key" and len(w.sample_rows) >= 2 for w in fanout[0].witnesses)
    assert any(w.kind == "measure_inflation" and w.delta == 300.0 for w in fanout[0].witnesses)

    cert = session.issue_certificate("Total shipped revenue", claimed_value=900.0)
    assert cert.verdict == Verdict.REJECT


def test_join_fanout_negative_clean_preaggregated(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame({"order_id": [1, 2, 3], "revenue": [100.0, 200.0, 300.0]}),
    )
    session.register_dataframe(
        "shipments",
        pd.DataFrame({"shipment_id": [101, 102, 103, 104], "order_id": [1, 1, 2, 3]}),
    )

    res = session.execute_sql(
        "WITH ship_counts AS ("
        "  SELECT order_id, COUNT(*) AS num_shipments FROM shipments GROUP BY order_id"
        ") "
        "SELECT SUM(o.revenue) AS total_revenue "
        "FROM orders o INNER JOIN ship_counts s ON o.order_id = s.order_id"
    )
    assert res.claim_value == 600.0
    assert len(res.hazards) == 0
    cert = session.issue_certificate("Total shipped revenue", claimed_value=600.0)
    assert cert.verdict == Verdict.VERIFIED


def test_join_fanout_negative_intentional_detail_listing(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "customers",
        pd.DataFrame({"customer_id": [10, 20], "name": ["Alice", "Bob"]}),
    )
    session.register_dataframe(
        "orders",
        pd.DataFrame({"order_id": [1, 2, 3], "customer_id": [10, 10, 20], "revenue": [50.0, 75.0, 100.0]}),
    )

    res = session.execute_sql(
        "SELECT c.customer_id, c.name, o.order_id, o.revenue "
        "FROM customers c INNER JOIN orders o ON c.customer_id = o.customer_id"
    )
    assert len(res.hazards) == 0
    cert = session.issue_certificate("Customer order listing")
    assert cert.verdict == Verdict.VERIFIED


# ---------------------------------------------------------------------------
# 2. Null Attrition Detector
# ---------------------------------------------------------------------------

def test_null_attrition_positive_inner_join_null_keys(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "customer_id": [10.0, 20.0, None, None],
                "revenue": [100.0, 100.0, 150.0, 150.0],
            }
        ),
    )
    session.register_dataframe(
        "customers",
        pd.DataFrame({"customer_id": [10.0, 20.0], "region": ["West", "East"]}),
    )

    res = session.execute_sql(
        "SELECT SUM(o.revenue) AS total_revenue "
        "FROM orders o INNER JOIN customers c ON o.customer_id = c.customer_id"
    )
    null_hazards = [h for h in res.hazards if h.hazard_type == HazardType.NULL_ATTRITION]
    assert len(null_hazards) == 1
    assert null_hazards[0].severity == Severity.ERROR
    assert null_hazards[0].metrics["null_key_rows"] == 2
    assert null_hazards[0].metrics["dropped_measure_fraction"] == 0.6
    assert len(null_hazards[0].witnesses[0].sample_rows) == 2

    cert = session.issue_certificate("Revenue by customer", claimed_value=200.0)
    assert cert.verdict == Verdict.REJECT


def test_null_attrition_positive_not_in_subquery(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame({"order_id": [1, 2, 3], "customer_id": [10, 20, 30], "revenue": [100.0, 200.0, 300.0]}),
    )
    session.register_dataframe(
        "blocked_customers",
        pd.DataFrame({"customer_id": [99.0, None]}),
    )

    res = session.execute_sql(
        "SELECT COUNT(*) AS active_orders FROM orders "
        "WHERE customer_id NOT IN (SELECT customer_id FROM blocked_customers)"
    )
    assert res.claim_value == 0
    null_hazards = [h for h in res.hazards if h.hazard_type == HazardType.NULL_ATTRITION]
    assert len(null_hazards) == 1
    assert null_hazards[0].severity == Severity.ERROR
    assert null_hazards[0].witnesses[0].kind == "not_in_null_poisoning"
    assert session.issue_certificate("Active orders", claimed_value=0).verdict == Verdict.REJECT


def test_null_attrition_positive_neq_drops_nulls(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "status": ["completed", "cancelled", None, None],
                "revenue": [100.0, 50.0, 200.0, 150.0],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(revenue) AS non_cancelled_rev FROM orders WHERE status != 'cancelled'"
    )
    null_hazards = [h for h in res.hazards if h.hazard_type == HazardType.NULL_ATTRITION]
    assert len(null_hazards) == 1
    assert null_hazards[0].severity == Severity.ERROR
    assert null_hazards[0].metrics["null_rows_dropped"] == 2
    assert session.issue_certificate("Non-cancelled revenue").verdict == Verdict.REJECT


def test_null_attrition_negative_clean_coalesce(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "status": ["completed", "cancelled", None, "completed"],
                "revenue": [100.0, 50.0, 200.0, 150.0],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(revenue) AS non_cancelled_rev FROM orders "
        "WHERE COALESCE(status, 'unknown') != 'cancelled'"
    )
    assert res.claim_value == 450.0
    assert len(res.hazards) == 0
    assert session.issue_certificate("Non-cancelled revenue", claimed_value=450.0).verdict == Verdict.VERIFIED


# ---------------------------------------------------------------------------
# 3. SCD Type-2 Leakage Detector
# ---------------------------------------------------------------------------

def test_scd2_leakage_positive_unfiltered_join(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame(
            {
                "order_id": [1, 2],
                "customer_id": [10, 20],
                "order_date": pd.to_datetime(["2026-06-15", "2026-06-20"]),
                "revenue": [100.0, 200.0],
            }
        ),
    )
    session.register_dataframe(
        "dim_customer_scd2",
        pd.DataFrame(
            {
                "customer_sk": [1, 2, 3],
                "customer_id": [10, 10, 20],
                "tier": ["silver", "gold", "bronze"],
                "valid_from": pd.to_datetime(["2025-01-01", "2026-01-01", "2025-01-01"]),
                "valid_to": pd.to_datetime(["2025-12-31", None, None]),
                "is_current": [False, True, True],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(o.revenue) AS total_revenue "
        "FROM orders o INNER JOIN dim_customer_scd2 d ON o.customer_id = d.customer_id"
    )
    scd2 = [h for h in res.hazards if h.hazard_type == HazardType.SCD2_LEAKAGE]
    assert len(scd2) == 1
    assert scd2[0].severity == Severity.ERROR
    assert scd2[0].metrics["multi_version_key_count"] == 1
    assert scd2[0].witnesses[0].kind == "scd2_duplicate_key"
    assert scd2[0].witnesses[0].sample_rows[0]["customer_id"] == 10
    assert session.issue_certificate("Customer revenue").verdict == Verdict.REJECT


def test_scd2_leakage_negative_is_current_guard(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame({"order_id": [1, 2], "customer_id": [10, 20], "revenue": [100.0, 200.0]}),
    )
    session.register_dataframe(
        "dim_customer_scd2",
        pd.DataFrame(
            {
                "customer_sk": [1, 2, 3],
                "customer_id": [10, 10, 20],
                "tier": ["silver", "gold", "bronze"],
                "valid_from": pd.to_datetime(["2025-01-01", "2026-01-01", "2025-01-01"]),
                "valid_to": pd.to_datetime(["2025-12-31", None, None]),
                "is_current": [False, True, True],
            }
        ),
    )

    res = session.execute_sql(
        "WITH current_cust AS ("
        "  SELECT customer_id, tier FROM dim_customer_scd2 WHERE is_current = TRUE"
        ") "
        "SELECT SUM(o.revenue) AS total_revenue "
        "FROM orders o INNER JOIN current_cust d ON o.customer_id = d.customer_id"
    )
    assert res.claim_value == 300.0
    assert len(res.hazards) == 0
    assert session.issue_certificate("Current customer revenue", claimed_value=300.0).verdict == Verdict.VERIFIED


def test_scd2_leakage_negative_point_in_time_range(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame(
            {
                "order_id": [1, 2],
                "customer_id": [10, 20],
                "order_date": pd.to_datetime(["2026-06-15", "2026-06-20"]),
                "revenue": [100.0, 200.0],
            }
        ),
    )
    session.register_dataframe(
        "dim_customer_scd2",
        pd.DataFrame(
            {
                "customer_sk": [1, 2, 3],
                "customer_id": [10, 10, 20],
                "tier": ["silver", "gold", "bronze"],
                "valid_from": pd.to_datetime(["2025-01-01", "2026-01-01", "2025-01-01"]),
                "valid_to": pd.to_datetime(["2025-12-31", "2099-12-31", "2099-12-31"]),
                "is_current": [False, True, True],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(o.revenue) AS total_revenue "
        "FROM orders o INNER JOIN dim_customer_scd2 d "
        "ON o.customer_id = d.customer_id "
        "AND o.order_date BETWEEN d.valid_from AND d.valid_to"
    )
    assert res.claim_value == 300.0
    assert len(res.hazards) == 0
    assert session.issue_certificate("Point-in-time customer revenue", claimed_value=300.0).verdict == Verdict.VERIFIED


# ---------------------------------------------------------------------------
# 4. Duplicate Keys Detector
# ---------------------------------------------------------------------------

def test_duplicate_keys_positive_lookup_and_pk(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame({"order_id": [1, 1, 2], "region_id": [10, 10, 20], "revenue": [100.0, 100.0, 200.0]}),
    )
    session.register_table_contract("orders", primary_key=["order_id"], measure_columns=["revenue"])
    session.register_dataframe(
        "dim_region",
        pd.DataFrame({"region_id": [10, 10, 20], "region_name": ["West", "West-Dup", "East"]}),
    )

    res = session.execute_sql(
        "SELECT SUM(o.revenue) AS total_rev "
        "FROM orders o INNER JOIN dim_region r ON o.region_id = r.region_id"
    )
    dup_hazards = [h for h in res.hazards if h.hazard_type == HazardType.DUPLICATE_KEYS]
    assert len(dup_hazards) == 2
    tables_flagged = {h.metrics["table"] for h in dup_hazards}
    assert tables_flagged == {"orders", "dim_region"}
    for h in dup_hazards:
        assert h.severity == Severity.ERROR
        assert h.witnesses[0].kind == "duplicate_key"
        assert len(h.witnesses[0].sample_rows) >= 1
    assert session.issue_certificate("Regional revenue").verdict == Verdict.REJECT


def test_duplicate_keys_negative_clean_unique(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame({"order_id": [1, 2, 3], "region_id": [10, 10, 20], "revenue": [100.0, 150.0, 200.0]}),
    )
    session.register_table_contract("orders", primary_key=["order_id"], measure_columns=["revenue"])
    session.register_dataframe(
        "dim_region",
        pd.DataFrame({"region_id": [10, 20], "region_name": ["West", "East"]}),
    )

    res = session.execute_sql(
        "SELECT SUM(o.revenue) AS total_rev "
        "FROM orders o INNER JOIN dim_region r ON o.region_id = r.region_id"
    )
    assert res.claim_value == 450.0
    assert len(res.hazards) == 0
    assert session.issue_certificate("Regional revenue", claimed_value=450.0).verdict == Verdict.VERIFIED


# ---------------------------------------------------------------------------
# 5. Grain Mismatch Detector
# ---------------------------------------------------------------------------

def test_grain_mismatch_positive_daily_orders_to_monthly_budget(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "daily_orders",
        pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "customer_id": [10, 10, 10, 20],
                "month": ["2026-01", "2026-01", "2026-01", "2026-01"],
                "sales": [50.0, 60.0, 40.0, 100.0],
            }
        ),
    )
    session.register_dataframe(
        "monthly_budgets",
        pd.DataFrame(
            {
                "customer_id": [10, 20],
                "month": ["2026-01", "2026-01"],
                "budget_amount": [500.0, 300.0],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(o.sales) AS total_sales, SUM(b.budget_amount) AS total_budget "
        "FROM daily_orders o "
        "INNER JOIN monthly_budgets b "
        "ON o.customer_id = b.customer_id AND o.month = b.month"
    )
    gm = [h for h in res.hazards if h.hazard_type == HazardType.GRAIN_MISMATCH]
    assert len(gm) == 1
    assert gm[0].severity == Severity.ERROR
    assert gm[0].metrics["true_coarse_sum"] == 800.0
    assert gm[0].metrics["inflated_sum"] == 1800.0
    assert gm[0].metrics["inflation_delta"] == 1000.0
    assert any(w.kind == "grain_mismatch_key" for w in gm[0].witnesses)
    assert any(w.kind == "coarse_measure_inflation" and w.delta == 1000.0 for w in gm[0].witnesses)
    assert session.issue_certificate("Total monthly budget", claimed_value=1800.0).verdict == Verdict.REJECT


def test_grain_mismatch_negative_clean_rollup_cte(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "daily_orders",
        pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "customer_id": [10, 10, 10, 20],
                "month": ["2026-01", "2026-01", "2026-01", "2026-01"],
                "sales": [50.0, 60.0, 40.0, 100.0],
            }
        ),
    )
    session.register_dataframe(
        "monthly_budgets",
        pd.DataFrame(
            {
                "customer_id": [10, 20],
                "month": ["2026-01", "2026-01"],
                "budget_amount": [500.0, 300.0],
            }
        ),
    )

    res = session.execute_sql(
        "WITH monthly_sales AS ("
        "  SELECT customer_id, month, SUM(sales) AS sales "
        "  FROM daily_orders GROUP BY customer_id, month"
        ") "
        "SELECT SUM(b.budget_amount) AS total_budget "
        "FROM monthly_sales o "
        "INNER JOIN monthly_budgets b "
        "ON o.customer_id = b.customer_id AND o.month = b.month"
    )
    assert res.claim_value == 800.0
    assert len(res.hazards) == 0
    assert session.issue_certificate("Total monthly budget", claimed_value=800.0).verdict == Verdict.VERIFIED


# ---------------------------------------------------------------------------
# 6. Implicit Filter Sensitivity Detector
# ---------------------------------------------------------------------------

def test_filter_sensitivity_positive_strict_boundary(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "amount": [100.0, 100.0, 120.0, 130.0],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(amount) AS large_orders FROM orders WHERE amount > 100"
    )
    fs = [h for h in res.hazards if h.hazard_type == HazardType.FILTER_SENSITIVITY]
    assert len(fs) == 1
    assert fs[0].metrics["probe_kind"] == "strict_boundary"
    assert fs[0].metrics["baseline_value"] == 250.0
    assert fs[0].metrics["counterfactual_value"] == 450.0
    assert fs[0].witnesses[0].kind == "counterfactual_delta"
    assert fs[0].witnesses[0].delta == 200.0
    assert session.issue_certificate("Large orders").verdict == Verdict.REJECT


def test_filter_sensitivity_positive_case_sensitive_like(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "subscriptions",
        pd.DataFrame(
            {
                "sub_id": [1, 2, 3],
                "plan": ["pro-monthly", "Pro-Annual", "basic"],
                "mrr": [50.0, 200.0, 20.0],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(mrr) AS pro_mrr FROM subscriptions WHERE plan LIKE 'pro%'"
    )
    fs = [h for h in res.hazards if h.hazard_type == HazardType.FILTER_SENSITIVITY]
    assert len(fs) == 1
    assert fs[0].metrics["probe_kind"] == "case_sensitive_like"
    assert fs[0].metrics["delta"] == 200.0
    assert session.issue_certificate("Pro MRR").verdict == Verdict.REJECT


def test_filter_sensitivity_positive_implicit_limit(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "orders",
        pd.DataFrame({"order_id": list(range(1, 11)), "amount": [10.0] * 10}),
    )

    res = session.execute_sql("SELECT order_id, amount FROM orders LIMIT 3")
    fs = [h for h in res.hazards if h.hazard_type == HazardType.FILTER_SENSITIVITY]
    assert len(fs) == 1
    assert fs[0].metrics["probe_kind"] == "implicit_limit"
    assert fs[0].metrics["truncated_rows"] == 7
    assert fs[0].severity == Severity.ERROR


def test_filter_sensitivity_negative_clean_predicates(session: ClaimProofSession) -> None:
    session.register_dataframe(
        "subscriptions",
        pd.DataFrame(
            {
                "sub_id": [1, 2, 3],
                "plan": ["pro-monthly", "Pro-Annual", "basic"],
                "mrr": [50.0, 200.0, 20.0],
            }
        ),
    )

    res = session.execute_sql(
        "SELECT SUM(mrr) AS pro_mrr FROM subscriptions WHERE plan ILIKE 'pro%' AND mrr >= 50"
    )
    assert res.claim_value == 250.0
    assert len(res.hazards) == 0
    assert session.issue_certificate("Pro MRR", claimed_value=250.0).verdict == Verdict.VERIFIED
