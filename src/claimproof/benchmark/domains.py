"""Six realistic relational domain schemas for SilentSQL-AgentBench.

Each domain provides 5 tables with domain-authentic names, realistic distributions,
optional seeded traps (nulls, duplicates, SCD2 versions, boundary spikes, mixed case),
and explicit metadata specifications.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from typing import Any

import pandas as pd

from claimproof.runtime import ClaimProofSession


@dataclass(frozen=True)
class DomainSpec:
    """Structural mapping for a realistic relational analytics domain."""

    name: str
    # 1. Fact table (1-side of 1:N child, N-side of coarse target)
    fact_table: str
    fact_pk: str
    fact_fk_entity: str
    fact_fk_lookup: str
    fact_measure: str
    fact_date_col: str
    fact_period_col: str
    fact_status_col: str
    fact_segment_col: str
    # 2. Child detail table (N-side of 1:N join)
    child_table: str
    child_pk: str
    child_measure: str
    # 3. SCD Type-2 dimension table
    scd2_table: str
    scd2_sk: str
    scd2_attr: str
    # 4. Lookup / secondary dimension table (can have duplicate keys or nulls)
    lookup_table: str
    lookup_pk: str
    lookup_attr: str
    lookup_rate_col: str
    # 5. Coarse-grain target / budget / quota table (grain = period_col + segment_col)
    coarse_table: str
    coarse_measure: str
    # Domain values
    segments: tuple[str, ...]
    statuses: tuple[str, ...]
    excluded_status: str
    like_prefix: str
    tiers: tuple[str, ...]
    base_measure_range: tuple[float, float]
    coarse_measure_range: tuple[float, float]
    boundary_threshold: float


DOMAINS: dict[str, DomainSpec] = {
    "ecommerce": DomainSpec(
        name="ecommerce",
        fact_table="orders",
        fact_pk="order_id",
        fact_fk_entity="customer_id",
        fact_fk_lookup="promo_id",
        fact_measure="order_amount",
        fact_date_col="order_date",
        fact_period_col="order_month",
        fact_status_col="order_status",
        fact_segment_col="region",
        child_table="order_items",
        child_pk="item_id",
        child_measure="line_amount",
        scd2_table="customers_scd2",
        scd2_sk="customer_sk",
        scd2_attr="loyalty_tier",
        lookup_table="promotions",
        lookup_pk="promo_id",
        lookup_attr="promo_channel",
        lookup_rate_col="discount_pct",
        coarse_table="monthly_targets",
        coarse_measure="target_revenue",
        segments=("North", "South", "East", "West"),
        statuses=("completed", "shipped", "cancelled"),
        excluded_status="cancelled",
        like_prefix="VIP",
        tiers=("Bronze", "Silver", "Gold", "Platinum"),
        base_measure_range=(40.0, 480.0),
        coarse_measure_range=(15000.0, 45000.0),
        boundary_threshold=200.0,
    ),
    "saas": DomainSpec(
        name="saas",
        fact_table="subscriptions",
        fact_pk="subscription_id",
        fact_fk_entity="account_id",
        fact_fk_lookup="plan_id",
        fact_measure="mrr_amount",
        fact_date_col="billing_date",
        fact_period_col="billing_month",
        fact_status_col="sub_status",
        fact_segment_col="market_segment",
        child_table="invoices",
        child_pk="invoice_id",
        child_measure="invoice_amount",
        scd2_table="accounts_scd2",
        scd2_sk="account_sk",
        scd2_attr="account_tier",
        lookup_table="usage_events",
        lookup_pk="plan_id",
        lookup_attr="plan_family",
        lookup_rate_col="overage_fee",
        coarse_table="plan_quotas",
        coarse_measure="quota_budget",
        segments=("Enterprise", "MidMarket", "SMB", "Startup"),
        statuses=("active", "renewed", "churned"),
        excluded_status="churned",
        like_prefix="ENT",
        tiers=("Starter", "Growth", "Scale", "Enterprise"),
        base_measure_range=(120.0, 2400.0),
        coarse_measure_range=(30000.0, 90000.0),
        boundary_threshold=500.0,
    ),
    "healthcare": DomainSpec(
        name="healthcare",
        fact_table="claims",
        fact_pk="claim_id",
        fact_fk_entity="provider_id",
        fact_fk_lookup="patient_id",
        fact_measure="claim_amount",
        fact_date_col="service_date",
        fact_period_col="service_month",
        fact_status_col="claim_status",
        fact_segment_col="clinic_region",
        child_table="claim_lines",
        child_pk="line_id",
        child_measure="line_cost",
        scd2_table="providers_scd2",
        scd2_sk="provider_sk",
        scd2_attr="network_tier",
        lookup_table="patients",
        lookup_pk="patient_id",
        lookup_attr="coverage_group",
        lookup_rate_col="copay_amount",
        coarse_table="clinic_budgets",
        coarse_measure="budget_amount",
        segments=("Northeast", "Midwest", "Southeast", "Pacific"),
        statuses=("approved", "paid", "denied"),
        excluded_status="denied",
        like_prefix="PPO",
        tiers=("Tier1", "Tier2", "Preferred", "OutOfNet"),
        base_measure_range=(85.0, 1450.0),
        coarse_measure_range=(25000.0, 80000.0),
        boundary_threshold=400.0,
    ),
    "logistics": DomainSpec(
        name="logistics",
        fact_table="shipments",
        fact_pk="shipment_id",
        fact_fk_entity="warehouse_id",
        fact_fk_lookup="carrier_id",
        fact_measure="freight_cost",
        fact_date_col="ship_date",
        fact_period_col="ship_month",
        fact_status_col="shipment_status",
        fact_segment_col="hub_zone",
        child_table="shipment_legs",
        child_pk="leg_id",
        child_measure="leg_cost",
        scd2_table="warehouses_scd2",
        scd2_sk="warehouse_sk",
        scd2_attr="facility_grade",
        lookup_table="carriers",
        lookup_pk="carrier_id",
        lookup_attr="service_class",
        lookup_rate_col="fuel_surcharge",
        coarse_table="region_slas",
        coarse_measure="sla_budget",
        segments=("Central", "Coastal", "Mountain", "Metro"),
        statuses=("delivered", "in_transit", "returned"),
        excluded_status="returned",
        like_prefix="EXP",
        tiers=("Standard", "Priority", "Express", "ColdChain"),
        base_measure_range=(60.0, 920.0),
        coarse_measure_range=(18000.0, 60000.0),
        boundary_threshold=300.0,
    ),
    "fintech": DomainSpec(
        name="fintech",
        fact_table="transactions",
        fact_pk="txn_id",
        fact_fk_entity="merchant_id",
        fact_fk_lookup="account_id",
        fact_measure="txn_amount",
        fact_date_col="txn_date",
        fact_period_col="txn_month",
        fact_status_col="txn_status",
        fact_segment_col="corridor",
        child_table="settlements",
        child_pk="settlement_id",
        child_measure="settled_amount",
        scd2_table="merchants_scd2",
        scd2_sk="merchant_sk",
        scd2_attr="risk_tier",
        lookup_table="accounts",
        lookup_pk="account_id",
        lookup_attr="account_type",
        lookup_rate_col="fee_rate",
        coarse_table="daily_limits",
        coarse_measure="limit_amount",
        segments=("US_DOM", "EU_SEPA", "UK_FPS", "APAC_FX"),
        statuses=("settled", "cleared", "reversed"),
        excluded_status="reversed",
        like_prefix="PRO",
        tiers=("Low", "Medium", "Elevated", "High"),
        base_measure_range=(50.0, 1800.0),
        coarse_measure_range=(40000.0, 120000.0),
        boundary_threshold=600.0,
    ),
    "adtech": DomainSpec(
        name="adtech",
        fact_table="impressions",
        fact_pk="impression_id",
        fact_fk_entity="campaign_id",
        fact_fk_lookup="creative_id",
        fact_measure="ad_spend",
        fact_date_col="event_date",
        fact_period_col="event_month",
        fact_status_col="delivery_status",
        fact_segment_col="channel",
        child_table="conversions",
        child_pk="conversion_id",
        child_measure="conversion_value",
        scd2_table="campaigns_scd2",
        scd2_sk="campaign_sk",
        scd2_attr="bid_tier",
        lookup_table="creatives",
        lookup_pk="creative_id",
        lookup_attr="creative_format",
        lookup_rate_col="cpm_rate",
        coarse_table="channel_budgets",
        coarse_measure="budget_target",
        segments=("Search", "Social", "Video", "Display"),
        statuses=("served", "verified", "invalid"),
        excluded_status="invalid",
        like_prefix="VID",
        tiers=("Auto", "TargetCPA", "MaxConv", "Manual"),
        base_measure_range=(25.0, 650.0),
        coarse_measure_range=(12000.0, 50000.0),
        boundary_threshold=250.0,
    ),
}

DOMAIN_ORDER: tuple[str, ...] = tuple(DOMAINS.keys())


@dataclass
class DataConfig:
    """Configuration for generating a domain dataset with optional seeded traps."""

    n_entities: int = 45
    n_facts: int = 240
    n_lookups: int = 30
    avg_children_per_fact: float = 2.4
    null_lookup_fk_rate: float = 0.0
    null_status_rate: float = 0.0
    duplicate_lookup_rate: float = 0.0
    duplicate_fact_pk_rate: float = 0.0
    scd2_multi_version_rate: float = 0.65
    boundary_spike_rate: float = 0.0
    mixed_case_attr_rate: float = 0.0
    register_contracts: bool = True


def populate_domain(
    session: ClaimProofSession,
    spec: DomainSpec,
    seed: int,
    cfg: DataConfig | None = None,
) -> dict[str, Any]:
    """Deterministically populate all 5 domain tables in DuckDB via ClaimProofSession."""
    rng = random.Random(seed)
    c = cfg or DataConfig()

    months = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]

    # 1. SCD2 dimension table
    scd2_rows: list[dict[str, Any]] = []
    sk = 1
    for eid in range(1, c.n_entities + 1):
        has_history = rng.random() < c.scd2_multi_version_rate
        if has_history:
            t1 = rng.choice(spec.tiers[:2])
            t2 = rng.choice(spec.tiers[2:])
            scd2_rows.append(
                {
                    spec.scd2_sk: sk,
                    spec.fact_fk_entity: eid,
                    spec.scd2_attr: t1,
                    "valid_from": dt.date(2024, 1, 1),
                    "valid_to": dt.date(2025, 3, 15),
                    "is_current": False,
                }
            )
            sk += 1
            scd2_rows.append(
                {
                    spec.scd2_sk: sk,
                    spec.fact_fk_entity: eid,
                    spec.scd2_attr: t2,
                    "valid_from": dt.date(2025, 3, 16),
                    "valid_to": dt.date(2099, 12, 31),
                    "is_current": True,
                }
            )
            sk += 1
        else:
            scd2_rows.append(
                {
                    spec.scd2_sk: sk,
                    spec.fact_fk_entity: eid,
                    spec.scd2_attr: rng.choice(spec.tiers),
                    "valid_from": dt.date(2024, 1, 1),
                    "valid_to": dt.date(2099, 12, 31),
                    "is_current": True,
                }
            )
            sk += 1
    scd2_df = pd.DataFrame(scd2_rows)

    # 2. Lookup table (optionally seeded with duplicate keys and/or mixed-case attributes)
    lookup_rows: list[dict[str, Any]] = []
    for lid in range(1, c.n_lookups + 1):
        if lid <= max(6, c.n_lookups // 3):
            if c.mixed_case_attr_rate > 0 and rng.random() < c.mixed_case_attr_rate:
                attr = f"{spec.like_prefix.lower()}_tier_{lid % 3}"
            else:
                attr = f"{spec.like_prefix}_tier_{lid % 3}"
        else:
            attr = f"STD_tier_{lid % 4}"
        rate = round(rng.uniform(0.02, 0.25), 3)
        lookup_rows.append(
            {
                spec.lookup_pk: lid,
                spec.lookup_attr: attr,
                spec.lookup_rate_col: rate,
            }
        )
        if c.duplicate_lookup_rate > 0 and rng.random() < c.duplicate_lookup_rate:
            # Seed a duplicate lookup key with slightly different rate (realistic ETL staging dup)
            lookup_rows.append(
                {
                    spec.lookup_pk: lid,
                    spec.lookup_attr: attr,
                    spec.lookup_rate_col: round(rate + 0.01, 3),
                }
            )
    lookup_df = pd.DataFrame(lookup_rows)

    # 3. Fact table & 4. Child detail table
    fact_rows: list[dict[str, Any]] = []
    child_rows: list[dict[str, Any]] = []
    child_id = 1
    lo, hi = spec.base_measure_range

    for fid in range(1, c.n_facts + 1):
        m_idx = rng.randrange(len(months))
        period = months[m_idx]
        day = rng.randint(1, 28)
        fdate = dt.date(2025, m_idx + 1, day)
        seg = spec.segments[rng.randrange(len(spec.segments))]
        eid = rng.randint(1, c.n_entities)

        if c.null_lookup_fk_rate > 0 and rng.random() < c.null_lookup_fk_rate:
            lid_val: Any = None
        else:
            lid_val = rng.randint(1, c.n_lookups)

        if c.null_status_rate > 0 and rng.random() < c.null_status_rate:
            status_val: Any = None
        else:
            # ~15% excluded_status, ~85% active statuses
            status_val = (
                spec.excluded_status
                if rng.random() < 0.15
                else rng.choice(spec.statuses[:2])
            )

        if c.boundary_spike_rate > 0 and rng.random() < c.boundary_spike_rate:
            measure = float(spec.boundary_threshold)
        else:
            measure = round(rng.uniform(lo, hi), 2)

        fact_row = {
            spec.fact_pk: fid,
            spec.fact_fk_entity: eid,
            spec.fact_fk_lookup: lid_val,
            spec.fact_date_col: fdate,
            spec.fact_period_col: period,
            spec.fact_segment_col: seg,
            spec.fact_status_col: status_val,
            spec.fact_measure: measure,
        }
        fact_rows.append(fact_row)

        if c.duplicate_fact_pk_rate > 0 and rng.random() < c.duplicate_fact_pk_rate:
            fact_rows.append(dict(fact_row))

        # Child rows (1 to 4 children per fact, summing to roughly fact measure)
        n_ch = max(1, int(round(rng.uniform(1.0, max(1.5, c.avg_children_per_fact * 1.6)))))
        remaining = measure
        for k in range(n_ch):
            if k == n_ch - 1:
                ch_m = round(max(1.0, remaining), 2)
            else:
                part = round(remaining * rng.uniform(0.2, 0.5), 2)
                ch_m = max(1.0, part)
                remaining = max(1.0, remaining - ch_m)
            child_rows.append(
                {
                    spec.child_pk: child_id,
                    spec.fact_pk: fid,
                    spec.child_measure: ch_m,
                    "seq_num": k + 1,
                }
            )
            child_id += 1

    fact_df = pd.DataFrame(fact_rows)
    if fact_df[spec.fact_fk_lookup].isna().any():
        fact_df[spec.fact_fk_lookup] = fact_df[spec.fact_fk_lookup].astype("Int64")
    child_df = pd.DataFrame(child_rows)

    # 5. Coarse-grain target / budget table (grain: period_col + segment_col)
    coarse_rows: list[dict[str, Any]] = []
    clo, chi = spec.coarse_measure_range
    for period in months:
        for seg in spec.segments:
            coarse_rows.append(
                {
                    spec.fact_period_col: period,
                    spec.fact_segment_col: seg,
                    spec.coarse_measure: round(rng.uniform(clo, chi), 2),
                }
            )
    coarse_df = pd.DataFrame(coarse_rows)

    # Materialize tables into DuckDB directly (so setup steps don't pollute the session's ExecutionGraph)
    adapter = session.adapter
    for tbl_name, df in [
        (spec.fact_table, fact_df),
        (spec.child_table, child_df),
        (spec.scd2_table, scd2_df),
        (spec.lookup_table, lookup_df),
        (spec.coarse_table, coarse_df),
    ]:
        tmp_name = f"__seed_{tbl_name}"
        adapter.register_dataframe(tmp_name, df)
        adapter.execute_ddl(f"CREATE OR REPLACE TABLE {tbl_name} AS SELECT * FROM {tmp_name}")

    # Also create a small blocklist table with a NULL row for NOT IN traps
    block_ids = [1, 2, 3, None] if c.null_lookup_fk_rate > 0 else [1, 2, 3]
    block_df = pd.DataFrame({spec.lookup_pk: pd.Series(block_ids, dtype="Int64")})
    adapter.register_dataframe("__seed_blocklist", block_df)
    adapter.execute_ddl(f"CREATE OR REPLACE TABLE blocked_{spec.lookup_table} AS SELECT * FROM __seed_blocklist")

    if c.register_contracts:
        session.register_table_contract(
            table_name=spec.fact_table,
            primary_key=[spec.fact_pk],
            grain_columns=[spec.fact_pk],
            measure_columns=[spec.fact_measure],
        )
        session.register_table_contract(
            table_name=spec.child_table,
            primary_key=[spec.child_pk],
            grain_columns=[spec.child_pk],
            measure_columns=[spec.child_measure],
        )
        session.register_table_contract(
            table_name=spec.scd2_table,
            primary_key=[spec.scd2_sk],
            grain_columns=[spec.scd2_sk],
            scd2_columns=["valid_from", "valid_to", "is_current"],
        )
        session.register_table_contract(
            table_name=spec.lookup_table,
            primary_key=[spec.lookup_pk],
            grain_columns=[spec.lookup_pk],
            measure_columns=[spec.lookup_rate_col],
        )
        session.register_table_contract(
            table_name=spec.coarse_table,
            primary_key=[spec.fact_period_col, spec.fact_segment_col],
            grain_columns=[spec.fact_period_col, spec.fact_segment_col],
            measure_columns=[spec.coarse_measure],
        )

    return {
        "n_facts": len(fact_df),
        "n_children": len(child_df),
        "n_scd2": len(scd2_df),
        "n_lookups": len(lookup_df),
        "n_coarse": len(coarse_df),
    }
