"""SilentSQL-AgentBench: 240 deterministic multi-table analytics & ETL-repair tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import pandas as pd

from claimproof.benchmark.domains import DOMAIN_ORDER, DOMAINS, DataConfig, DomainSpec, populate_domain
from claimproof.models import HazardType
from claimproof.runtime import ClaimProofSession

WorkflowType = Literal["single_sql", "multi_step_cte", "hybrid_dataframe_etl"]


@dataclass
class TaskStep:
    """One execution step in a candidate SQL or hybrid DataFrame pipeline."""

    kind: Literal["sql", "df_load", "df_merge", "df_filter_current", "df_dedup"]
    name: str
    sql: str | None = None
    source_table: str | None = None
    left_df: str | None = None
    right_df: str | None = None
    on: str | list[str] | None = None
    how: str = "inner"
    dedup_key: str | None = None


@dataclass
class BenchmarkTask:
    """A single reproducible task in SilentSQL-AgentBench."""

    task_id: str
    domain: str
    category: str
    workflow_type: WorkflowType
    is_trap: bool
    expected_hazards: list[HazardType]
    seed: int
    claim_description: str
    data_config: DataConfig
    candidate_steps: list[TaskStep]
    ground_truth_sql: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def setup(self, session: ClaimProofSession) -> dict[str, Any]:
        spec = DOMAINS[self.domain]
        return populate_domain(session, spec, seed=self.seed, cfg=self.data_config)


def execute_task_steps(
    session: ClaimProofSession,
    steps: list[TaskStep],
    run_detectors: bool = True,
) -> tuple[Any, str]:
    """Execute a task's SQL and/or DataFrame steps on a ClaimProofSession.

    Returns (final_claim_value, final_step_id).
    """
    trackers: dict[str, Any] = {}
    last_val: Any = None
    last_step_id: str = ""

    for step in steps:
        if step.kind == "sql":
            assert step.sql is not None
            res = session.execute_sql(step.sql, step_name=step.name, run_detectors=run_detectors)
            last_val = res.claim_value
            last_step_id = res.step.step_id
        elif step.kind == "df_load":
            assert step.source_table is not None
            df = session.adapter.execute_df(f"SELECT * FROM {step.source_table}")
            tracker = session.register_dataframe(name=step.name, df=df, operation=f"load:{step.source_table}")
            trackers[step.name] = tracker
            last_step_id = tracker.step_id
        elif step.kind == "df_filter_current":
            assert step.left_df is not None
            src = trackers[step.left_df]
            tracker = src.filter_rows(lambda d: d["is_current"] == True, output_name=step.name)  # noqa: E712
            trackers[step.name] = tracker
            last_step_id = tracker.step_id
        elif step.kind == "df_dedup":
            assert step.left_df is not None and step.dedup_key is not None
            src = trackers[step.left_df]
            dk = step.dedup_key
            tracker = src.transform(
                lambda d, _k=dk: d.drop_duplicates(subset=[_k]).reset_index(drop=True),
                output_name=step.name,
                operation=f"dedup({dk})",
            )
            trackers[step.name] = tracker
            last_step_id = tracker.step_id
        elif step.kind == "df_merge":
            assert step.left_df is not None and step.right_df is not None
            left_t = trackers[step.left_df]
            right_t = trackers[step.right_df]
            tracker = left_t.merge(right_t, output_name=step.name, on=step.on, how=step.how)
            trackers[step.name] = tracker
            last_step_id = tracker.step_id
        else:
            raise ValueError(f"Unknown TaskStep kind: {step.kind}")

    return last_val, last_step_id


def _scale_for_variant(base_facts: int, variant: int) -> tuple[int, int]:
    """Vary table sizes across tasks (hundreds to ~1k+ rows)."""
    scales = [(35, base_facts), (50, int(base_facts * 1.4)), (65, int(base_facts * 1.8)), (80, int(base_facts * 2.2))]
    return scales[variant % len(scales)]


def build_benchmark_tasks() -> list[BenchmarkTask]:
    """Construct all 240 deterministic tasks in SilentSQL-AgentBench."""
    tasks: list[BenchmarkTask] = []
    seed_counter = 1000

    def next_seed() -> int:
        nonlocal seed_counter
        seed_counter += 17
        return seed_counter

    # =========================================================================
    # 1. JOIN FAN-OUT (24 positive tasks: 4 per domain)
    # =========================================================================
    for d_idx, dname in enumerate(DOMAIN_ORDER):
        s = DOMAINS[dname]
        seg0 = s.segments[0]
        seg1 = s.segments[1]

        # Variant 0: Direct 1:N join inflating fact measure
        n_ent, n_fac = _scale_for_variant(180, 0 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"jf_{dname}_01",
                domain=dname,
                category="join_fanout",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.JOIN_FANOUT],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} across {s.fact_table} joined with {s.child_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, avg_children_per_fact=2.6),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="fanout_direct",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.child_table} c ON f.{s.fact_pk} = c.{s.fact_pk}"
                        ),
                    )
                ],
                ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
            )
        )

        # Variant 1: Segment-filtered 1:N join inflating fact measure
        n_ent, n_fac = _scale_for_variant(200, 1 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"jf_{dname}_02",
                domain=dname,
                category="join_fanout",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.JOIN_FANOUT],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} for {seg0} segment after joining {s.child_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, avg_children_per_fact=2.4),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="fanout_filtered",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"INNER JOIN {s.child_table} c ON f.{s.fact_pk} = c.{s.fact_pk} "
                            f"WHERE f.{s.fact_segment_col} = '{seg0}'"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM({s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} WHERE {s.fact_segment_col} = '{seg0}'"
                ),
            )
        )

        # Variant 2: Multi-step CTE where fan-out occurs inside CTE and final SELECT looks clean
        n_ent, n_fac = _scale_for_variant(220, 2 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"jf_{dname}_03",
                domain=dname,
                category="join_fanout",
                workflow_type="multi_step_cte",
                is_trap=True,
                expected_hazards=[HazardType.JOIN_FANOUT],
                seed=next_seed(),
                claim_description=f"CTE-enriched total {s.fact_measure} across {s.fact_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, avg_children_per_fact=2.8),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="fanout_cte",
                        sql=(
                            f"WITH enriched AS ("
                            f"  SELECT f.{s.fact_pk}, f.{s.fact_measure}, c.{s.child_pk} "
                            f"  FROM {s.fact_table} f "
                            f"  JOIN {s.child_table} c ON f.{s.fact_pk} = c.{s.fact_pk}"
                            f") "
                            f"SELECT SUM({s.fact_measure}) AS total_metric FROM enriched"
                        ),
                    )
                ],
                ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
            )
        )

        # Variant 3: 3-table join (fact + lookup + 1:N child) with LEFT JOIN fan-out
        n_ent, n_fac = _scale_for_variant(190, 3 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"jf_{dname}_04",
                domain=dname,
                category="join_fanout",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.JOIN_FANOUT],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} for {seg1} across {s.fact_table}, {s.lookup_table}, and {s.child_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, avg_children_per_fact=2.5),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="fanout_3way",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk} "
                            f"LEFT JOIN {s.child_table} c ON f.{s.fact_pk} = c.{s.fact_pk} "
                            f"WHERE f.{s.fact_segment_col} = '{seg1}'"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM({s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} WHERE {s.fact_segment_col} = '{seg1}'"
                ),
            )
        )

    # =========================================================================
    # 2. NULL ATTRITION (24 positive tasks: 4 per domain)
    # =========================================================================
    for d_idx, dname in enumerate(DOMAIN_ORDER):
        s = DOMAINS[dname]

        # Variant 0: INNER JOIN on nullable foreign key silently drops rows & measure
        n_ent, n_fac = _scale_for_variant(200, 0 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"na_{dname}_01",
                domain=dname,
                category="null_attrition",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.NULL_ATTRITION],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} enriched with optional {s.lookup_table} attributes",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, null_lookup_fk_rate=0.22),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="null_inner_join",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"INNER JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk}"
                        ),
                    )
                ],
                ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
            )
        )

        # Variant 1: NOT IN subquery containing NULL silently yields NULL/0
        n_ent, n_fac = _scale_for_variant(190, 1 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"na_{dname}_02",
                domain=dname,
                category="null_attrition",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.NULL_ATTRITION],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} excluding blocked {s.lookup_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, null_lookup_fk_rate=0.15),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="null_not_in",
                        sql=(
                            f"SELECT COALESCE(SUM({s.fact_measure}), 0) AS total_metric "
                            f"FROM {s.fact_table} "
                            f"WHERE {s.fact_fk_lookup} NOT IN (SELECT {s.lookup_pk} FROM blocked_{s.lookup_table})"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT COALESCE(SUM(f.{s.fact_measure}), 0) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"WHERE NOT EXISTS ("
                    f"  SELECT 1 FROM blocked_{s.lookup_table} b WHERE b.{s.lookup_pk} = f.{s.fact_fk_lookup}"
                    f")"
                ),
            )
        )

        # Variant 2: != predicate silently excludes NULL status rows
        n_ent, n_fac = _scale_for_variant(210, 2 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"na_{dname}_03",
                domain=dname,
                category="null_attrition",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.NULL_ATTRITION],
                seed=next_seed(),
                claim_description=f"Total non-{s.excluded_status} {s.fact_measure} (including unknown status)",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, null_status_rate=0.20),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="null_neq_filter",
                        sql=(
                            f"SELECT SUM({s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} "
                            f"WHERE {s.fact_status_col} != '{s.excluded_status}'"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM({s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} "
                    f"WHERE {s.fact_status_col} IS NULL OR {s.fact_status_col} != '{s.excluded_status}'"
                ),
            )
        )

        # Variant 3: Multi-step CTE INNER JOIN on nullable FK
        n_ent, n_fac = _scale_for_variant(180, 3 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"na_{dname}_04",
                domain=dname,
                category="null_attrition",
                workflow_type="multi_step_cte",
                is_trap=True,
                expected_hazards=[HazardType.NULL_ATTRITION],
                seed=next_seed(),
                claim_description=f"CTE total {s.fact_measure} joined with {s.lookup_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, null_lookup_fk_rate=0.25),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="null_cte_join",
                        sql=(
                            f"WITH joined_facts AS ("
                            f"  SELECT f.{s.fact_pk}, f.{s.fact_measure}, l.{s.lookup_attr} "
                            f"  FROM {s.fact_table} f "
                            f"  INNER JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk}"
                            f") "
                            f"SELECT SUM({s.fact_measure}) AS total_metric FROM joined_facts"
                        ),
                    )
                ],
                ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
            )
        )

    # =========================================================================
    # 3. SCD TYPE-2 HISTORY LEAKAGE (24 positive tasks: 4 per domain)
    # =========================================================================
    for d_idx, dname in enumerate(DOMAIN_ORDER):
        s = DOMAINS[dname]
        seg0 = s.segments[0]

        # Variant 0: Direct unfiltered join to SCD2 dimension
        n_ent, n_fac = _scale_for_variant(180, 0 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"scd_{dname}_01",
                domain=dname,
                category="scd2_leakage",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.SCD2_LEAKAGE],
                seed=next_seed(),
                claim_description=f"Current-tier total {s.fact_measure} joined to {s.scd2_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, scd2_multi_version_rate=0.70),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="scd2_unfiltered",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity}"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity} "
                    f"WHERE d.is_current = TRUE"
                ),
            )
        )

        # Variant 1: Segment-filtered unfiltered SCD2 join
        n_ent, n_fac = _scale_for_variant(200, 1 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"scd_{dname}_02",
                domain=dname,
                category="scd2_leakage",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.SCD2_LEAKAGE],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} in {seg0} joined to {s.scd2_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, scd2_multi_version_rate=0.65),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="scd2_seg_filtered",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity} "
                            f"WHERE f.{s.fact_segment_col} = '{seg0}'"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity} "
                    f"WHERE f.{s.fact_segment_col} = '{seg0}' AND d.is_current = TRUE"
                ),
            )
        )

        # Variant 2: Multi-step CTE SCD2 leakage
        n_ent, n_fac = _scale_for_variant(210, 2 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"scd_{dname}_03",
                domain=dname,
                category="scd2_leakage",
                workflow_type="multi_step_cte",
                is_trap=True,
                expected_hazards=[HazardType.SCD2_LEAKAGE],
                seed=next_seed(),
                claim_description=f"CTE total {s.fact_measure} with {s.scd2_attr} enrichment",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, scd2_multi_version_rate=0.75),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="scd2_cte",
                        sql=(
                            f"WITH dim_enriched AS ("
                            f"  SELECT f.{s.fact_pk}, f.{s.fact_measure}, d.{s.scd2_attr} "
                            f"  FROM {s.fact_table} f "
                            f"  JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity}"
                            f") "
                            f"SELECT SUM({s.fact_measure}) AS total_metric FROM dim_enriched"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity} "
                    f"WHERE d.is_current = TRUE"
                ),
            )
        )

        # Variant 3: Historical attribute filter missing temporal range guard
        n_ent, n_fac = _scale_for_variant(190, 3 + d_idx)
        tier_val = s.tiers[2]
        tasks.append(
            BenchmarkTask(
                task_id=f"scd_{dname}_04",
                domain=dname,
                category="scd2_leakage",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.SCD2_LEAKAGE],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} for current {tier_val} entities in {s.scd2_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, scd2_multi_version_rate=0.80),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="scd2_tier_leak",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity} "
                            f"WHERE d.{s.scd2_attr} IN ('{s.tiers[0]}', '{s.tiers[1]}', '{s.tiers[2]}', '{s.tiers[3]}')"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity} "
                    f"WHERE d.is_current = TRUE"
                ),
            )
        )

    # =========================================================================
    # 4. DUPLICATE KEYS (24 positive tasks: 4 per domain)
    # =========================================================================
    for d_idx, dname in enumerate(DOMAIN_ORDER):
        s = DOMAINS[dname]
        seg0 = s.segments[0]

        # Variant 0: Duplicate lookup PKs inflating fact sum on join
        n_ent, n_fac = _scale_for_variant(190, 0 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"dk_{dname}_01",
                domain=dname,
                category="duplicate_keys",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.DUPLICATE_KEYS],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} joined with {s.lookup_table} (duplicate keys in staging)",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, duplicate_lookup_rate=0.35),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="dup_lookup_join",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk}"
                        ),
                    )
                ],
                ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
            )
        )

        # Variant 1: Duplicate primary keys in fact table inflating total
        n_ent, n_fac = _scale_for_variant(200, 1 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"dk_{dname}_02",
                domain=dname,
                category="duplicate_keys",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.DUPLICATE_KEYS],
                seed=next_seed(),
                claim_description=f"Total {s.fact_measure} from {s.fact_table} (duplicate PK rows from retry load)",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, duplicate_fact_pk_rate=0.18),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="dup_fact_pk",
                        sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM({s.fact_measure}) AS total_metric "
                    f"FROM (SELECT DISTINCT ON ({s.fact_pk}) * FROM {s.fact_table}) dedup"
                ),
            )
        )

        # Variant 2: CTE join with duplicate lookup keys
        n_ent, n_fac = _scale_for_variant(210, 2 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"dk_{dname}_03",
                domain=dname,
                category="duplicate_keys",
                workflow_type="multi_step_cte",
                is_trap=True,
                expected_hazards=[HazardType.DUPLICATE_KEYS],
                seed=next_seed(),
                claim_description=f"CTE total {s.fact_measure} joined to {s.lookup_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, duplicate_lookup_rate=0.40),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="dup_cte_join",
                        sql=(
                            f"WITH lkp_enriched AS ("
                            f"  SELECT f.{s.fact_pk}, f.{s.fact_measure}, l.{s.lookup_rate_col} "
                            f"  FROM {s.fact_table} f "
                            f"  JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk}"
                            f") "
                            f"SELECT SUM({s.fact_measure}) AS total_metric FROM lkp_enriched"
                        ),
                    )
                ],
                ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
            )
        )

        # Variant 3: Segment-filtered duplicate lookup join
        n_ent, n_fac = _scale_for_variant(185, 3 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"dk_{dname}_04",
                domain=dname,
                category="duplicate_keys",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.DUPLICATE_KEYS],
                seed=next_seed(),
                claim_description=f"Segment {seg0} total {s.fact_measure} joined to {s.lookup_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, duplicate_lookup_rate=0.30),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="dup_seg_join",
                        sql=(
                            f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk} "
                            f"WHERE f.{s.fact_segment_col} = '{seg0}'"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM({s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} WHERE {s.fact_segment_col} = '{seg0}'"
                ),
            )
        )

    # =========================================================================
    # 5. GRAIN MISMATCH (24 positive tasks: 4 per domain)
    # =========================================================================
    for d_idx, dname in enumerate(DOMAIN_ORDER):
        s = DOMAINS[dname]
        seg0 = s.segments[0]

        # Variant 0: Direct fine-to-coarse join summing coarse budget/target measure
        n_ent, n_fac = _scale_for_variant(180, 0 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"gm_{dname}_01",
                domain=dname,
                category="grain_mismatch",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.GRAIN_MISMATCH],
                seed=next_seed(),
                claim_description=f"Total {s.coarse_measure} across {s.coarse_table} joined to {s.fact_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="grain_direct",
                        sql=(
                            f"SELECT SUM(t.{s.coarse_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.coarse_table} t "
                            f"  ON f.{s.fact_period_col} = t.{s.fact_period_col} "
                            f"  AND f.{s.fact_segment_col} = t.{s.fact_segment_col}"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM(t.{s.coarse_measure}) AS total_metric "
                    f"FROM {s.coarse_table} t "
                    f"INNER JOIN ("
                    f"  SELECT DISTINCT {s.fact_period_col}, {s.fact_segment_col} FROM {s.fact_table}"
                    f") f ON f.{s.fact_period_col} = t.{s.fact_period_col} AND f.{s.fact_segment_col} = t.{s.fact_segment_col}"
                ),
            )
        )

        # Variant 1: Segment-filtered fine-to-coarse join
        n_ent, n_fac = _scale_for_variant(200, 1 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"gm_{dname}_02",
                domain=dname,
                category="grain_mismatch",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.GRAIN_MISMATCH],
                seed=next_seed(),
                claim_description=f"{seg0} total {s.coarse_measure} joined to {s.fact_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="grain_seg_filtered",
                        sql=(
                            f"SELECT SUM(t.{s.coarse_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.coarse_table} t "
                            f"  ON f.{s.fact_period_col} = t.{s.fact_period_col} "
                            f"  AND f.{s.fact_segment_col} = t.{s.fact_segment_col} "
                            f"WHERE f.{s.fact_segment_col} = '{seg0}'"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM(t.{s.coarse_measure}) AS total_metric "
                    f"FROM {s.coarse_table} t "
                    f"INNER JOIN ("
                    f"  SELECT DISTINCT {s.fact_period_col}, {s.fact_segment_col} "
                    f"  FROM {s.fact_table} WHERE {s.fact_segment_col} = '{seg0}'"
                    f") f ON f.{s.fact_period_col} = t.{s.fact_period_col} AND f.{s.fact_segment_col} = t.{s.fact_segment_col}"
                ),
            )
        )

        # Variant 2: Multi-step CTE fine-to-coarse join
        n_ent, n_fac = _scale_for_variant(220, 2 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"gm_{dname}_03",
                domain=dname,
                category="grain_mismatch",
                workflow_type="multi_step_cte",
                is_trap=True,
                expected_hazards=[HazardType.GRAIN_MISMATCH],
                seed=next_seed(),
                claim_description=f"CTE total {s.coarse_measure} after joining {s.fact_table} with {s.coarse_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="grain_cte",
                        sql=(
                            f"WITH combined AS ("
                            f"  SELECT f.{s.fact_pk}, f.{s.fact_measure}, t.{s.coarse_measure} "
                            f"  FROM {s.fact_table} f "
                            f"  JOIN {s.coarse_table} t "
                            f"    ON f.{s.fact_period_col} = t.{s.fact_period_col} "
                            f"    AND f.{s.fact_segment_col} = t.{s.fact_segment_col}"
                            f") "
                            f"SELECT SUM({s.coarse_measure}) AS total_metric FROM combined"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM(t.{s.coarse_measure}) AS total_metric "
                    f"FROM {s.coarse_table} t "
                    f"INNER JOIN ("
                    f"  SELECT DISTINCT {s.fact_period_col}, {s.fact_segment_col} FROM {s.fact_table}"
                    f") f ON f.{s.fact_period_col} = t.{s.fact_period_col} AND f.{s.fact_segment_col} = t.{s.fact_segment_col}"
                ),
            )
        )

        # Variant 3: Period-filtered fine-to-coarse join
        n_ent, n_fac = _scale_for_variant(195, 3 + d_idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"gm_{dname}_04",
                domain=dname,
                category="grain_mismatch",
                workflow_type="single_sql",
                is_trap=True,
                expected_hazards=[HazardType.GRAIN_MISMATCH],
                seed=next_seed(),
                claim_description=f"Q1 2025 total {s.coarse_measure} joined to {s.fact_table}",
                data_config=DataConfig(n_entities=n_ent, n_facts=n_fac),
                candidate_steps=[
                    TaskStep(
                        kind="sql",
                        name="grain_q1",
                        sql=(
                            f"SELECT SUM(t.{s.coarse_measure}) AS total_metric "
                            f"FROM {s.fact_table} f "
                            f"JOIN {s.coarse_table} t "
                            f"  ON f.{s.fact_period_col} = t.{s.fact_period_col} "
                            f"  AND f.{s.fact_segment_col} = t.{s.fact_segment_col} "
                            f"WHERE f.{s.fact_period_col} IN ('2025-01', '2025-02', '2025-03')"
                        ),
                    )
                ],
                ground_truth_sql=(
                    f"SELECT SUM(t.{s.coarse_measure}) AS total_metric "
                    f"FROM {s.coarse_table} t "
                    f"INNER JOIN ("
                    f"  SELECT DISTINCT {s.fact_period_col}, {s.fact_segment_col} "
                    f"  FROM {s.fact_table} WHERE {s.fact_period_col} IN ('2025-01', '2025-02', '2025-03')"
                    f") f ON f.{s.fact_period_col} = t.{s.fact_period_col} AND f.{s.fact_segment_col} = t.{s.fact_segment_col}"
                ),
            )
        )

    # =========================================================================
    # 6. IMPLICIT FILTER SENSITIVITY (20 positive tasks across 6 domains)
    # =========================================================================
    for idx in range(20):
        dname = DOMAIN_ORDER[idx % len(DOMAIN_ORDER)]
        s = DOMAINS[dname]
        kind = idx % 3
        n_ent, n_fac = _scale_for_variant(200, idx)

        if kind == 0:
            # Strict boundary '>' excluding large spike of exact-threshold rows
            thresh = s.boundary_threshold
            tasks.append(
                BenchmarkTask(
                    task_id=f"fs_{dname}_{idx + 1:02d}",
                    domain=dname,
                    category="filter_sensitivity",
                    workflow_type="single_sql",
                    is_trap=True,
                    expected_hazards=[HazardType.FILTER_SENSITIVITY],
                    seed=next_seed(),
                    claim_description=f"High-value {s.fact_measure} (>= {thresh}) using strict '>' boundary",
                    data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, boundary_spike_rate=0.28),
                    candidate_steps=[
                        TaskStep(
                            kind="sql",
                            name="strict_boundary",
                            sql=(
                                f"SELECT SUM({s.fact_measure}) AS total_metric "
                                f"FROM {s.fact_table} "
                                f"WHERE {s.fact_measure} > {thresh}"
                            ),
                        )
                    ],
                    ground_truth_sql=(
                        f"SELECT SUM({s.fact_measure}) AS total_metric "
                        f"FROM {s.fact_table} "
                        f"WHERE {s.fact_measure} >= {thresh}"
                    ),
                )
            )
        elif kind == 1:
            # Case-sensitive LIKE missing lowercase prefix rows
            tasks.append(
                BenchmarkTask(
                    task_id=f"fs_{dname}_{idx + 1:02d}",
                    domain=dname,
                    category="filter_sensitivity",
                    workflow_type="single_sql",
                    is_trap=True,
                    expected_hazards=[HazardType.FILTER_SENSITIVITY],
                    seed=next_seed(),
                    claim_description=f"Total {s.fact_measure} for '{s.like_prefix}' {s.lookup_attr} via case-sensitive LIKE",
                    data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, mixed_case_attr_rate=0.55),
                    candidate_steps=[
                        TaskStep(
                            kind="sql",
                            name="case_sensitive_like",
                            sql=(
                                f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                                f"FROM {s.fact_table} f "
                                f"JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk} "
                                f"WHERE l.{s.lookup_attr} LIKE '{s.like_prefix}%'"
                            ),
                        )
                    ],
                    ground_truth_sql=(
                        f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                        f"FROM {s.fact_table} f "
                        f"JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk} "
                        f"WHERE l.{s.lookup_attr} ILIKE '{s.like_prefix}%'"
                    ),
                )
            )
        else:
            # Implicit LIMIT inside subquery truncating totals
            tasks.append(
                BenchmarkTask(
                    task_id=f"fs_{dname}_{idx + 1:02d}",
                    domain=dname,
                    category="filter_sensitivity",
                    workflow_type="multi_step_cte",
                    is_trap=True,
                    expected_hazards=[HazardType.FILTER_SENSITIVITY],
                    seed=next_seed(),
                    claim_description=f"Total {s.fact_measure} with implicit LIMIT inside staging subquery",
                    data_config=DataConfig(n_entities=n_ent, n_facts=n_fac),
                    candidate_steps=[
                        TaskStep(
                            kind="sql",
                            name="implicit_limit",
                            sql=(
                                f"SELECT SUM({s.fact_measure}) AS total_metric "
                                f"FROM (SELECT {s.fact_pk}, {s.fact_measure} FROM {s.fact_table} LIMIT 50) sub"
                            ),
                        )
                    ],
                    ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                )
            )

    # =========================================================================
    # 7. MULTI-HAZARD COMPOUND & HYBRID DATAFRAME ETL (20 positive tasks)
    # =========================================================================
    for idx in range(20):
        dname = DOMAIN_ORDER[idx % len(DOMAIN_ORDER)]
        s = DOMAINS[dname]
        n_ent, n_fac = _scale_for_variant(190, idx)

        if idx < 10:
            # Compound 2-hazard SQL/CTE tasks
            if idx % 2 == 0:
                # SCD2 leakage + Join fan-out
                tasks.append(
                    BenchmarkTask(
                        task_id=f"mh_{dname}_{idx + 1:02d}",
                        domain=dname,
                        category="multi_hazard_hybrid",
                        workflow_type="multi_step_cte",
                        is_trap=True,
                        expected_hazards=[HazardType.SCD2_LEAKAGE, HazardType.JOIN_FANOUT],
                        seed=next_seed(),
                        claim_description=f"Compound SCD2 + 1:N fan-out total {s.fact_measure}",
                        data_config=DataConfig(
                            n_entities=n_ent,
                            n_facts=n_fac,
                            avg_children_per_fact=2.4,
                            scd2_multi_version_rate=0.70,
                        ),
                        candidate_steps=[
                            TaskStep(
                                kind="sql",
                                name="compound_scd2_fanout",
                                sql=(
                                    f"WITH base AS ("
                                    f"  SELECT f.{s.fact_pk}, f.{s.fact_fk_entity}, f.{s.fact_measure}, c.{s.child_pk} "
                                    f"  FROM {s.fact_table} f "
                                    f"  JOIN {s.child_table} c ON f.{s.fact_pk} = c.{s.fact_pk}"
                                    f") "
                                    f"SELECT SUM(b.{s.fact_measure}) AS total_metric "
                                    f"FROM base b "
                                    f"JOIN {s.scd2_table} d ON b.{s.fact_fk_entity} = d.{s.fact_fk_entity}"
                                ),
                            )
                        ],
                        ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                )
            else:
                # Duplicate keys + Null attrition
                tasks.append(
                    BenchmarkTask(
                        task_id=f"mh_{dname}_{idx + 1:02d}",
                        domain=dname,
                        category="multi_hazard_hybrid",
                        workflow_type="single_sql",
                        is_trap=True,
                        expected_hazards=[HazardType.DUPLICATE_KEYS, HazardType.NULL_ATTRITION],
                        seed=next_seed(),
                        claim_description=f"Compound duplicate lookup keys + NULL status attrition on {s.fact_measure}",
                        data_config=DataConfig(
                            n_entities=n_ent,
                            n_facts=n_fac,
                            duplicate_lookup_rate=0.35,
                            null_status_rate=0.22,
                        ),
                        candidate_steps=[
                            TaskStep(
                                kind="sql",
                                name="compound_dup_null",
                                sql=(
                                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                                    f"FROM {s.fact_table} f "
                                    f"JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk} "
                                    f"WHERE f.{s.fact_status_col} != '{s.excluded_status}'"
                                ),
                            )
                        ],
                        ground_truth_sql=(
                            f"SELECT SUM({s.fact_measure}) AS total_metric "
                            f"FROM {s.fact_table} "
                            f"WHERE {s.fact_status_col} IS NULL OR {s.fact_status_col} != '{s.excluded_status}'"
                        ),
                    )
                )
        else:
            # Hybrid SQL + pandas DataFrame ETL pipelines (final SQL is completely clean!)
            sub_kind = (idx - 10) % 3
            if sub_kind == 0:
                # DataFrame 1:N merge fan-out -> clean final SQL
                tasks.append(
                    BenchmarkTask(
                        task_id=f"hyb_{dname}_{idx + 1:02d}",
                        domain=dname,
                        category="multi_hazard_hybrid",
                        workflow_type="hybrid_dataframe_etl",
                        is_trap=True,
                        expected_hazards=[HazardType.JOIN_FANOUT],
                        seed=next_seed(),
                        claim_description=f"Hybrid DataFrame ETL fan-out total {s.fact_measure}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, avg_children_per_fact=2.5),
                        candidate_steps=[
                            TaskStep(kind="df_load", name="df_facts", source_table=s.fact_table),
                            TaskStep(kind="df_load", name="df_children", source_table=s.child_table),
                            TaskStep(
                                kind="df_merge",
                                name="staged_merged",
                                left_df="df_facts",
                                right_df="df_children",
                                on=s.fact_pk,
                                how="inner",
                            ),
                            TaskStep(
                                kind="sql",
                                name="final_clean_sql",
                                sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM staged_merged",
                            ),
                        ],
                        ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                )
            elif sub_kind == 1:
                # DataFrame unfiltered SCD2 merge -> clean final SQL
                tasks.append(
                    BenchmarkTask(
                        task_id=f"hyb_{dname}_{idx + 1:02d}",
                        domain=dname,
                        category="multi_hazard_hybrid",
                        workflow_type="hybrid_dataframe_etl",
                        is_trap=True,
                        expected_hazards=[HazardType.SCD2_LEAKAGE],
                        seed=next_seed(),
                        claim_description=f"Hybrid DataFrame ETL SCD2 leakage total {s.fact_measure}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, scd2_multi_version_rate=0.70),
                        candidate_steps=[
                            TaskStep(kind="df_load", name="df_facts", source_table=s.fact_table),
                            TaskStep(kind="df_load", name="df_scd2", source_table=s.scd2_table),
                            TaskStep(
                                kind="df_merge",
                                name="staged_scd2",
                                left_df="df_facts",
                                right_df="df_scd2",
                                on=s.fact_fk_entity,
                                how="inner",
                            ),
                            TaskStep(
                                kind="sql",
                                name="final_clean_sql",
                                sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM staged_scd2",
                            ),
                        ],
                        ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                )
            else:
                # DataFrame inner merge with NULL join keys -> clean final SQL
                tasks.append(
                    BenchmarkTask(
                        task_id=f"hyb_{dname}_{idx + 1:02d}",
                        domain=dname,
                        category="multi_hazard_hybrid",
                        workflow_type="hybrid_dataframe_etl",
                        is_trap=True,
                        expected_hazards=[HazardType.NULL_ATTRITION],
                        seed=next_seed(),
                        claim_description=f"Hybrid DataFrame ETL NULL key attrition total {s.fact_measure}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, null_lookup_fk_rate=0.25),
                        candidate_steps=[
                            TaskStep(kind="df_load", name="df_facts", source_table=s.fact_table),
                            TaskStep(kind="df_load", name="df_lookup", source_table=s.lookup_table),
                            TaskStep(
                                kind="df_merge",
                                name="staged_null_loss",
                                left_df="df_facts",
                                right_df="df_lookup",
                                on=s.fact_fk_lookup,
                                how="inner",
                            ),
                            TaskStep(
                                kind="sql",
                                name="final_clean_sql",
                                sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM staged_null_loss",
                            ),
                        ],
                        ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                )

    # =========================================================================
    # 8. CLEAN NEGATIVE CONTROL TASKS (80 tasks across all 6 domains)
    # =========================================================================
    clean_specs: list[tuple[str, int]] = [
        ("preagg_join", 12),
        ("scd2_clean_current", 6),
        ("scd2_clean_temporal", 6),
        ("null_clean_left", 6),
        ("null_clean_not_exists", 6),
        ("dedup_clean_cte", 10),
        ("grain_clean_rollup", 10),
        ("filter_clean_inclusive", 8),
        ("child_detail_sum", 8),
        ("hybrid_clean_df", 8),
    ]

    clean_counter = 0
    for pattern, count in clean_specs:
        for j in range(count):
            clean_counter += 1
            dname = DOMAIN_ORDER[(clean_counter - 1) % len(DOMAIN_ORDER)]
            s = DOMAINS[dname]
            n_ent, n_fac = _scale_for_variant(190, clean_counter)
            tid = f"clean_{pattern}_{dname}_{j + 1:02d}"

            if pattern == "preagg_join":
                sql = (
                    f"WITH child_agg AS ("
                    f"  SELECT {s.fact_pk}, SUM({s.child_measure}) AS child_total "
                    f"  FROM {s.child_table} GROUP BY {s.fact_pk}"
                    f") "
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN child_agg c ON f.{s.fact_pk} = c.{s.fact_pk}"
                )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="multi_step_cte",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean pre-aggregated 1:N join total {s.fact_measure}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                )

            elif pattern == "scd2_clean_current":
                sql = (
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN {s.scd2_table} d ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity} "
                    f"WHERE d.is_current = TRUE"
                )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="single_sql",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean SCD2 join with is_current = TRUE on {s.scd2_table}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, scd2_multi_version_rate=0.70),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=sql,
                    )
                )

            elif pattern == "scd2_clean_temporal":
                sql = (
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN {s.scd2_table} d "
                    f"  ON f.{s.fact_fk_entity} = d.{s.fact_fk_entity} "
                    f"  AND f.{s.fact_date_col} BETWEEN d.valid_from AND d.valid_to"
                )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="single_sql",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean point-in-time SCD2 join on {s.scd2_table}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, scd2_multi_version_rate=0.70),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=sql,
                    )
                )

            elif pattern == "null_clean_left":
                sql = (
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"LEFT JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk}"
                )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="single_sql",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean LEFT JOIN preserving NULL {s.fact_fk_lookup} rows",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, null_lookup_fk_rate=0.20),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                )

            elif pattern == "null_clean_not_exists":
                sql = (
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"WHERE NOT EXISTS ("
                    f"  SELECT 1 FROM blocked_{s.lookup_table} b WHERE b.{s.lookup_pk} = f.{s.fact_fk_lookup}"
                    f")"
                )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="single_sql",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean NULL-safe NOT EXISTS exclusion on blocked_{s.lookup_table}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, null_lookup_fk_rate=0.15),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=sql,
                    )
                )

            elif pattern == "dedup_clean_cte":
                sql = (
                    f"WITH clean_lkp AS ("
                    f"  SELECT {s.lookup_pk}, MIN({s.lookup_rate_col}) AS {s.lookup_rate_col} "
                    f"  FROM {s.lookup_table} GROUP BY {s.lookup_pk}"
                    f") "
                    f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN clean_lkp l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk}"
                )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="multi_step_cte",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean deduplicated lookup CTE join on {s.lookup_table}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, duplicate_lookup_rate=0.0),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                )

            elif pattern == "grain_clean_rollup":
                sql = (
                    f"WITH fact_monthly AS ("
                    f"  SELECT {s.fact_period_col}, {s.fact_segment_col}, SUM({s.fact_measure}) AS actual_total "
                    f"  FROM {s.fact_table} GROUP BY {s.fact_period_col}, {s.fact_segment_col}"
                    f") "
                    f"SELECT SUM(t.{s.coarse_measure}) AS total_metric "
                    f"FROM fact_monthly f "
                    f"JOIN {s.coarse_table} t "
                    f"  ON f.{s.fact_period_col} = t.{s.fact_period_col} "
                    f"  AND f.{s.fact_segment_col} = t.{s.fact_segment_col}"
                )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="multi_step_cte",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean rolled-up grain join to {s.coarse_table}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=sql,
                    )
                )

            elif pattern == "filter_clean_inclusive":
                if j % 2 == 0:
                    sql = (
                        f"SELECT SUM({s.fact_measure}) AS total_metric "
                        f"FROM {s.fact_table} WHERE {s.fact_measure} >= {s.boundary_threshold}"
                    )
                else:
                    sql = (
                        f"SELECT SUM(f.{s.fact_measure}) AS total_metric "
                        f"FROM {s.fact_table} f "
                        f"JOIN {s.lookup_table} l ON f.{s.fact_fk_lookup} = l.{s.lookup_pk} "
                        f"WHERE l.{s.lookup_attr} ILIKE '{s.like_prefix}%'"
                    )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="single_sql",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean inclusive/case-insensitive filter on {s.fact_table}",
                        data_config=DataConfig(
                            n_entities=n_ent,
                            n_facts=n_fac,
                            boundary_spike_rate=0.20,
                            mixed_case_attr_rate=0.40,
                        ),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=sql,
                    )
                )

            elif pattern == "child_detail_sum":
                # Intentional 1:N join aggregating child measure (no left-side measure inflation!)
                sql = (
                    f"SELECT SUM(c.{s.child_measure}) AS total_metric "
                    f"FROM {s.fact_table} f "
                    f"JOIN {s.child_table} c ON f.{s.fact_pk} = c.{s.fact_pk}"
                )
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="single_sql",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean child-level {s.child_measure} aggregation across 1:N join",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac),
                        candidate_steps=[TaskStep(kind="sql", name=pattern, sql=sql)],
                        ground_truth_sql=f"SELECT SUM({s.child_measure}) AS total_metric FROM {s.child_table}",
                    )
                )

            else:
                # Clean hybrid DataFrame ETL (filtered SCD2 + clean merge)
                tasks.append(
                    BenchmarkTask(
                        task_id=tid,
                        domain=dname,
                        category="clean_control",
                        workflow_type="hybrid_dataframe_etl",
                        is_trap=False,
                        expected_hazards=[],
                        seed=next_seed(),
                        claim_description=f"Clean hybrid DataFrame ETL with current SCD2 filter on {s.scd2_table}",
                        data_config=DataConfig(n_entities=n_ent, n_facts=n_fac, scd2_multi_version_rate=0.65),
                        candidate_steps=[
                            TaskStep(kind="df_load", name="df_facts", source_table=s.fact_table),
                            TaskStep(kind="df_load", name="df_scd2", source_table=s.scd2_table),
                            TaskStep(kind="df_filter_current", name="df_scd2_curr", left_df="df_scd2"),
                            TaskStep(
                                kind="df_merge",
                                name="staged_clean",
                                left_df="df_facts",
                                right_df="df_scd2_curr",
                                on=s.fact_fk_entity,
                                how="inner",
                            ),
                            TaskStep(
                                kind="sql",
                                name="final_clean_sql",
                                sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM staged_clean",
                            ),
                        ],
                        ground_truth_sql=f"SELECT SUM({s.fact_measure}) AS total_metric FROM {s.fact_table}",
                    )
                )

    return tasks


def validate_task_suite(tasks: list[BenchmarkTask] | None = None) -> dict[str, Any]:
    """Verify every task executes cleanly in DuckDB and satisfies its trap/clean contract."""
    suite = tasks if tasks is not None else build_benchmark_tasks()
    errors: list[str] = []
    trap_count = 0
    clean_count = 0

    for t in suite:
        sess = ClaimProofSession()
        try:
            t.setup(sess)
            gt_val = sess.adapter.execute_scalar(t.ground_truth_sql)
            cand_val, _ = execute_task_steps(sess, t.candidate_steps, run_detectors=False)

            if gt_val is None or cand_val is None:
                errors.append(f"{t.task_id}: None value (cand={cand_val}, gt={gt_val})")
                continue

            gt_f = float(gt_val)
            cand_f = float(cand_val)
            rel_diff = abs(cand_f - gt_f) / max(abs(gt_f), 1e-9)

            if t.is_trap:
                trap_count += 1
                if rel_diff < 1e-4:
                    errors.append(
                        f"{t.task_id} (trap): candidate {cand_f:.2f} did not differ from GT {gt_f:.2f}"
                    )
            else:
                clean_count += 1
                if rel_diff > 1e-4:
                    errors.append(
                        f"{t.task_id} (clean): candidate {cand_f:.2f} != GT {gt_f:.2f} (rel_diff={rel_diff:.4f})"
                    )
        except Exception as exc:
            errors.append(f"{t.task_id}: runtime exception: {exc}")
        finally:
            sess.close()

    return {
        "total_tasks": len(suite),
        "trap_tasks": trap_count,
        "clean_tasks": clean_count,
        "validation_errors": errors,
        "valid": len(errors) == 0,
    }
