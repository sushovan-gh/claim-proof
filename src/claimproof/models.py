"""Core Pydantic models for ClaimProof provenance, profiling, hazards, and certificates."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    ERROR = "ERROR"
    WARN = "WARN"
    INFO = "INFO"


class HazardType(str, Enum):
    JOIN_FANOUT = "JOIN_FANOUT"
    NULL_ATTRITION = "NULL_ATTRITION"
    SCD2_LEAKAGE = "SCD2_LEAKAGE"
    DUPLICATE_KEYS = "DUPLICATE_KEYS"
    GRAIN_MISMATCH = "GRAIN_MISMATCH"
    FILTER_SENSITIVITY = "FILTER_SENSITIVITY"


class Verdict(str, Enum):
    VERIFIED = "VERIFIED"
    WARN = "WARN"
    REJECT = "REJECT"


class StepKind(str, Enum):
    SQL_QUERY = "SQL_QUERY"
    CTE = "CTE"
    TEMP_TABLE = "TEMP_TABLE"
    MATERIALIZED_TABLE = "MATERIALIZED_TABLE"
    DATAFRAME_REGISTER = "DATAFRAME_REGISTER"
    DATAFRAME_TRANSFORM = "DATAFRAME_TRANSFORM"


class TableMetadata(BaseModel):
    """Optional or heuristically inferred schema/table contract."""

    table_name: str
    primary_key: list[str] = Field(default_factory=list)
    grain_columns: list[str] = Field(default_factory=list)
    scd2_columns: list[str] = Field(default_factory=list)
    measure_columns: list[str] = Field(default_factory=list)
    is_inferred: bool = False


class ColumnProfile(BaseModel):
    """Runtime statistics for a single column."""

    name: str
    dtype: str
    null_count: int = 0
    null_rate: float = 0.0
    distinct_count: int = 0
    is_unique: bool = False
    numeric_sum: float | None = None


class TableProfile(BaseModel):
    """Runtime profile of a table, view, CTE, or DataFrame."""

    table_name: str
    row_count: int
    columns: dict[str, ColumnProfile] = Field(default_factory=dict)
    scd2_detected_columns: list[str] = Field(default_factory=list)
    inferred_business_keys: list[str] = Field(default_factory=list)


class JoinEdge(BaseModel):
    """Parsed join between two table/CTE references."""

    left_table: str
    left_alias: str
    right_table: str
    right_alias: str
    join_type: str  # INNER, LEFT, RIGHT, FULL, CROSS
    left_keys: list[str] = Field(default_factory=list)
    right_keys: list[str] = Field(default_factory=list)
    condition_sql: str = ""
    has_temporal_predicate: bool = False


class AggregateInfo(BaseModel):
    """Parsed aggregate expression."""

    func: str  # SUM, COUNT, AVG, MIN, MAX
    column: str | None = None
    table_ref: str | None = None
    distinct: bool = False
    alias: str | None = None
    expression_sql: str = ""


class PredicateInfo(BaseModel):
    """Parsed WHERE / HAVING / ON predicate."""

    clause: str  # WHERE, HAVING, ON
    operator: str  # =, !=, <>, >, >=, <, <=, LIKE, ILIKE, NOT IN, IN, BETWEEN, IS NULL, IS NOT NULL
    column: str | None = None
    table_ref: str | None = None
    literal_value: Any = None
    expression_sql: str = ""
    is_subquery: bool = False
    subquery_sql: str | None = None


class SQLAnalysis(BaseModel):
    """Structured AST summary of a single SQL statement."""

    raw_sql: str
    normalized_sql: str
    statement_type: str  # SELECT, CREATE_TABLE, CREATE_VIEW, INSERT, OTHER
    target_table: str | None = None
    is_temp_target: bool = False
    ctes: list[str] = Field(default_factory=list)
    cte_sql_map: dict[str, str] = Field(default_factory=dict)
    cte_dependencies: dict[str, list[str]] = Field(default_factory=dict)
    source_tables: list[str] = Field(default_factory=list)
    table_aliases: dict[str, str] = Field(default_factory=dict)  # alias -> table_name
    joins: list[JoinEdge] = Field(default_factory=list)
    predicates: list[PredicateInfo] = Field(default_factory=list)
    group_by_columns: list[str] = Field(default_factory=list)
    aggregates: list[AggregateInfo] = Field(default_factory=list)
    window_functions: list[str] = Field(default_factory=list)
    projections: list[str] = Field(default_factory=list)
    column_lineage: dict[str, list[str]] = Field(default_factory=dict)
    has_limit: bool = False
    limit_value: int | None = None
    has_distinct: bool = False


class Witness(BaseModel):
    """Concrete, machine-checkable evidence for a hazard finding."""

    kind: str  # e.g. "fanout_key", "null_key_rows", "scd2_duplicate_key", "duplicate_key", "grain_key", "counterfactual_delta"
    description: str
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    query_sql: str | None = None
    delta: float | None = None


class HazardFinding(BaseModel):
    """Structured output of a silent semantic hazard detector."""

    hazard_type: HazardType
    severity: Severity
    step_id: str
    message: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    witnesses: list[Witness] = Field(default_factory=list)


class InvariantResult(BaseModel):
    """Outcome of a single named verification invariant."""

    name: str
    passed: bool
    critical: bool = True
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ClaimSpec(BaseModel):
    """Numeric or structural claim bound to an execution step."""

    description: str
    claimed_value: float | int | str | None = None
    query_result_value: float | int | str | None = None
    tolerance: float = 1e-6
    step_id: str | None = None
