"""Silent semantic hazard detectors for ClaimProof."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

from claimproof.adapters import DatabaseAdapter
from claimproof.models import (
    HazardFinding,
    SQLAnalysis,
    TableMetadata,
    TableProfile,
)


@dataclass
class DetectorContext:
    """Runtime context passed to every hazard detector for a SQL step."""

    step_id: str
    sql: str
    analysis: SQLAnalysis
    adapter: DatabaseAdapter
    input_profiles: dict[str, TableProfile]
    metadata: dict[str, TableMetadata]
    result_df: pd.DataFrame | None = None
    join_cardinalities: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    def table_ref_sql(self, name: str) -> str:
        """Return a SQL FROM-clause reference for a base table, temp table, or CTE."""
        key = name.lower()
        if key in self.analysis.cte_sql_map:
            # Build a self-contained WITH prefix for all CTEs up to `key`
            cte_defs: list[str] = []
            for cname in self.analysis.ctes:
                cte_defs.append(f"{cname} AS ({self.analysis.cte_sql_map[cname]})")
                if cname == key:
                    break
            return f"(WITH {', '.join(cte_defs)} SELECT * FROM {key})"
        return key

    def get_metadata(self, table_name: str) -> TableMetadata | None:
        return self.metadata.get(table_name.lower())

    def get_profile(self, table_name: str) -> TableProfile | None:
        return self.input_profiles.get(table_name.lower())

    def max_witnesses(self) -> int:
        return int(self.config.get("max_witness_rows", 5))


class HazardDetector(Protocol):
    """Protocol implemented by all ClaimProof hazard detectors."""

    name: str

    def detect(self, ctx: DetectorContext) -> list[HazardFinding]: ...


def run_all_detectors(ctx: DetectorContext) -> list[HazardFinding]:
    """Run all six deterministic silent semantic hazard detectors."""
    from claimproof.detectors.duplicate_keys import DuplicateKeysDetector
    from claimproof.detectors.filter_sensitivity import FilterSensitivityDetector
    from claimproof.detectors.grain_mismatch import GrainMismatchDetector
    from claimproof.detectors.join_fanout import JoinFanoutDetector
    from claimproof.detectors.null_attrition import NullAttritionDetector
    from claimproof.detectors.scd2_leakage import SCD2LeakageDetector

    detectors: list[HazardDetector] = [
        JoinFanoutDetector(),
        NullAttritionDetector(),
        SCD2LeakageDetector(),
        DuplicateKeysDetector(),
        GrainMismatchDetector(),
        FilterSensitivityDetector(),
    ]
    findings: list[HazardFinding] = []
    for det in detectors:
        findings.extend(det.detect(ctx))
    return findings
