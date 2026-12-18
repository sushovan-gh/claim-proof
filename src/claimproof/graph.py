"""Execution-time provenance graph (DAG of SQL, CTE, temp table, and DataFrame steps)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, Field

from claimproof.models import (
    HazardFinding,
    SQLAnalysis,
    StepKind,
    TableProfile,
)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ExecutionStep(BaseModel):
    """Single node in an execution-time provenance DAG."""

    step_id: str
    name: str
    kind: StepKind
    parent_step_ids: list[str] = Field(default_factory=list)
    input_tables: list[str] = Field(default_factory=list)
    output_table: str | None = None
    sql: str | None = None
    sql_hash: str | None = None
    operation: str | None = None  # For DataFrame transforms (e.g. "filter", "merge", "groupby")
    analysis: SQLAnalysis | None = None
    input_profiles: dict[str, TableProfile] = Field(default_factory=dict)
    output_row_count: int = 0
    output_columns: list[str] = Field(default_factory=list)
    column_lineage: dict[str, list[str]] = Field(default_factory=dict)
    join_cardinalities: list[dict[str, Any]] = Field(default_factory=list)
    hazards: list[HazardFinding] = Field(default_factory=list)

    def canonical_summary(self) -> dict[str, Any]:
        """Deterministic summary used for graph digest and certificate steps."""
        return {
            "step_id": self.step_id,
            "name": self.name,
            "kind": self.kind.value,
            "parent_step_ids": list(self.parent_step_ids),
            "input_tables": list(self.input_tables),
            "output_table": self.output_table,
            "sql_hash": self.sql_hash,
            "operation": self.operation,
            "output_row_count": self.output_row_count,
            "output_columns": list(self.output_columns),
            "column_lineage": {k: list(v) for k, v in sorted(self.column_lineage.items())},
        }


class ExecutionGraph(BaseModel):
    """DAG of execution steps for a single ClaimProofSession."""

    session_id: str
    steps: list[ExecutionStep] = Field(default_factory=list)
    table_producers: dict[str, str] = Field(default_factory=dict)  # table/cte/df name -> latest step_id

    def next_step_id(self) -> str:
        return f"step_{len(self.steps) + 1:03d}"

    def add_step(self, step: ExecutionStep) -> ExecutionStep:
        # Resolve parent_step_ids from input_tables if not already linked
        resolved_parents = list(step.parent_step_ids)
        for tbl in step.input_tables:
            key = tbl.lower()
            prod = self.table_producers.get(key)
            if prod and prod != step.step_id and prod not in resolved_parents:
                resolved_parents.append(prod)
        step.parent_step_ids = resolved_parents

        if step.sql and not step.sql_hash:
            canonical_sql = step.analysis.normalized_sql if step.analysis else step.sql.strip()
            step.sql_hash = _sha256_hex(canonical_sql)

        self.steps.append(step)
        if step.output_table:
            self.table_producers[step.output_table.lower()] = step.step_id
        return step

    def get_step(self, step_id: str) -> ExecutionStep | None:
        for s in self.steps:
            if s.step_id == step_id:
                return s
        return None

    def latest_step(self) -> ExecutionStep | None:
        return self.steps[-1] if self.steps else None

    def upstream_steps(self, step_id: str) -> list[ExecutionStep]:
        """Return all steps in topological order that contribute to step_id (inclusive)."""
        by_id = {s.step_id: s for s in self.steps}
        if step_id not in by_id:
            return []
        visited: set[str] = set()
        order: list[str] = []

        def _dfs(sid: str) -> None:
            if sid in visited:
                return
            visited.add(sid)
            node = by_id.get(sid)
            if node is None:
                return
            for pid in node.parent_step_ids:
                _dfs(pid)
            order.append(sid)

        _dfs(step_id)
        return [by_id[sid] for sid in order if sid in by_id]

    def edges(self) -> list[tuple[str, str]]:
        """Return list of (parent_step_id, child_step_id) directed edges."""
        result: list[tuple[str, str]] = []
        for s in self.steps:
            for pid in s.parent_step_ids:
                result.append((pid, s.step_id))
        return result

    def compute_digest(self, step_ids: list[str] | None = None) -> str:
        """Compute deterministic SHA-256 over the canonicalized step DAG."""
        if step_ids is not None:
            allowed = set(step_ids)
            selected = [s for s in self.steps if s.step_id in allowed]
        else:
            selected = self.steps
        payload = {
            "session_id": self.session_id,
            "steps": [s.canonical_summary() for s in selected],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return _sha256_hex(canonical)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "step_count": len(self.steps),
            "digest": self.compute_digest(),
            "edges": [{"from": p, "to": c} for p, c in self.edges()],
            "steps": [
                {
                    **s.canonical_summary(),
                    "hazard_count": len(s.hazards),
                    "hazards": [
                        {
                            "hazard_type": h.hazard_type.value,
                            "severity": h.severity.value,
                            "message": h.message,
                        }
                        for h in s.hazards
                    ],
                }
                for s in self.steps
            ],
        }
