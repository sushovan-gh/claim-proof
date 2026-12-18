# ClaimProof

**Execution-Time Provenance, Silent-Assumption Auditing & Invariant Verification Engine for Autonomous Data and Analytics Agents.**

ClaimProof is a database-level runtime verification proxy and MCP server (DuckDB / PostgreSQL + `sqlglot`) that instruments multi-step SQL and pandas DataFrame execution graphs rather than inspecting only a final SQL string. It detects silent semantic hazards at execution time and produces deterministic, machine-checkable **Claim-Proof Certificates** (`VERIFIED` / `WARN` / `REJECT`) linking numeric claims to query and row-level witnesses.

## Key Capabilities

- **Execution-Time Provenance DAG (`ExecutionGraph`)**: Captures CTEs, temporary tables, materialized intermediate tables, SQL queries, and tracked pandas DataFrame transforms in a single causal DAG with canonical SHA-256 graph digests and column lineage.
- **Six Deterministic Silent Semantic Hazard Detectors**:
  1. **Join Fan-Out (`JOIN_FANOUT`)**: Measures exact pre-join vs. post-join cardinality, key multiplicity, and aggregate measure inflation while distinguishing intentional 1:N detail listings.
  2. **Silent NULL Attrition (`NULL_ATTRITION`)**: Detects dropped rows and lost measure mass from NULL join keys, `NOT IN` subquery NULL poisoning, `!=`/`<>` NULL drops, and inner joins.
  3. **SCD Type-2 History Leakage (`SCD2_LEAKAGE`)**: Detects missing current-record (`is_current = TRUE` / `valid_to IS NULL`) or point-in-time range guards on versioned dimension tables.
  4. **Duplicate Keys (`DUPLICATE_KEYS`)**: Flags non-unique primary keys, entity keys, and dimension/lookup join keys with concrete duplicate key witnesses.
  5. **Grain Mismatch (`GRAIN_MISMATCH`)**: Catches fine-to-coarse N:1 joins that duplicate and aggregate coarse-grain measures without prior roll-up or `DISTINCT`.
  6. **Implicit Filter Sensitivity (`FILTER_SENSITIVITY`)**: Runs bounded counterfactual probes for strict boundary operators (`>`/`<`), case-sensitive `LIKE`, and implicit `LIMIT` truncation.
- **Deterministic Claim-Proof Certificates**: Canonical SHA-256 hashed JSON certificates binding claims, DAG digests, five explicit invariants (`row_conservation`, `key_uniqueness`, `measure_conservation`, `temporal_validity`, `claim_value_binding`), and concrete witnesses, paired with an independent verifier (`verify_certificate`) supporting live replay.
- **Database-Level MCP Server (`claimproof-mcp`)**: Exposes `execute_verified_sql`, `inspect_execution_graph`, `issue_claim_certificate`, `verify_claim_certificate`, and `register_table_contract`.

## Quickstart

```bash
uv sync --extra dev
uv run pytest -v
```

### Python API

```python
import pandas as pd
from claimproof import ClaimProofSession, verify_certificate

session = ClaimProofSession()
session.register_dataframe(
    "orders",
    pd.DataFrame({"order_id": [1, 2, 3], "revenue": [100.0, 200.0, 300.0]}),
)
result = session.execute_sql("SELECT SUM(revenue) AS total_revenue FROM orders")
cert = session.issue_certificate("Total order revenue", claimed_value=600.0)
report = verify_certificate(cert, session=session)
assert cert.verdict == "VERIFIED" and report.valid
```

### MCP Server

```bash
uv run claimproof-mcp
```

## License

MIT — Sushovan Mandal
