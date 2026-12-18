# ClaimProof

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25366167.svg)](https://doi.org/10.5281/zenodo.25366167)

**Execution-Time Provenance, Silent-Assumption Auditing, and Deterministic Invariant Verification Engine for Autonomous Data and Analytics Agents.**

ClaimProof is a database-level runtime verification proxy and Model Context Protocol (MCP) server (DuckDB / PostgreSQL + `sqlglot`) that instruments multi-step SQL and pandas DataFrame execution graphs rather than inspecting only a final SQL string. It detects silent semantic hazards at execution time and produces deterministic, machine-checkable **Claim-Proof Certificates** (`VERIFIED` / `WARN` / `REJECT`) binding numeric claims to canonical SHA-256 graph digests, explicit relational invariants, and concrete query/row witnesses.

> **Research Paper:** See [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex)) for the full formalization, system architecture, and empirical evaluation on `SilentSQL-AgentBench`.

## Architecture & Capabilities

- **Execution-Time Provenance DAG (`ExecutionGraph`)**: Captures base relations, CTEs, temporary/materialized staging tables, SQL queries, and tracked pandas DataFrame steps (`DataFrameTracker`) in a single causal DAG with canonical SHA-256 digests and column lineage.
- **Six Deterministic Silent Semantic Hazard Detectors**:
  1. **Join Fan-Out (`JOIN_FANOUT`)**: Profiles pre-join vs. post-join cardinality, key multiplicity, and outer measure inflation while avoiding false alarms on intentional 1:N detail listings.
  2. **Silent NULL Attrition (`NULL_ATTRITION`)**: Quantifies dropped rows and lost measure mass from NULL join keys, `NOT IN` subquery three-valued logic poisoning, and `!=` / `<>` NULL drops.
  3. **SCD Type-2 History Leakage (`SCD2_LEAKAGE`)**: Flags missing current-record (`is_current = TRUE` / `valid_to IS NULL`) or point-in-time range guards on versioned dimension tables with duplicate entity-key witnesses.
  4. **Duplicate Keys (`DUPLICATE_KEYS`)**: Detects non-unique primary keys, entity keys, and lookup join keys participating in unguarded joins or aggregations.
  5. **Grain Mismatch (`GRAIN_MISMATCH`)**: Catches fine-to-coarse N:1 joins that duplicate and aggregate coarse-grain measures without prior roll-up or `DISTINCT`.
  6. **Implicit Filter Sensitivity (`FILTER_SENSITIVITY`)**: Runs bounded counterfactual probes for strict boundary operators (`>` / `<`), case-sensitive `LIKE` / equality predicates, and implicit `LIMIT` truncation.
- **Deterministic Claim-Proof Certificates**: Evaluates five explicit invariants (`row_conservation`, `key_uniqueness`, `measure_conservation`, `temporal_validity`, `claim_value_binding`), computes a deterministic verdict (`VERIFIED` / `WARN` / `REJECT`), seals the payload with canonical SHA-256 hashing, and supports independent verification and live replay via `verify_certificate`.
- **Database-Level MCP Server (`claimproof-mcp`)**: Exposes five tools: `execute_verified_sql`, `inspect_execution_graph`, `issue_claim_certificate`, `verify_claim_certificate`, and `register_table_contract`.

## Installation & Quickstart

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

## SilentSQL-AgentBench Results

`SilentSQL-AgentBench` evaluates runtime verification across **240 deterministic tasks** (160 seeded traps + 80 clean controls) spanning 6 enterprise domains (`ecommerce`, `saas`, `healthcare`, `logistics`, `fintech`, `adtech`) and 3 workflow types (`single_sql`: 149, `multi_step_cte`: 73, `hybrid_dataframe_etl`: 18).

| Method | TP | FP | Catch Rate | False-Alarm Rate | Precision | F1 | Median Latency | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ExecutionOnly` | 0 | 0 | 0.00% | 0.00% | 0.00% | 0.00% | 20.55 ms | 74.11 ms |
| `OutputSanity` | 6 | 0 | 3.75% | 0.00% | 100.00% | 7.23% | 20.46 ms | 74.65 ms |
| `StaticSQLAST` | 120 | 62 | 75.00% | 77.50% | 65.93% | 70.18% | 0.53 ms | 0.80 ms |
| **`ClaimProofFull`** | **154** | **0** | **96.25%** | **0.00%** | **100.00%** | **98.09%** | **39.94 ms** | **81.01 ms** |
| `NoMultiStepGraph` | 135 | 0 | 84.38% | 0.00% | 100.00% | 91.53% | 37.56 ms | 75.10 ms |
| `NoCounterfactual` | 134 | 0 | 83.75% | 0.00% | 100.00% | 91.16% | 37.11 ms | 76.48 ms |
| `NoRuntimeProfiling` | 107 | 62 | 66.87% | 77.50% | 63.31% | 65.05% | 20.94 ms | 71.88 ms |

- **Certificate-Guided Self-Correction Gain**: Exact-match accuracy increases from **33.33%** to **97.50%** (**+64.17 pp** across all 240 tasks; **96.25%** on the 160 trap tasks vs. **0.00%** unguided).
- **Certificate Integrity**: **100.00%** tamper detection (96/96 mutations) and **95.83%** strict bit-for-bit hash determinism (46/48 fresh replays).

### Reproducing the Benchmark & Figures

```bash
uv run python -m claimproof.benchmark.run
```

Artifacts are written to `benchmark/results/summary.json`, `benchmark/results/per_task_results.csv`, and `paper/figures/`.

## License

MIT License — Copyright (c) 2026 Sushovan Mandal. See [`LICENSE`](LICENSE).

## Citation

If you use this repository in your work, please cite:

```bibtex
@misc{mandal2026claimproof,
  author       = {Sushovan Mandal},
  title        = {ClaimProof: Execution-Time Provenance, Silent-Assumption Auditing, and Deterministic Invariant Certificates for Autonomous Analytics Agents},
  year         = {2026},
  howpublished = {\url{https://github.com/sushovan-gh/claim-proof}},
  doi          = {10.5281/zenodo.25366167}
}
```
