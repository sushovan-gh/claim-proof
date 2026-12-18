"""ClaimProof: Execution-Time Provenance, Silent-Assumption Auditing & Invariant Verification Engine."""

from claimproof.adapters import DatabaseAdapter, DuckDBAdapter, PostgresAdapter
from claimproof.certificate import (
    ClaimProofCertificate,
    VerificationReport,
    issue_certificate,
    verify_certificate,
)
from claimproof.graph import ExecutionGraph, ExecutionStep
from claimproof.mcp_server import create_mcp_server
from claimproof.models import (
    ClaimSpec,
    ColumnProfile,
    HazardFinding,
    HazardType,
    InvariantResult,
    Severity,
    SQLAnalysis,
    StepKind,
    TableMetadata,
    TableProfile,
    Verdict,
    Witness,
)
from claimproof.runtime import ClaimProofSession, DataFrameTracker, ExecutionResult
from claimproof.sql_analysis import analyze_sql

__all__ = [
    "ClaimProofCertificate",
    "ClaimProofSession",
    "ClaimSpec",
    "ColumnProfile",
    "DatabaseAdapter",
    "DataFrameTracker",
    "DuckDBAdapter",
    "ExecutionGraph",
    "ExecutionResult",
    "ExecutionStep",
    "HazardFinding",
    "HazardType",
    "InvariantResult",
    "PostgresAdapter",
    "SQLAnalysis",
    "Severity",
    "StepKind",
    "TableMetadata",
    "TableProfile",
    "Verdict",
    "VerificationReport",
    "Witness",
    "analyze_sql",
    "create_mcp_server",
    "issue_certificate",
    "verify_certificate",
]
