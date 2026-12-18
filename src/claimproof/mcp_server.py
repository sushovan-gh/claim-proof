"""Database-level MCP server exposing ClaimProof execution, provenance, and certificate tools."""

from __future__ import annotations

import json
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerBase
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServerBase  # type: ignore[no-redef]

from claimproof.certificate import verify_certificate
from claimproof.runtime import ClaimProofSession


def _serialize_rows(df: Any, max_rows: int = 50) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    clipped = df.head(max_rows)
    return json.loads(clipped.to_json(orient="records", date_format="iso"))


def create_mcp_server(session: ClaimProofSession | None = None) -> _MCPServerBase:
    """Create and configure a ClaimProof MCP server bound to a ClaimProofSession."""
    active_session = session or ClaimProofSession()
    sessions: dict[str, ClaimProofSession] = {active_session.session_id: active_session}

    mcp = _MCPServerBase("claimproof")

    @mcp.tool()
    def execute_verified_sql(
        sql: str,
        claim_description: str | None = None,
        claimed_value: float | int | str | None = None,
        step_name: str | None = None,
    ) -> dict[str, Any]:
        """Execute SQL through the ClaimProof proxy, run all six hazard detectors, and optionally issue a certificate."""
        result = active_session.execute_sql(sql=sql, step_name=step_name)
        payload: dict[str, Any] = {
            "session_id": active_session.session_id,
            "step_id": result.step.step_id,
            "step_name": result.step.name,
            "kind": result.step.kind.value,
            "row_count": result.step.output_row_count,
            "columns": result.step.output_columns,
            "rows": _serialize_rows(result.dataframe),
            "claim_value": result.claim_value,
            "hazards": [h.model_dump(mode="json") for h in result.hazards],
        }
        if claim_description is not None:
            cert = active_session.issue_certificate(
                claim_description=claim_description,
                claimed_value=claimed_value,
                step_id=result.step.step_id,
            )
            payload["certificate"] = cert.model_dump(mode="json")
        return payload

    @mcp.tool()
    def inspect_execution_graph(session_id: str | None = None) -> dict[str, Any]:
        """Inspect the execution-time provenance DAG for the current or specified session."""
        target = sessions.get(session_id) if session_id else active_session
        if target is None:
            return {"error": f"Unknown session_id '{session_id}'."}
        return target.graph.to_summary_dict()

    @mcp.tool()
    def issue_claim_certificate(
        claim_description: str,
        claimed_value: float | int | str | None = None,
        step_id: str | None = None,
    ) -> dict[str, Any]:
        """Issue a deterministic, hash-bound Claim-Proof Certificate for a step."""
        cert = active_session.issue_certificate(
            claim_description=claim_description,
            claimed_value=claimed_value,
            step_id=step_id,
        )
        return cert.model_dump(mode="json")

    @mcp.tool()
    def verify_claim_certificate(certificate_json: str) -> dict[str, Any]:
        """Verify a Claim-Proof Certificate JSON string (canonical hash, verdict rules, and live replay if session matches)."""
        try:
            raw = json.loads(certificate_json)
            sid = raw.get("session_id") if isinstance(raw, dict) else None
        except Exception:
            sid = None
        replay_session = sessions.get(sid) if sid else None
        report = verify_certificate(certificate_json, session=replay_session)
        return report.model_dump(mode="json")

    @mcp.tool()
    def register_table_contract(
        table_name: str,
        primary_key: list[str] | None = None,
        grain_columns: list[str] | None = None,
        scd2_columns: list[str] | None = None,
        measure_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Register explicit primary key, grain, SCD2, and measure metadata for a table."""
        meta = active_session.register_table_contract(
            table_name=table_name,
            primary_key=primary_key,
            grain_columns=grain_columns,
            scd2_columns=scd2_columns,
            measure_columns=measure_columns,
        )
        return meta.model_dump(mode="json")

    return mcp


def main() -> None:
    """CLI entrypoint for `claimproof-mcp` (runs over stdio transport)."""
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
