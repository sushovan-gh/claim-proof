"""End-to-end tests for the ClaimProof MCP server tools."""

from __future__ import annotations

import asyncio
import json

import pandas as pd

from claimproof import ClaimProofSession, create_mcp_server


def _extract_tool_json(result) -> dict:
    # Handle mcp 2.x CallToolResult (content list of TextContent) or dict/tuple
    if isinstance(result, dict):
        return result
    if hasattr(result, "structuredContent") and result.structuredContent:
        return result.structuredContent
    content = result.content if hasattr(result, "content") else result
    if isinstance(content, list) and content:
        text = getattr(content[0], "text", str(content[0]))
        return json.loads(text)
    raise AssertionError(f"Unexpected MCP tool result: {result!r}")


def test_mcp_server_tools_end_to_end() -> None:
    async def _run() -> None:
        sess = ClaimProofSession(session_id="mcp_test_sess")
        sess.register_dataframe(
            "orders",
            pd.DataFrame({"order_id": [1, 2, 3], "revenue": [100.0, 200.0, 300.0]}),
        )
        server = create_mcp_server(session=sess)

        tools = await server.list_tools()
        tool_names = {t.name for t in tools}
        assert {
            "execute_verified_sql",
            "inspect_execution_graph",
            "issue_claim_certificate",
            "verify_claim_certificate",
            "register_table_contract",
        }.issubset(tool_names)

        # 1. register_table_contract
        reg_res = _extract_tool_json(
            await server.call_tool(
                "register_table_contract",
                {
                    "table_name": "orders",
                    "primary_key": ["order_id"],
                    "measure_columns": ["revenue"],
                },
            )
        )
        assert reg_res["table_name"] == "orders"
        assert reg_res["primary_key"] == ["order_id"]
        assert reg_res["is_inferred"] is False

        # 2. execute_verified_sql with inline certificate issuance
        exec_res = _extract_tool_json(
            await server.call_tool(
                "execute_verified_sql",
                {
                    "sql": "SELECT SUM(revenue) AS total_rev FROM orders",
                    "claim_description": "Total order revenue",
                    "claimed_value": 600.0,
                    "step_name": "sum_orders",
                },
            )
        )
        assert exec_res["claim_value"] == 600.0
        assert exec_res["hazards"] == []
        assert exec_res["certificate"]["verdict"] == "VERIFIED"

        # 3. inspect_execution_graph
        graph_res = _extract_tool_json(
            await server.call_tool("inspect_execution_graph", {"session_id": "mcp_test_sess"})
        )
        assert graph_res["session_id"] == "mcp_test_sess"
        assert graph_res["step_count"] == 2
        assert len(graph_res["edges"]) == 1

        # 4. issue_claim_certificate explicitly
        cert_res = _extract_tool_json(
            await server.call_tool(
                "issue_claim_certificate",
                {
                    "claim_description": "Total order revenue",
                    "claimed_value": 600.0,
                },
            )
        )
        assert cert_res["verdict"] == "VERIFIED"
        assert cert_res["certificate_hash"]

        # 5. verify_claim_certificate
        ver_res = _extract_tool_json(
            await server.call_tool(
                "verify_claim_certificate",
                {"certificate_json": json.dumps(cert_res)},
            )
        )
        assert ver_res["valid"] is True
        assert ver_res["hash_valid"] is True
        assert ver_res["replay_checked"] is True
        assert ver_res["replay_matched"] is True

        sess.close()

    asyncio.run(_run())
