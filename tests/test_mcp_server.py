"""Tests for the Kaya AI Track 03 MCP Server (`mcp_server.py`).

Verifies tool registration, JSON schemas, live zero-LLM tool calls through the
MCP server interface, and structured error handling.

Run: .venv/bin/python -m unittest tests/test_mcp_server.py -v
"""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path

import mcp_server

EXPECTED_TOOLS = {
    "check_spec_compliance",
    "level_bids",
    "check_delivery_risk",
    "discover_alternatives",
    "draft_clarifications",
    "predict_lead_time",
    "simulate_schedule_impact",
    "audit_post_award",
    "score_vendors",
    "run_procurement_chain",
}


def _extract_payload(call_result) -> dict:
    """Extract JSON dict from an MCP CallToolResult across mcp 1.x/2.x."""
    if getattr(call_result, "structuredContent", None):
        sc = call_result.structuredContent
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    text = call_result.content[0].text
    return json.loads(text)


class MCPServerTests(unittest.TestCase):
    def test_all_eight_tools_registered_with_schemas(self) -> None:
        tools = mcp_server.mcp.list_tools()
        if asyncio.iscoroutine(tools):
            tools = asyncio.run(tools)
        names = {t.name for t in tools}
        self.assertEqual(names, EXPECTED_TOOLS)
        for t in tools:
            self.assertTrue(t.description, f"Tool {t.name} missing description")
            schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)
            self.assertIn("properties", schema)

    def test_predict_lead_time_tool_live_via_mcp(self) -> None:
        res = asyncio.run(
            mcp_server.mcp.call_tool(
                "predict_lead_time",
                {
                    "as_of": "2026-12-06",
                    "order_date": "2026-12-10",
                    "items": [
                        {
                            "item_id": "SWGR-480V-01",
                            "description": "480V 2000A UL 1558 switchgear",
                            "vendor_id": "ABB",
                        }
                    ],
                },
            )
        )
        data = _extract_payload(res)
        self.assertEqual(data["agent"], "lead_time_predictor")
        self.assertTrue(data["needs_human"])
        pred = data["result"]["predictions"][0]
        self.assertEqual(pred["vendor_id"], "ABB")
        self.assertEqual(pred["basis"], "market")
        self.assertTrue(pred["percentile_method"])
        self.assertTrue(all(s["url"].startswith("https://") for s in pred["sources"]))

    def test_check_delivery_risk_tool_live_via_mcp(self) -> None:
        res = asyncio.run(
            mcp_server.mcp.call_tool(
                "check_delivery_risk",
                {
                    "schedule_path": "data/schedule/schedule.csv",
                    "orders_path": "data/schedule/orders.csv",
                },
            )
        )
        data = _extract_payload(res)
        self.assertEqual(data["agent"], "delivery_risk")
        self.assertIn("findings", data)

    def test_draft_clarifications_tool_live_via_mcp(self) -> None:
        spec_mock = {
            "agent": "spec_compliance",
            "result": {"vendor_id": "V-A", "verdict": "fails", "contradictions": []},
            "findings": [
                {
                    "finding_id": "F-001",
                    "topic": "seismic_qualification",
                    "status": "missing",
                    "expected": "IBC Seismic Design Category D",
                    "found": None,
                    "explanation": "Not stated.",
                    "confidence": 0.95,
                    "needs_human": False,
                    "evidence": [
                        {
                            "doc_id": "SPEC-01",
                            "file": "spec.pdf",
                            "page": 2,
                            "quote": "Certified to IBC Seismic Design Category D.",
                            "verified": True,
                        }
                    ],
                }
            ],
        }
        res = asyncio.run(
            mcp_server.mcp.call_tool(
                "draft_clarifications",
                {
                    "item_id": "SWGR-480V-01",
                    "spec_outputs": [spec_mock],
                },
            )
        )
        data = _extract_payload(res)
        self.assertEqual(data["agent"], "clarification_drafter")
        self.assertTrue(data["needs_human"])
        self.assertEqual(data["result"]["vendors_contacted"], 1)

    def test_simulate_schedule_impact_tool_live_via_mcp(self) -> None:
        if not Path("data/schedule/activities.csv").exists():
            self.skipTest("activities.csv not present")
        res = asyncio.run(
            mcp_server.mcp.call_tool(
                "simulate_schedule_impact",
                {
                    "activities_path": "data/schedule/activities.csv",
                    "data_date": "2026-12-06",
                    "simulations": 200,
                    "seed": 42,
                },
            )
        )
        data = _extract_payload(res)
        self.assertEqual(data["agent"], "schedule_impact")
        self.assertIn("findings", data)

    def test_bad_path_returns_structured_error_instead_of_crashing(self) -> None:
        res = asyncio.run(
            mcp_server.mcp.call_tool(
                "check_delivery_risk",
                {"schedule_path": "does/not/exist.csv"},
            )
        )
        data = _extract_payload(res)
        self.assertIn("error", data)
        self.assertTrue(data["needs_human"])

    def test_audit_post_award_tool_live_via_mcp(self) -> None:
        res = asyncio.run(
            mcp_server.mcp.call_tool(
                "audit_post_award",
                {
                    "vendor_id": "V-A",
                    "po_path": "data/post_award/clean/po.txt",
                    "acknowledgment_path": "data/post_award/sneaky/oa.txt",
                    "receipt_path": "data/post_award/sneaky/receipt.txt",
                    "invoice_path": "data/post_award/sneaky/invoice.txt",
                },
            )
        )
        data = _extract_payload(res)
        self.assertEqual(data["agent"], "post_award_auditor")
        self.assertEqual(data["result"]["verdict"], "dispute")
        self.assertEqual(data["result"]["payment_action"], "dispute")
        self.assertTrue(data["needs_human"])

    def test_score_vendors_tool_live_via_mcp(self) -> None:
        res = asyncio.run(
            mcp_server.mcp.call_tool(
                "score_vendors",
                {
                    "history_path": "data/vendor_history/past_orders.csv",
                    "recommended_vendor_id": "V-A",
                },
            )
        )
        data = _extract_payload(res)
        self.assertEqual(data["agent"], "vendor_scorecard")
        self.assertTrue(data["needs_human"])
        self.assertEqual(data["result"]["recommended_vendor_tier"], "high_risk")
        self.assertIsNotNone(data["result"]["cross_check_warning"])


if __name__ == "__main__":
    unittest.main()
