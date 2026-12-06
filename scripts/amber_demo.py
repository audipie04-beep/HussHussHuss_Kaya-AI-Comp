"""Demo Amber — Visual MCP Orchestrator Demo for Kaya AI Grand Challenge (Track 03).

Connects to the real `mcp_server.py` over live MCP stdio JSON-RPC (`ClientSession` +
`stdio_client`), discovers all 8 registered specialist tools, and lets you visually
watch Amber call each specialist tool, inspect verified quotes, P10-P90 lead times,
delivery risks, schedule impact, and human-in-the-loop RFI email drafts.

Run:
    .venv/bin/python scripts/amber_demo.py
Then open:
    http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import uvicorn
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
MCP_SCRIPT = str(ROOT / "mcp_server.py")


def _extract_json(call_result: Any) -> dict[str, Any]:
    if getattr(call_result, "structuredContent", None):
        sc = call_result.structuredContent
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    text = call_result.content[0].text
    return json.loads(text)


def _server_params() -> StdioServerParameters:
    # Explicitly forward os.environ so cloud env vars (GROQ_API_KEY, GEMINI_API_KEY, KAYA_MODEL)
    # reach the stdio MCP server subprocess on Render/Railway/etc.
    return StdioServerParameters(
        command=PYTHON,
        args=[MCP_SCRIPT],
        cwd=str(ROOT),
        env=dict(os.environ),
    )


async def _mcp_list_tools() -> list[dict[str, Any]]:
    params = _server_params()
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.list_tools()
            return [
                {
                    "name": t.name,
                    "description": (t.description or "").strip().splitlines()[0] if t.description else "",
                }
                for t in res.tools
            ]


async def _mcp_call(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    params = _server_params()
    t0 = time.perf_counter()
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool(tool_name, arguments)
            data = _extract_json(res)
    return {
        "tool": tool_name,
        "arguments": arguments,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
        "output": data,
    }


def _load_sample_spec_output() -> dict[str, Any]:
    saved = ROOT / "output" / "vendor_a_result.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    return {
        "agent": "spec_compliance",
        "run_id": "spec_compliance_demo_va",
        "project_id": "alpha",
        "item_id": "SWGR-480V-01",
        "result": {"vendor_id": "V-A", "verdict": "fails", "contradictions": []},
        "findings": [
            {
                "finding_id": "F-007",
                "topic": "main_bus_material",
                "status": "deviates",
                "expected": "silver-plated copper bus bars",
                "found": "Tin-plated aluminum bus bars",
                "explanation": "Aluminum bus deviates from copper spec requirement.",
                "confidence": 0.99,
                "needs_human": False,
                "evidence": [
                    {"doc_id": "spec", "file": "spec.pdf", "page": 1, "quote": "Full-length silver-plated copper bus bars", "verified": True},
                    {"doc_id": "vendor_a", "file": "vendor_a.pdf", "page": 1, "quote": "Tin-plated aluminum main and vertical bus bars.", "verified": True},
                ],
            },
            {
                "finding_id": "F-017",
                "topic": "seismic_qualification",
                "status": "missing",
                "expected": "IBC Seismic Design Category D",
                "found": None,
                "explanation": "Seismic certification is not stated in Vendor A submittal.",
                "confidence": 0.95,
                "needs_human": False,
                "evidence": [
                    {"doc_id": "spec", "file": "spec.pdf", "page": 2, "quote": "Equipment shall be certified to IBC Seismic Design Category D.", "verified": True}
                ],
            },
            {
                "finding_id": "F-012",
                "topic": "enclosure_rating",
                "status": "unclear",
                "expected": "NEMA 1 indoor ventilated dead-front steel",
                "found": "NEMA 1 indoor ventilated steel assembly",
                "explanation": "Submittal omits 'dead-front' construction confirmation.",
                "confidence": 0.6,
                "needs_human": True,
                "evidence": [
                    {"doc_id": "spec", "file": "spec.pdf", "page": 1, "quote": "NEMA 1 indoor ventilated dead-front steel enclosure.", "verified": True},
                    {"doc_id": "vendor_a", "file": "vendor_a.pdf", "page": 1, "quote": "Enclosure: NEMA 1 indoor ventilated steel assembly, ANSI 61 gray finish.", "verified": True},
                ],
            },
        ],
    }


def _preset_arguments() -> dict[str, dict[str, Any]]:
    case_path = ROOT / "data" / "bids" / "case_05" / "input.json"
    case_bids = (
        json.loads(case_path.read_text(encoding="utf-8")).get("bids", [])
        if case_path.exists()
        else []
    )
    return {
        "check_spec_compliance": {
            "item_id": "SWGR-480V-01",
            "vendor_id": "V-A",
            "spec_path": "data/spec/spec.pdf",
            "product_paths": ["data/datasheets/vendor_a.pdf"],
            "two_pass": True,
        },
        "level_bids": {
            "item_id": "SWGR-480V-01",
            "bids": case_bids,
            "spec_verdicts": {"V-A": "fails", "V-B": "passes", "V-C": "needs_review"},
        },
        "check_delivery_risk": {
            "schedule_path": "data/schedule/schedule.csv",
            "orders_path": "data/schedule/orders.csv",
        },
        "discover_alternatives": {
            "item_id": "SWGR-480V-01",
            "spec_path": "data/spec/spec.pdf",
            "reason": "failed_spec",
            "catalog_dir": "data/datasheets/real",
            "max_candidates": 1,
            "two_pass": True,
        },
        "draft_clarifications": {
            "item_id": "SWGR-480V-01",
            "project_name": "Project Alpha",
            "buyer_name": "Amber (Draft for Buyer Approval)",
            "response_due_date": "2026-12-10",
            "spec_outputs": [_load_sample_spec_output()],
        },
        "predict_lead_time": {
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
        "simulate_schedule_impact": {
            "activities_path": "data/schedule/activities.csv",
            "data_date": "2026-12-06",
            "simulations": 500,
            "seed": 42,
        },
        "run_procurement_chain": {
            "item_id": "SWGR-480V-01",
            "spec_path": "data/spec/spec.pdf",
            "vendor_datasheets": {
                "V-A": "data/datasheets/vendor_a.pdf",
                "V-B": "data/datasheets/vendor_b.pdf",
                "V-C": "data/datasheets/vendor_c.pdf",
            },
            "bids": case_bids,
            "schedule_path": "data/schedule/schedule.csv",
            "activities_path": "data/schedule/activities.csv",
            "run_discovery_if_needed": False,
        },
    }


async def api_tools(request: Request) -> JSONResponse:
    tools = await _mcp_list_tools()
    return JSONResponse(
        {
            "status": "connected",
            "transport": "stdio",
            "tools": tools,
            "presets": _preset_arguments(),
        }
    )


async def api_call(request: Request) -> JSONResponse:
    body = await request.json()
    tool_name = body["tool"]
    arguments = body.get("arguments", {})
    result = await _mcp_call(tool_name, arguments)
    return JSONResponse(result)


async def api_run_demo(request: Request) -> JSONResponse:
    """Run a fast 4-tool live MCP orchestration workflow (zero-LLM, <1s) for demos."""
    params = _server_params()
    steps: list[dict[str, Any]] = []
    t_total = time.perf_counter()

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            calls = [
                (
                    "Expert 6 · Lead-Time Prediction (ABB 480V Switchgear)",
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
                ),
                (
                    "Expert 3 · Delivery Risk Check (Schedule vs POs)",
                    "check_delivery_risk",
                    {
                        "schedule_path": "data/schedule/schedule.csv",
                        "orders_path": "data/schedule/orders.csv",
                    },
                ),
                (
                    "Expert 7 · Schedule Impact (500-run Monte Carlo)",
                    "simulate_schedule_impact",
                    {
                        "activities_path": "data/schedule/activities.csv",
                        "data_date": "2026-12-06",
                        "simulations": 500,
                        "seed": 42,
                    },
                ),
                (
                    "Expert 5 · Clarification Drafter (Vendor A RFI Email)",
                    "draft_clarifications",
                    {
                        "item_id": "SWGR-480V-01",
                        "project_name": "Project Alpha",
                        "buyer_name": "Amber (Draft for Buyer Approval)",
                        "response_due_date": "2026-12-10",
                        "spec_outputs": [_load_sample_spec_output()],
                    },
                ),
            ]

            outputs: dict[str, Any] = {}
            for label, tool_name, args in calls:
                if tool_name == "simulate_schedule_impact" and "check_delivery_risk" in outputs:
                    # Hand the delivery checker's output to the simulator, so late deliveries move the milestones.
                    args = {**args, "delivery_outputs": [outputs["check_delivery_risk"]]}
                t0 = time.perf_counter()
                res = await session.call_tool(tool_name, args)
                data = _extract_json(res)
                outputs[tool_name] = data
                steps.append(
                    {
                        "label": label,
                        "tool": tool_name,
                        "arguments": args,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                        "output": data,
                    }
                )

    return JSONResponse(
        {
            "total_elapsed_ms": round((time.perf_counter() - t_total) * 1000),
            "steps": steps,
        }
    )


async def index(request: Request) -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Amber · Kaya AI Procurement MCP Demo</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --card: #162033; --border: #24324a;
    --text: #e2e8f0; --muted: #94a3b8; --amber: #f59e0b; --green: #22c55e;
    --red: #ef4444; --blue: #38bdf8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); display: flex; min-height: 100vh; }
  aside { width: 290px; background: var(--panel); border-right: 1px solid var(--border); padding: 20px; display: flex; flex-direction: column; gap: 16px; flex-shrink: 0; }
  .brand { display: flex; align-items: center; gap: 10px; }
  .logo { width: 34px; height: 34px; border-radius: 9px; background: linear-gradient(135deg,#f59e0b,#ea580c); display: grid; place-items: center; font-weight: 800; color: #0b1120; }
  .brand h1 { margin: 0; font-size: 17px; }
  .brand small { color: var(--muted); font-size: 12px; display: block; }
  .status-pill { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; padding: 6px 10px; border-radius: 999px; background: rgba(34,197,94,.12); color: #86efac; border: 1px solid rgba(34,197,94,.3); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); }
  .sec-title { font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin: 8px 0 4px; }
  .tool-item { width: 100%; text-align: left; padding: 8px 10px; border-radius: 8px; background: rgba(255,255,255,.02); border: 1px solid var(--border); margin-bottom: 6px; font-size: 12px; color: var(--text); font-weight: 400; }
  .tool-item:hover { background: rgba(56,189,248,.09); border-color: rgba(56,189,248,.45); }
  .tool-item code { color: var(--blue); font-weight: 600; display: block; margin-bottom: 2px; }
  .tool-item span { color: var(--muted); font-size: 11px; display: block; }
  main { flex: 1; padding: 26px 32px; max-width: 1120px; }
  .prompt-box { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 22px; }
  .prompt-label { font-size: 12px; color: var(--amber); font-weight: 600; margin-bottom: 8px; }
  .prompt-text { font-size: 15px; line-height: 1.5; color: #f8fafc; margin-bottom: 14px; }
  .actions { display: flex; gap: 10px; flex-wrap: wrap; }
  button { cursor: pointer; border: 0; border-radius: 9px; padding: 10px 16px; font-weight: 600; font-size: 13px; transition: .15s; }
  .btn-primary { background: linear-gradient(135deg,#f59e0b,#ea580c); color: #0b1120; }
  .btn-primary:hover { filter: brightness(1.08); }
  .btn-secondary { background: #1e293b; color: #e2e8f0; border: 1px solid var(--border); }
  .btn-secondary:hover { background: #27364f; }
  button:disabled { opacity: .55; cursor: wait; }
  .summary-bar { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }
  .metric { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
  .metric .v { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .step-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; animation: fadeIn .25s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
  .step-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }
  .step-title { font-weight: 700; font-size: 15px; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .badge { font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px; }
  .b-mcp { background: rgba(56,189,248,.15); color: #7dd3fc; border: 1px solid rgba(56,189,248,.3); }
  .b-human { background: rgba(245,158,11,.15); color: #fcd34d; border: 1px solid rgba(245,158,11,.35); }
  .b-ok { background: rgba(34,197,94,.15); color: #86efac; border: 1px solid rgba(34,197,94,.3); }
  .b-fail { background: rgba(239,68,68,.15); color: #fca5a5; border: 1px solid rgba(239,68,68,.3); }
  .meta { font-size: 12px; color: var(--muted); margin-bottom: 12px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 10px 0; }
  .stage { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; }
  .stage strong { display: block; color: var(--blue); margin-bottom: 3px; text-transform: capitalize; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
  .email-box { background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 14px; font-family: ui-monospace, monospace; font-size: 12px; white-space: pre-wrap; line-height: 1.5; color: #e2e8f0; margin-top: 8px; }
  details { margin-top: 10px; }
  summary { cursor: pointer; font-size: 12px; color: var(--blue); user-select: none; }
  pre { background: #090e1a; padding: 12px; border-radius: 8px; overflow: auto; max-height: 300px; font-size: 11px; color: #cbd5e1; }
  .empty { text-align: center; padding: 54px 20px; color: var(--muted); border: 1px dashed var(--border); border-radius: 14px; }
</style>
</head>
<body>
<aside>
  <div class="brand">
    <div class="logo">A</div>
    <div>
      <h1>Amber · Demo Client</h1>
      <small>Kaya AI Track 03 MCP Suite</small>
    </div>
  </div>
  <div id="mcpStatus" class="status-pill"><span class="dot"></span> Connecting to MCP server...</div>
  <div class="sec-title">Live MCP Tools (stdio)</div>
  <div id="toolList"></div>
</aside>

<main>
  <div class="prompt-box">
    <div class="prompt-label">USER REQUEST TO AMBER</div>
    <div class="prompt-text">
      "Evaluate <strong>480V Switchgear (SWGR-480V-01)</strong> for Project Alpha: predict realistic P10–P90 lead times, check delivery risks against the schedule, simulate critical-path impact, and draft vendor clarification RFIs for any missing or unclear specs."
    </div>
    <div class="actions">
      <button id="btnFull" class="btn-primary" onclick="runFullDemo()">▶ Run Amber MCP Orchestration (4 Tools)</button>
      <button id="btnSpec" class="btn-secondary" onclick="runLiveSpec()">⚡ Call Expert 1 Live AI (Vendor A PDF)</button>
      <button class="btn-secondary" onclick="clearFeed()">Clear</button>
    </div>
  </div>

  <div id="summaryBar" class="summary-bar" style="display:none;">
    <div class="metric"><div class="k">MCP Calls</div><div class="v" id="mCalls">0</div></div>
    <div class="metric"><div class="k">Verified Quotes</div><div class="v" id="mQuotes">0/0</div></div>
    <div class="metric"><div class="k">Human Handoffs</div><div class="v" id="mHuman" style="color:var(--amber)">0</div></div>
    <div class="metric"><div class="k">Total Runtime</div><div class="v" id="mTime">0ms</div></div>
  </div>

  <div id="feed">
    <div class="empty">
      Click <strong>▶ Run Amber MCP Orchestration</strong> to watch Amber connect to <code>mcp_server.py</code> over live stdio JSON-RPC and call your specialist agents.
    </div>
  </div>
</main>

<script>
let allSteps = [];
let toolPresets = {};

async function loadTools() {
  const res = await fetch('/api/tools');
  const data = await res.json();
  toolPresets = data.presets || {};
  document.getElementById('mcpStatus').innerHTML =
    `<span class="dot"></span> MCP Connected · ${data.tools.length} tools (${data.transport})`;
  document.getElementById('toolList').innerHTML = data.tools.map(t =>
    `<button class="tool-item" onclick="callSingleTool('${esc(t.name)}', this)"><code>▶ ${esc(t.name)}</code><span>${esc(t.description)}</span></button>`
  ).join('');
}

async function callSingleTool(toolName, btnEl) {
  const orig = btnEl.innerHTML;
  btnEl.disabled = true;
  btnEl.innerHTML = `<code>⏳ ${esc(toolName)}</code><span>Running live via MCP stdio...</span>`;
  try {
    const res = await fetch('/api/call', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ tool: toolName, arguments: toolPresets[toolName] || {} })
    });
    const step = await res.json();
    step.label = `MCP Tool · ${toolName}`;
    allSteps.unshift(step);
    renderSteps();
  } finally {
    btnEl.disabled = false;
    btnEl.innerHTML = orig;
  }
}

function clearFeed() {
  allSteps = [];
  document.getElementById('summaryBar').style.display = 'none';
  document.getElementById('feed').innerHTML =
    '<div class="empty">Cleared. Click a button above to invoke your live MCP server.</div>';
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

function renderBody(step) {
  const out = step.output || {};
  const r = out.result || {};
  if (step.tool === 'predict_lead_time' && r.predictions && r.predictions[0]) {
    const p = r.predictions[0];
    const stages = (p.stage_breakdown || []).map(s =>
      `<div class="stage"><strong>${esc(s.stage.replace('_',' '))}</strong>${s.weeks_low}–${s.weeks_high} wks<br><span style="color:var(--muted)">${esc(s.source_label)}</span></div>`
    ).join('');
    return `
      <div><strong>${esc(p.item_id)} (${esc(p.vendor_id || 'Market')})</strong> — Basis: <code>${esc(p.basis)}</code> ·
      P10: <strong>${p.p10_weeks}w</strong> | P50: <strong>${p.p50_weeks}w</strong> | P90: <strong style="color:var(--amber)">${p.p90_weeks}w</strong></div>
      <div class="grid-4">${stages}</div>
    `;
  }
  if (step.tool === 'check_delivery_risk' && r.items) {
    const rows = r.items.map(it =>
      `<tr><td><code>${esc(it.item_id)}</code></td><td>${esc(it.vendor_id)}</td><td><span class="badge ${it.risk==='high'?'b-fail':it.risk==='low'?'b-ok':'b-human'}">${esc(it.risk.toUpperCase())}</span></td><td>${it.days_late ?? '—'}</td><td>${esc(it.action)}</td></tr>`
    ).join('');
    return `<table><thead><tr><th>Item</th><th>Vendor</th><th>Risk</th><th>Days Late</th><th>Recommended Action</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  if (step.tool === 'simulate_schedule_impact' && out.findings) {
    const rows = out.findings.slice(0, 5).map(f =>
      `<tr><td><code>${esc(f.topic)}</code></td><td><span class="badge ${f.status==='complies'?'b-ok':f.status==='deviates'?'b-fail':'b-human'}">${esc(f.status.toUpperCase())}</span></td><td>${esc(f.explanation)}</td></tr>`
    ).join('');
    return `<table><thead><tr><th>Milestone / Finding</th><th>Status</th><th>Critical Path & Monte Carlo Analysis</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  if (step.tool === 'draft_clarifications' && r.emails && r.emails[0]) {
    const e = r.emails[0];
    return `
      <div><strong>Subject:</strong> ${esc(e.subject)} <span class="badge b-human">Awaiting Buyer Approval</span></div>
      <div class="email-box">${esc(e.body)}</div>
    `;
  }
  if (step.tool === 'check_spec_compliance' && r.verdict) {
    const nonPass = (out.findings || []).filter(f => f.status !== 'complies').map(f =>
      `<tr><td><code>${esc(f.finding_id)}</code> ${esc(f.topic)}</td><td><span class="badge ${f.status==='deviates'?'b-fail':'b-human'}">${esc(f.status.toUpperCase())}</span></td><td>${esc(f.expected)}</td><td>${esc(f.found)}</td></tr>`
    ).join('');
    return `
      <div style="margin-bottom:8px;"><strong>Verdict:</strong> <span class="badge ${r.verdict==='passes'?'b-ok':r.verdict==='fails'?'b-fail':'b-human'}">${esc(r.verdict.toUpperCase())}</span>
      · Complies: <strong>${r.complies}</strong> · Deviates: <strong>${r.deviates}</strong> · Missing: <strong>${r.missing}</strong> · Unclear: <strong>${r.unclear}</strong> · Cost: <strong>$${out.cost_usd}</strong></div>
      <table><thead><tr><th>Requirement</th><th>Status</th><th>Spec Expected</th><th>Vendor Found</th></tr></thead><tbody>${nonPass || '<tr><td colspan="4">All requirements complied!</td></tr>'}</tbody></table>
    `;
  }
  if (out.error) {
    return `<div style="color:#fca5a5;"><strong>Structured MCP Error (${esc(out.error_type)}):</strong> ${esc(out.error)}</div>`;
  }
  if (step.tool === 'level_bids' && r.bids) {
    const rows = r.bids.map(b =>
      `<tr><td><strong>${esc(b.vendor_id)}</strong> (rev${b.revision ?? 0})</td><td>${b.leveled_price ? '$'+Number(b.leveled_price).toLocaleString() : '—'}</td><td><span class="badge ${b.spec_verdict==='passes'?'b-ok':b.spec_verdict==='fails'?'b-fail':'b-human'}">${esc(b.spec_verdict || 'n/a')}</span></td><td>${b.lead_time_weeks_min ?? '?'}–${b.lead_time_weeks_max ?? '?'} wks</td></tr>`
    ).join('');
    return `<div><strong>Recommended:</strong> <code>${esc(r.recommended_vendor_id || 'None')}</code></div><table><thead><tr><th>Vendor</th><th>Leveled Price</th><th>Spec Verdict</th><th>Lead Time</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  if (step.tool === 'discover_alternatives' && r.alternatives) {
    const rows = r.alternatives.map(a =>
      `<tr><td><strong>${esc(a.manufacturer)}</strong> · ${esc(a.model)}</td><td><span class="badge ${a.match==='full'?'b-ok':a.match==='partial'?'b-human':'b-fail'}">${esc(a.match.toUpperCase())}</span></td><td>${esc(a.spec_verdict)}</td><td><code>${esc(a.spec_check_run_id)}</code></td></tr>`
    ).join('');
    return `<div>${esc(r.summary || '')}</div><table><thead><tr><th>Catalog Alternative</th><th>Match</th><th>Expert 1 Verdict</th><th>Spec Run ID</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  if (step.tool === 'run_procurement_chain' && out.decision_memo_markdown) {
    return `<div class="email-box">${esc(out.decision_memo_markdown)}</div>`;
  }
  return `<div>${esc(r.summary || out.human_reason || 'Completed.')}</div>`;
}

function renderSteps() {
  let totalEv = 0, verEv = 0, humanCount = 0, totalMs = 0;
  allSteps.forEach(s => {
    totalMs += s.elapsed_ms || 0;
    const out = s.output || {};
    if (out.needs_human) humanCount++;
    (out.findings || []).forEach(f => (f.evidence || []).forEach(e => { totalEv++; if (e.verified) verEv++; }));
  });
  document.getElementById('summaryBar').style.display = 'grid';
  document.getElementById('mCalls').textContent = allSteps.length;
  document.getElementById('mQuotes').textContent = `${verEv}/${totalEv}`;
  document.getElementById('mHuman').textContent = humanCount;
  document.getElementById('mTime').textContent = totalMs > 1000 ? (totalMs/1000).toFixed(2)+'s' : totalMs+'ms';

  document.getElementById('feed').innerHTML = allSteps.map((s, idx) => {
    const out = s.output || {};
    const evs = (out.findings || []).flatMap(f => f.evidence || []);
    const vCount = evs.filter(e => e.verified).length;
    return `
      <div class="step-card">
        <div class="step-head">
          <div class="step-title">${idx+1}. ${esc(s.label || s.tool)}</div>
          <div class="badges">
            <span class="badge b-mcp">MCP → ${esc(s.tool)}</span>
            <span class="badge b-ok">${vCount}/${evs.length} quotes verified</span>
            ${out.needs_human ? '<span class="badge b-human">NEEDS HUMAN</span>' : '<span class="badge b-ok">AUTO-OK</span>'}
          </div>
        </div>
        <div class="meta">run_id: <code>${esc(out.run_id || 'n/a')}</code> · model: <code>${esc(out.model || 'deterministic ($0)')}</code> · cost: $${out.cost_usd ?? 0} · latency: ${s.elapsed_ms}ms</div>
        ${renderBody(s)}
        <details><summary>Inspect Raw MCP JSON Response</summary><pre>${esc(JSON.stringify(out, null, 2))}</pre></details>
      </div>
    `;
  }).join('');
}

async function runFullDemo() {
  const btn = document.getElementById('btnFull');
  btn.disabled = true; btn.textContent = '⏳ Amber calling MCP tools...';
  try {
    const res = await fetch('/api/run-demo', { method: 'POST' });
    const data = await res.json();
    allSteps = data.steps;
    renderSteps();
  } finally {
    btn.disabled = false; btn.textContent = '▶ Run Amber MCP Orchestration (4 Tools)';
  }
}

async function runLiveSpec() {
  const btn = document.getElementById('btnSpec');
  btn.disabled = true; btn.textContent = '⏳ Running live AI Spec Check (~15s)...';
  try {
    const res = await fetch('/api/call', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        tool: 'check_spec_compliance',
        arguments: {
          item_id: 'SWGR-480V-01',
          vendor_id: 'V-A',
          spec_path: 'data/spec/spec.pdf',
          product_paths: ['data/datasheets/vendor_a.pdf'],
          two_pass: true
        }
      })
    });
    const step = await res.json();
    step.label = 'Expert 1 · Live AI Spec Compliance (Vendor A PDF)';
    allSteps.unshift(step);
    renderSteps();
  } finally {
    btn.disabled = false; btn.textContent = '⚡ Call Expert 1 Live AI (Vendor A PDF)';
  }
}

loadTools();
</script>
</body>
</html>
"""

app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/tools", api_tools),
        Route("/api/call", api_call, methods=["POST"]),
        Route("/api/run-demo", api_run_demo, methods=["POST"]),
    ]
)

if __name__ == "__main__":
    import os

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8765"))
    print(f"Starting Demo Amber at http://{host}:{port} (connected to mcp_server.py via stdio)")
    uvicorn.run(app, host=host, port=port, log_level="warning")
