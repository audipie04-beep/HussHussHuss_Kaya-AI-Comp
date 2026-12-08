"""Amber demo: a small web page that calls the real MCP server and shows what each agent found.

It starts `mcp_server.py` over stdio for every call, the same way an MCP client would.
The page shows the input documents, each agent's structured output, and, for spec
findings, the PDF page with the quoted text highlighted.

Run:
    PORT=8790 .venv/bin/python scripts/amber_demo.py
Then open http://127.0.0.1:8790
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import sys
import tempfile
from contextvars import ContextVar
import time
from datetime import date, timedelta
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import pymupdf
import uvicorn
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.spec_compliance.visual_proof import _find_quote_rects  # noqa: E402

PYTHON = sys.executable
MCP_SCRIPT = str(ROOT / "mcp_server.py")
PAGE_FILE = Path(__file__).with_name("amber_demo.html")

# Saved real outputs (see data/demo/README.md). The page can load these instead of waiting on the model.
DEMO_DIR = ROOT / "data" / "demo"
SAVED = {
    "spec": DEMO_DIR / "spec_V-A.json",
    "leveler": DEMO_DIR / "leveler_case_05.json",              # with agent 1's spec verdicts
    "leveler_alone": DEMO_DIR / "leveler_case_05_alone.json",  # on its own: no spec verdicts
    "discovery": DEMO_DIR / "discovery_case_05.json",
}
# The demo's purchase orders: the switchgear is still being bid, so it has no PO yet (see data/demo/README.md).
DEMO_ORDERS = "data/demo/orders.csv"

# Only these files can be opened from the page.
DOCS: list[dict[str, str]] = [
    {"id": "spec", "group": "Project spec", "label": "Switchgear spec", "path": "data/spec/spec.pdf"},
    {"id": "vendor_a", "group": "Vendor datasheets", "label": "Vendor A datasheet", "path": "data/datasheets/vendor_a.pdf"},
    {"id": "vendor_b", "group": "Vendor datasheets", "label": "Vendor B datasheet", "path": "data/datasheets/vendor_b.pdf"},
    {"id": "vendor_c", "group": "Vendor datasheets", "label": "Vendor C datasheet", "path": "data/datasheets/vendor_c.pdf"},
    {"id": "bid_a", "group": "Bids", "label": "Vendor A bid", "path": "data/bids/case_05/vendor_a.txt"},
    {"id": "bid_b", "group": "Bids", "label": "Vendor B bid", "path": "data/bids/case_05/vendor_b.txt"},
    {"id": "bid_c", "group": "Bids", "label": "Vendor C bid", "path": "data/bids/case_05/vendor_c.txt"},
    {"id": "orders", "group": "Schedule", "label": "Purchase orders", "path": DEMO_ORDERS},
    {"id": "schedule", "group": "Schedule", "label": "Need-by dates", "path": "data/schedule/schedule.csv"},
    {"id": "activities", "group": "Schedule", "label": "Project activities", "path": "data/schedule/activities.csv"},
    {"id": "market", "group": "Market data", "label": "Lead-time sources", "path": "data/lead_times/market.csv"},
    {"id": "cat_siemens", "group": "Alternatives catalog", "label": "Siemens WL datasheet", "path": "data/datasheets/real/siemens_wl.pdf"},
    {"id": "cat_abb", "group": "Alternatives catalog", "label": "ABB ReliaGear datasheet", "path": "data/datasheets/real/abb_reliagear_lv_sg.pdf"},
    {"id": "pa_po", "group": "Post-award & history", "label": "Purchase order (PO)", "path": "data/post_award/clean/po.txt"},
    {"id": "pa_oa", "group": "Post-award & history", "label": "Order acknowledgment", "path": "data/post_award/sneaky/oa.txt"},
    {"id": "pa_rc", "group": "Post-award & history", "label": "Delivery receipt", "path": "data/post_award/sneaky/receipt.txt"},
    {"id": "pa_inv", "group": "Post-award & history", "label": "Supplier invoice", "path": "data/post_award/sneaky/invoice.txt"},
    {"id": "vendor_hist", "group": "Post-award & history", "label": "Past vendor orders (simulated)", "path": "data/vendor_history/past_orders.csv"},
]
DOC_BY_ID = {d["id"]: d for d in DOCS}
DOC_BY_FILE = {Path(d["path"]).name: d for d in DOCS}
UPLOADED_DOCS: dict[str, Path] = {}
UPLOADED_BY_FILE: dict[str, str] = {}
UPLOAD_DIR = ROOT / "output" / "uploads"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB safety cap

STATUS_COLORS = {
    "deviates": (0.86, 0.15, 0.15),
    "missing": (0.85, 0.47, 0.02),
    "unclear": (0.85, 0.47, 0.02),
    "complies": (0.09, 0.64, 0.29),
}


def _extract_json(call_result: Any) -> dict[str, Any]:
    if getattr(call_result, "structuredContent", None):
        sc = call_result.structuredContent
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    text = call_result.content[0].text
    return json.loads(text)


def _server_params() -> StdioServerParameters:
    # Forward the environment so API keys and KAYA_MODEL reach the MCP server process.
    return StdioServerParameters(command=PYTHON, args=[MCP_SCRIPT], cwd=str(ROOT), env=dict(os.environ))


def _load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


LIVE_TIMEOUT_S = int(os.getenv("DEMO_LIVE_TIMEOUT", "90"))

SPEC_LIVE_ARGS = {
    "item_id": "SWGR-480V-01",
    "vendor_id": "V-A",
    "spec_path": "data/spec/spec.pdf",
    "product_paths": ["data/datasheets/vendor_a.pdf"],
    "two_pass": True,
}


# Highlighted-PDF proof reports (report.html plus page images), served under /proofs.
PROOFS_ROOT = ROOT / "output" / "proofs"
PROOFS_ROOT.mkdir(parents=True, exist_ok=True)


def _spec_proof_url(out: dict[str, Any]) -> str | None:
    """Highlighted-PDF report for a spec compliance output, made once per run. No model call: it only marks,
    on the PDF pages, the quotes the run already verified."""
    run_id = re.sub(r"[^A-Za-z0-9_-]+", "_", str(out.get("run_id") or ""))
    if not run_id or not out.get("findings"):
        return None
    folder = PROOFS_ROOT / f"run_{run_id}"
    if not (folder / "report.html").exists():
        from agents.spec_compliance.visual_proof import render_visual_proofs
        from shared.documents import load
        from shared.schemas import Finding

        docs = {}
        for f in out["findings"]:
            for ev in f.get("evidence", []):
                d = DOC_BY_FILE.get(ev.get("file", ""))
                if d and ev["doc_id"] not in docs:
                    docs[ev["doc_id"]] = load(ROOT / d["path"], ev["doc_id"])
        if not docs:
            return None
        res = out.get("result") or {}
        render_visual_proofs(findings=[Finding.model_validate(f) for f in out["findings"]], docs=list(docs.values()),
                             output_dir=folder, item_id=out.get("item_id", ""), vendor_id=res.get("vendor_id"),
                             verdict=res.get("verdict", "needs_review"))
    return f"/proofs/run_{run_id}/report.html"


# ---------- documents ----------

def _doc_path(doc_id: str) -> Path:
    if doc_id in UPLOADED_DOCS:
        return UPLOADED_DOCS[doc_id]
    doc = DOC_BY_ID.get(doc_id)
    if not doc:
        raise KeyError(doc_id)
    return ROOT / doc["path"]


def _doc_info(doc: dict[str, str]) -> dict[str, Any]:
    path = ROOT / doc["path"]
    info: dict[str, Any] = {k: doc[k] for k in ("id", "group", "label")}
    info["file"] = path.name
    if path.suffix == ".pdf":
        with pymupdf.open(path) as pdf:
            info.update(kind="pdf", pages=pdf.page_count)
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8") as fh:
            info.update(kind="csv", rows=max(sum(1 for _ in fh) - 1, 0))
    else:
        info.update(kind="text")
    return info


@lru_cache(maxsize=512)
def _render(doc_id: str, page_no: int, quote: str, status: str, crop: bool) -> tuple[bytes, bool]:
    """Render a PDF page as PNG. With a quote, highlight it; with crop, cut to the lines around it."""
    with pymupdf.open(_doc_path(doc_id)) as pdf:
        if not 1 <= page_no <= pdf.page_count:
            raise IndexError(page_no)
        page = pdf[page_no - 1]
        rects = _find_quote_rects(page, quote) if quote else []
        clip = None
        if rects:
            color = STATUS_COLORS.get(status, (0.98, 0.8, 0.1))
            annot = page.add_highlight_annot(rects)
            annot.set_colors(stroke=color)
            annot.set_opacity(0.35)
            annot.update()
            box = pymupdf.Rect(rects[0])
            for r in rects[1:]:
                box |= r
            page.draw_rect(box + (-4, -1, 4, 1), color=color, width=1.6)
            if crop:
                pr = page.rect
                x0 = max(pr.x0, box.x0 - 24)
                x1 = min(pr.x1, max(box.x1 + 24, x0 + 360))
                clip = pymupdf.Rect(x0, max(pr.y0, box.y0 - 34), x1, min(pr.y1, box.y1 + 34))
        pix = page.get_pixmap(dpi=200 if crop else 120, clip=clip, annots=True)
        return pix.tobytes("png"), bool(rects)


async def api_docs(request: Request) -> JSONResponse:
    return JSONResponse([_doc_info(d) for d in DOCS] + _library_uploads())


LIBRARY_DIR = ROOT / "output" / "library"


def _library_uploads() -> list[dict[str, Any]]:
    """Files added to the library from the setup screen. Uploaded PDFs can be checked against the spec."""
    out = []
    for path in sorted(LIBRARY_DIR.glob("*")) if LIBRARY_DIR.exists() else []:
        doc_id = f"lib_{path.stem}"
        UPLOADED_DOCS[doc_id] = path
        UPLOADED_BY_FILE[path.name] = doc_id
        info: dict[str, Any] = {"id": doc_id, "group": "Uploaded", "label": path.name, "file": path.name, "uploaded": True}
        if path.suffix.lower() == ".pdf":
            try:
                with pymupdf.open(path) as pdf:
                    info.update(kind="pdf", pages=pdf.page_count)
            except Exception:  # a damaged PDF still shows, marked unreadable
                info.update(kind="pdf", pages=None, error="Can't be read as a PDF")
        else:
            info.update(kind="text")
        out.append(info)
    return out


async def api_library_upload(request: Request) -> JSONResponse:
    form = await request.form()
    files = [f for f in form.getlist("files") if hasattr(f, "read")]
    if not files:
        return JSONResponse({"error": "Choose at least one file to add."}, status_code=400)
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    added = []
    for f in files:
        data = await f.read()
        try:
            _save_upload(getattr(f, "filename", "document.pdf"), data, LIBRARY_DIR, "document")
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        added.append(Path(getattr(f, "filename", "document.pdf")).name)
    return JSONResponse({"added": added, "docs": [_doc_info(d) for d in DOCS] + _library_uploads()})


async def api_doc_text(request: Request) -> JSONResponse:
    try:
        path = _doc_path(request.query_params.get("doc", ""))
    except KeyError:
        return JSONResponse({"error": "unknown document"}, status_code=404)
    if path.suffix == ".pdf":
        return JSONResponse({"error": "pdf: use /api/page"}, status_code=400)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".csv":
        return JSONResponse({"kind": "csv", "rows": list(csv.reader(io.StringIO(text)))})
    return JSONResponse({"kind": "text", "text": text})


async def api_page(request: Request) -> Response:
    """PNG of one PDF page. Optional quote/status highlight it; crop=1 cuts to the quoted lines."""
    q = request.query_params
    doc_id = q.get("doc", "")
    if doc_id not in DOC_BY_ID and doc_id not in UPLOADED_DOCS:
        fname = q.get("file", "")
        if fname in UPLOADED_BY_FILE:
            doc_id = UPLOADED_BY_FILE[fname]
        elif fname in DOC_BY_FILE:
            doc_id = DOC_BY_FILE[fname]["id"]
    try:
        png, found = _render(doc_id, int(q.get("page", "1")), q.get("quote", ""), q.get("status", ""), q.get("crop") == "1")
    except (KeyError, IndexError, ValueError):
        return Response(status_code=404)
    return Response(png, media_type="image/png", headers={"X-Quote-Found": "1" if found else "0", "Cache-Control": "no-cache"})


# ---------- agents and how they feed each other ----------

TOOLS = {
    "spec": "check_spec_compliance",
    "leveler": "level_bids",
    "lead_time": "predict_lead_time",
    "delivery": "check_delivery_risk",
    "schedule": "simulate_schedule_impact",
    "drafts": "draft_clarifications",
    "discovery": "discover_alternatives",
    "post_award": "audit_post_award",
    "scorecard": "score_vendors",
}
NAMES = {"spec": "Spec compliance", "leveler": "Bid leveler", "lead_time": "Lead-time predictor",
         "delivery": "Delivery risk", "schedule": "Schedule impact", "drafts": "Clarification drafter",
         "discovery": "Product discovery", "post_award": "Post-award auditor", "scorecard": "Seller scorecard"}
# Which agents' outputs each agent can use. All of them are optional: as Kaya's brief asks, every agent
# also works on its own from its own documents. When these outputs exist, the agent uses them.
USES: dict[str, list[str]] = {
    "spec": [],
    "leveler": ["spec"],
    "lead_time": ["leveler"],
    "delivery": ["leveler"],
    "schedule": ["delivery"],
    "drafts": ["spec", "leveler", "delivery"],
    "discovery": ["spec", "delivery"],
    "post_award": [],
    "scorecard": ["leveler"],
}
ORDER = list(TOOLS)
LLM_AGENTS = ("spec", "leveler", "discovery")  # these call Gemini; the page can load saved real runs of them
LIVE_TIMEOUTS = {"discovery": max(LIVE_TIMEOUT_S, 240)}  # it runs the spec check once per candidate product

SWGR_ITEM = {"item_id": "SWGR-480V-01", "description": "480V 2000A UL 1558 switchgear"}
BASE_ARGS: dict[str, dict[str, Any]] = {
    "lead_time": {
        "as_of": "2026-12-06",
        "order_date": "2026-12-10",
        "items": [
            {"item_id": "XFMR-2000KVA-01", "description": "2000 kVA pad-mounted transformer"},
            {"item_id": "GEN-500KW-01", "description": "500 kW diesel generator"},
        ],
    },
    "delivery": {
        "schedule_path": "data/schedule/schedule.csv",
        "orders_path": DEMO_ORDERS,
        "order_date": "2026-12-10",
        "today": "2026-12-06",
    },
    "schedule": {"activities_path": "data/schedule/activities.csv", "data_date": "2026-12-06", "simulations": 500, "seed": 42},
    "drafts": {
        "item_id": "SWGR-480V-01",
        "project_name": "Project Alpha",
        "buyer_name": "Amber (draft for buyer approval)",
        "response_due_date": "2026-12-10",
    },
    "discovery": {
        "item_id": "SWGR-480V-01",
        "spec_path": "data/spec/spec.pdf",
        "catalog_dir": "data/datasheets/real",
        "order_date": "2026-12-10",
    },
    "post_award": {
        "item_id": "SWGR-480V-01",
        "po_path": "data/post_award/clean/po.txt",
        "acknowledgment_path": "data/post_award/sneaky/oa.txt",
        "receipt_path": "data/post_award/sneaky/receipt.txt",
        "invoice_path": "data/post_award/sneaky/invoice.txt",
    },
    "scorecard": {
        "item_id": "SWGR-480V-01",
        "history_path": "data/vendor_history/past_orders.csv",
        "as_of": "2026-12-06",
    },
}
BID_CASE = ROOT / "data" / "bids" / "case_05" / "input.json"


def _bid_case() -> dict[str, Any]:
    return json.loads(BID_CASE.read_text(encoding="utf-8")) if BID_CASE.exists() else {}


def _ref(dep: str, out: dict[str, Any]) -> str:
    return f"<output of {TOOLS[dep]}, run {out.get('run_id', '?')}>"


def _delivery_bids(leveler_output: dict[str, Any]) -> list[dict[str, Any]]:
    """The bid leveler's bids in the form the delivery check takes (same wiring as run_procurement_chain)."""
    paths = {b["vendor_id"]: b["path"] for b in _bid_case().get("bids", [])}
    out = []
    for b in (leveler_output.get("result") or {}).get("bids", []):
        vid = b["vendor_id"]
        lead = next((f for f in leveler_output.get("findings", []) if f.get("topic") == f"{vid}/lead_time" and f.get("evidence")), None)
        out.append({"vendor_id": vid, "path": paths.get(vid, ""), "lead_time_weeks_min": b.get("lead_time_weeks_min"),
                    "lead_time_weeks_max": b.get("lead_time_weeks_max"),
                    "lead_time_quote": lead["evidence"][0]["quote"] if lead else None,
                    "leveled_price": b.get("leveled_price"), "spec_verdict": b.get("spec_verdict")})
    return out


def _discovery_reason(use: dict[str, Any]) -> tuple[str | None, str | None]:
    """Why to look for alternatives (same rule as run_procurement_chain), and the need-by date if known."""
    failed = ((use.get("spec") or {}).get("result") or {}).get("verdict") == "fails"
    bids = ((use.get("delivery") or {}).get("result") or {}).get("bids") or []
    late = bool(bids) and all((b.get("days_late") or 0) > 0 for b in bids)
    reason = "both" if failed and late else "failed_spec" if failed else "too_late" if late else None
    return reason, (bids[0].get("need_by") if bids else None)


# Review parameters from the setup screen (order date and as-of date), for the request being handled.
PARAMS: ContextVar[dict[str, str]] = ContextVar("PARAMS", default={})
DATE_ARGS = {"order_date": "order_date", "as_of": ("as_of", "today", "data_date")}


def _params(body: dict[str, Any]) -> dict[str, str]:
    """Only well-formed YYYY-MM-DD dates are accepted."""
    raw = body.get("params") or {}
    out = {}
    for k in ("order_date", "as_of"):
        v = str(raw.get(k) or "").strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            out[k] = v
    return out


def _apply_params(args: dict[str, Any], shown: dict[str, Any]) -> None:
    p = PARAMS.get()
    for src, names in DATE_ARGS.items():
        for name in (names if isinstance(names, tuple) else (names,)):
            if src in p and name in args:
                args[name] = shown[name] = p[src]


def _wire(key: str, inputs: dict[str, Any], cut: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Arguments for one agent: its own documents, plus whichever upstream outputs exist. `cut` leaves one out.

    Returns (arguments sent, arguments shown on the page with big outputs replaced by a reference).
    """
    args = json.loads(json.dumps(BASE_ARGS.get(key, {})))
    shown = json.loads(json.dumps(args))
    use = {d: inputs[d] for d in USES[key] if d != cut and inputs.get(d)}
    if key == "lead_time":
        if "leveler" in use:
            args["bid_leveler_outputs"] = [use["leveler"]]
            shown["bid_leveler_outputs"] = [_ref("leveler", use["leveler"])]
        else:  # no bids: the switchgear gets a market-only estimate
            args["items"] = [SWGR_ITEM, *args["items"]]
            shown["items"] = args["items"]
    elif key == "delivery":
        if "leveler" in use:
            bids = _delivery_bids(use["leveler"])
            rec = (use["leveler"].get("result") or {}).get("recommended_vendor_id")
            args.update(item_id="SWGR-480V-01", bids=bids, recommended_vendor_id=rec)
            shown.update(item_id="SWGR-480V-01", bids=bids, recommended_vendor_id=rec)
    elif key == "schedule":
        if "delivery" in use:
            args["delivery_outputs"] = [use["delivery"]]
            shown["delivery_outputs"] = [_ref("delivery", use["delivery"])]
    elif key == "drafts":
        for dep, param in (("spec", "spec_outputs"), ("leveler", "bid_outputs"), ("delivery", "delivery_outputs")):
            if dep in use:
                args[param] = [use[dep]]
                shown[param] = [_ref(dep, use[dep])]
    elif key == "leveler":
        case = _bid_case()
        args = {"item_id": case.get("item_id", "SWGR-480V-01"), "bids": case.get("bids", [])}
        if "spec" in use:  # spec verdicts (agent 1's replaces the case file's for its vendor) and datasheets
            verdicts = dict(case.get("spec_verdicts", {}))
            spec_res = use["spec"].get("result") or {}
            if spec_res.get("vendor_id") and spec_res.get("verdict"):
                verdicts[spec_res["vendor_id"]] = spec_res["verdict"]
            args.update(spec_verdicts=verdicts, spec_documents=case.get("spec_documents", {}))
        shown = json.loads(json.dumps(args))
    elif key == "discovery":
        reason, need_by = _discovery_reason(use)
        if reason:
            args["reason"] = reason
        if need_by:
            args["need_by_date"] = need_by
        shown = json.loads(json.dumps(args))
    elif key == "spec":
        args, shown = dict(SPEC_LIVE_ARGS), dict(SPEC_LIVE_ARGS)
    elif key == "scorecard":
        if "leveler" in use:
            args["bid_leveler_output"] = use["leveler"]
            shown["bid_leveler_output"] = _ref("leveler", use["leveler"])
    _apply_params(args, shown)
    return args, shown


def _used(key: str, inputs: dict[str, Any], cut: str | None = None) -> dict[str, str | None]:
    """Run ID of each upstream output the agent used (None: it ran without it)."""
    return {d: (inputs.get(d) or {}).get("run_id") if d != cut else None for d in USES[key]}


@asynccontextmanager
async def _session():
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def _call(session: ClientSession, key: str, inputs: dict[str, Any], cut: str | None = None) -> dict[str, Any]:
    args, shown = _wire(key, inputs, cut)
    t0 = time.perf_counter()
    data = _extract_json(await session.call_tool(TOOLS[key], args))
    step = {"key": key, "tool": TOOLS[key], "arguments": shown, "output": data, "saved": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000), "used": _used(key, inputs, cut)}
    if key == "spec" and "error" not in data:
        step["proof_url"] = _spec_proof_url(data)
    return step


def _saved_step(key: str, inputs: dict[str, Any], cut: str | None = None) -> dict[str, Any]:
    """A saved real run of an LLM agent, picked to match the inputs it would get. Raises if there is none."""
    has = {d for d in USES[key] if d != cut and inputs.get(d)}
    path = SAVED["leveler_alone"] if key == "leveler" and "spec" not in has else SAVED[key]
    out = _load_json(path)
    if out is None:
        raise FileNotFoundError(f"There is no saved run of the {NAMES[key].lower()} for these inputs. Run it live.")
    step = {"key": key, "tool": TOOLS[key], "arguments": _wire(key, inputs, cut)[1], "output": out, "saved": True,
            "elapsed_ms": None, "used": _used(key, inputs, cut)}
    if key == "spec":
        step["proof_url"] = _spec_proof_url(out)
    if key == "leveler" and "spec" in has:
        # Say so if agent 1's current verdict differs from the one the saved bid run used.
        spec_res = (inputs.get("spec") or {}).get("result") or {}
        vid, verdict = spec_res.get("vendor_id"), spec_res.get("verdict")
        saved_verdict = next((b.get("spec_verdict") for b in out.get("result", {}).get("bids", []) if b.get("vendor_id") == vid), None)
        if vid and verdict and saved_verdict and verdict != saved_verdict:
            step["warning"] = (f"This saved bid run used {vid} = {saved_verdict}, but the spec check now says {verdict}. "
                               "Run the bid leveler live to use the new verdict.")
    if key == "discovery":
        reason = _discovery_reason({d: inputs[d] for d in has})[0]
        saved_reason = (out.get("result") or {}).get("reason")
        if reason != saved_reason:
            step["warning"] = ("This saved run was made when agent 1 said Vendor A fails the spec and agent 4 said every "
                               "bid is late. The current inputs differ, so run it live for an exact answer.")
    return step


async def _mcp_list_tools() -> list[dict[str, Any]]:
    async with _session() as session:
        res = await session.list_tools()
        return [{"name": t.name, "description": (t.description or "").strip().splitlines()[0] if t.description else ""} for t in res.tools]


async def _body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _inputs(body: dict[str, Any]) -> dict[str, Any]:
    raw = body.get("inputs") or {}
    return {k: v for k, v in raw.items() if k in TOOLS and isinstance(v, dict) and "result" in v}


async def api_tools(request: Request) -> JSONResponse:
    return JSONResponse({"status": "connected", "transport": "stdio", "tools": await _mcp_list_tools()})


async def _live(key: str, inputs: dict[str, Any], cut: str | None = None) -> JSONResponse | dict[str, Any]:
    async def run() -> dict[str, Any]:
        async with _session() as session:
            return await _call(session, key, inputs, cut)

    timeout = LIVE_TIMEOUTS.get(key, LIVE_TIMEOUT_S)
    try:
        step = await asyncio.wait_for(run(), timeout=timeout)
    except TimeoutError:
        return JSONResponse({"error": f"No answer within {timeout} s. The model provider may be busy; the previous result is kept."}, status_code=504)
    if "error" in step["output"]:
        return JSONResponse({"error": f"{NAMES[key]} failed: {step['output']['error'][:300]}"}, status_code=502)
    return step


async def api_run_agent(request: Request) -> JSONResponse:
    """Run one agent. It uses whichever upstream outputs the page sends, and runs on its own without them.

    For the LLM agents, mode "saved" loads a saved real run and mode "live" calls the model.
    """
    body = await _body(request)
    key, inputs = body.get("key"), _inputs(body)
    PARAMS.set(_params(body))
    if key not in TOOLS:
        return JSONResponse({"error": f"unknown agent {key!r}"}, status_code=400)
    if key in LLM_AGENTS and body.get("mode") != "live":
        try:
            return JSONResponse({"step": _saved_step(key, inputs)})
        except FileNotFoundError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
    # Allow toggling Clean vs. Sneaky sample docs on Agent 8 (post_award).
    if key == "post_award" and body.get("case") in ("clean", "sneaky"):
        case_dir = body["case"]
        custom_args = {
            "item_id": "SWGR-480V-01",
            "po_path": "data/post_award/clean/po.txt",
            "acknowledgment_path": f"data/post_award/{case_dir}/oa.txt",
            "receipt_path": f"data/post_award/{case_dir}/receipt.txt",
            "invoice_path": f"data/post_award/{case_dir}/invoice.txt",
        }
        t0 = time.perf_counter()
        async with _session() as session:
            data = _extract_json(await session.call_tool(TOOLS[key], custom_args))
        return JSONResponse({
            "step": {
                "key": key, "tool": TOOLS[key], "arguments": custom_args, "output": data,
                "saved": False, "case": case_dir,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000), "used": {},
            }
        })
    step = await _live(key, inputs)
    return step if isinstance(step, JSONResponse) else JSONResponse({"step": step})


async def api_run_demo(request: Request) -> JSONResponse:
    """Run all agents in order, each on the outputs of the ones before it.

    The LLM agents reuse what the page already has (saved or live); otherwise their saved real runs.
    """
    body = await _body(request)
    page = _inputs(body)
    PARAMS.set(_params(body))
    only = set(body.get("agents") or ORDER)  # the agents whose documents are in the review packet
    t0 = time.perf_counter()
    inputs: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    async with _session() as session:
        for key in ORDER:
            if key not in only:
                continue
            if key in LLM_AGENTS and page.get(key):  # keep the page's own result (it may be a live run)
                saved_id = (_load_json(SAVED[key]) or {}).get("run_id")
                step = {"key": key, "tool": TOOLS[key], "arguments": _wire(key, inputs)[1], "output": page[key],
                        "saved": page[key].get("run_id") == saved_id, "elapsed_ms": None, "used": _used(key, inputs)}
                if key == "spec":
                    step["proof_url"] = _spec_proof_url(page[key])
            elif key in LLM_AGENTS:
                step = _saved_step(key, inputs)
            else:
                step = await _call(session, key, inputs)
            inputs[key] = step["output"]
            steps.append(step)
    return JSONResponse({"total_elapsed_ms": round((time.perf_counter() - t0) * 1000), "steps": steps})


# What-if: move every need-by date and milestone target by N days, then run delivery risk and the schedule
# simulator again. Both use no AI model, so this is instant and free. The shifted files are temporary copies;
# the project's own files are never changed.
WHATIF_RANGE = (-90, 180)


def _shift_csv(src: Path, dst: Path, column: str, days: int) -> None:
    rows = list(csv.DictReader(src.open(newline="", encoding="utf-8")))
    for row in rows:
        if (row.get(column) or "").strip():
            row[column] = (date.fromisoformat(row[column].strip()) + timedelta(days=days)).isoformat()
    with dst.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


async def api_whatif(request: Request) -> JSONResponse:
    """Shift need-by dates and milestone targets by `shift_days`, then run delivery risk and the schedule
    simulator on the page's outputs (delivery uses the bids if agent 2 has run)."""
    body = await _body(request)
    try:
        days = int(body.get("shift_days", 0))
    except (TypeError, ValueError):
        return JSONResponse({"error": "shift_days must be a whole number"}, status_code=400)
    days = max(WHATIF_RANGE[0], min(WHATIF_RANGE[1], days))
    inputs = _inputs(body)
    with tempfile.TemporaryDirectory(prefix="amber_whatif_") as tmp:
        sched, acts = Path(tmp) / "schedule.csv", Path(tmp) / "activities.csv"
        _shift_csv(ROOT / BASE_ARGS["delivery"]["schedule_path"], sched, "need_by_date", days)
        _shift_csv(ROOT / BASE_ARGS["schedule"]["activities_path"], acts, "milestone_target", days)
        t0 = time.perf_counter()
        steps = []
        async with _session() as session:
            for key, path_arg, path in (("delivery", "schedule_path", sched), ("schedule", "activities_path", acts)):
                args, shown = _wire(key, inputs)
                args[path_arg] = shown[path_arg] = str(path)
                if key == "schedule" and steps:  # the schedule uses the shifted delivery result just made
                    args["delivery_outputs"] = [steps[0]["output"]]
                    shown["delivery_outputs"] = [_ref("delivery", steps[0]["output"])]
                s0 = time.perf_counter()
                data = _extract_json(await session.call_tool(TOOLS[key], args))
                if "error" in data:
                    return JSONResponse({"error": f"{NAMES[key]} failed: {str(data['error'])[:300]}"}, status_code=502)
                used = _used(key, {**inputs, "delivery": steps[0]["output"]} if steps else inputs)
                steps.append({"key": key, "tool": TOOLS[key], "arguments": shown, "output": data, "saved": False,
                              "elapsed_ms": round((time.perf_counter() - s0) * 1000), "used": used, "whatif_days": days})
    return JSONResponse({"shift_days": days, "total_elapsed_ms": round((time.perf_counter() - t0) * 1000), "steps": steps})


# Links between agents that the page can cut. Cutting re-runs the downstream agent without that one input.
LINKS = {
    "spec_bids": ("spec", "leveler"),
    "bids_lead_time": ("leveler", "lead_time"),
    "bids_delivery": ("leveler", "delivery"),
    "delivery_schedule": ("delivery", "schedule"),
    "delivery_drafts": ("delivery", "drafts"),
    "spec_drafts": ("spec", "drafts"),
    "bids_drafts": ("leveler", "drafts"),
}


async def api_ripple(request: Request) -> JSONResponse:
    """Cut one link: run the downstream agent again on the page's outputs, minus the upstream one."""
    body = await _body(request)
    link, inputs = body.get("link"), _inputs(body)
    if link not in LINKS:
        return JSONResponse({"error": f"unknown link {link!r}"}, status_code=400)
    src, dst = LINKS[link]
    if not inputs.get(src):
        return JSONResponse({"error": f"Run the {NAMES[src].lower()} first: there is no link to cut yet."}, status_code=409)
    if dst in LLM_AGENTS and body.get("mode") != "live":
        try:
            return JSONResponse({"link": link, "without": _saved_step(dst, inputs, cut=src)})
        except FileNotFoundError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
    step = await _live(dst, inputs, cut=src)
    return step if isinstance(step, JSONResponse) else JSONResponse({"link": link, "without": step})


def _save_upload(raw_name: str, data: bytes, run_dir: Path, prefix: str) -> tuple[Path, str]:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name or f"{prefix}.pdf").name)
    if Path(safe).suffix.lower() not in (".pdf", ".txt", ".md"):
        raise ValueError(f"Unsupported file type for {safe!r}; upload a .pdf or .txt file.")
    if len(data) == 0:
        raise ValueError(f"Uploaded file {safe!r} is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded file {safe!r} exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
    dest = run_dir / safe
    dest.write_bytes(data)
    doc_id = f"up_{run_dir.name}_{dest.stem}"
    UPLOADED_DOCS[doc_id] = dest
    UPLOADED_BY_FILE[safe] = doc_id
    return dest, doc_id


async def api_upload_spec(request: Request) -> JSONResponse:
    """Fast live Spec Compliance check on user-uploaded PDF/TXT files via MCP."""
    form = await request.form()
    datasheet = form.get("datasheet")
    lib_name = Path(str(form.get("library_file") or "")).name
    if lib_name and (LIBRARY_DIR / lib_name).is_file():
        class _LibFile:  # a library file read as if it were uploaded again
            filename = lib_name
            async def read(self) -> bytes:
                return (LIBRARY_DIR / lib_name).read_bytes()
        datasheet = _LibFile()
    if datasheet is None or not hasattr(datasheet, "read"):
        return JSONResponse({"error": "Please attach a vendor datasheet (.pdf or .txt)."}, status_code=400)

    run_tag = uuid4().hex[:8]
    run_dir = UPLOAD_DIR / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        ds_bytes = await datasheet.read()
        ds_path, _ = _save_upload(getattr(datasheet, "filename", "datasheet.pdf"), ds_bytes, run_dir, "datasheet")

        spec_file = form.get("spec")
        if spec_file is not None and hasattr(spec_file, "read"):
            sp_bytes = await spec_file.read()
            if sp_bytes:
                sp_path, _ = _save_upload(getattr(spec_file, "filename", "spec.pdf"), sp_bytes, run_dir, "spec")
                spec_path_str = str(sp_path)
            else:
                spec_path_str = "data/spec/spec.pdf"
        else:
            spec_path_str = "data/spec/spec.pdf"
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    vendor_id = str(form.get("vendor_id") or "").strip() or ds_path.stem
    item_id = str(form.get("item_id") or "").strip() or "SWGR-480V-01"
    fast_mode = str(form.get("fast_mode", "true")).strip().lower() not in ("false", "0", "no")

    proof_dir = ROOT / "output" / "proofs" / f"up_{run_tag}"
    args = {
        "item_id": item_id,
        "vendor_id": vendor_id,
        "spec_path": spec_path_str,
        "product_paths": [str(ds_path)],
        "two_pass": not fast_mode,
        "enable_self_repair": True,
        "highlight_dir": str(proof_dir),
    }

    async def _run_uploaded() -> dict[str, Any]:
        t0 = time.perf_counter()
        async with _session() as session:
            data = _extract_json(await session.call_tool("check_spec_compliance", args))
        proof_url = f"/proofs/up_{run_tag}/report.html" if (proof_dir / "report.html").exists() else None
        return {
            "key": "spec",
            "tool": "check_spec_compliance",
            "arguments": args,
            "output": data,
            "saved": False,
            "uploaded": True,
            "proof_url": proof_url,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            "used": {},
        }

    timeout = LIVE_TIMEOUTS.get("spec", LIVE_TIMEOUT_S)
    try:
        step = await asyncio.wait_for(_run_uploaded(), timeout=timeout)
    except TimeoutError:
        return JSONResponse({"error": f"Upload check timed out after {timeout} s."}, status_code=504)
    if "error" in step["output"]:
        return JSONResponse({"error": f"Spec compliance failed: {step['output']['error'][:300]}"}, status_code=502)
    return JSONResponse({"step": step})


# ---------- reviews: a person's decision on a finding, kept as an append-only audit log ----------
REVIEWS_PATH = Path(os.getenv("AMBER_REVIEWS_PATH", str(ROOT / "output" / "reviews.jsonl")))
DECISIONS = {"confirmed": "Confirmed, act on it", "accepted": "Accepted as is", "not_an_issue": "Not an issue",
             "reopened": "Reopened"}


def _review_log() -> list[dict[str, Any]]:
    if not REVIEWS_PATH.exists():
        return []
    return [json.loads(line) for line in REVIEWS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def _latest_reviews() -> dict[str, dict[str, Any]]:
    """The newest entry for each finding key; a "reopened" entry means it is open again."""
    latest: dict[str, dict[str, Any]] = {}
    for entry in _review_log():
        latest[entry["key"]] = entry
    return {k: v for k, v in latest.items() if v.get("decision") != "reopened"}


async def api_reviews(request: Request) -> JSONResponse:
    return JSONResponse({"reviews": _latest_reviews(), "decisions": DECISIONS})


async def api_review(request: Request) -> JSONResponse:
    """Record decisions for one or more findings. Body: {reviewer, decision, note, findings: [{key, ...}]}."""
    body = await _body(request)
    reviewer = str(body.get("reviewer") or "").strip()[:80]
    decision = body.get("decision")
    items = body.get("findings") or []
    if not reviewer:
        return JSONResponse({"error": "Enter your name so the review log shows who decided."}, status_code=400)
    if decision not in DECISIONS:
        return JSONResponse({"error": f"Unknown decision {decision!r}."}, status_code=400)
    if not items or not all(isinstance(i, dict) and i.get("key") for i in items):
        return JSONResponse({"error": "No findings to review."}, status_code=400)
    note = str(body.get("note") or "").strip()[:1000]
    at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    REVIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    keep = ("key", "agent", "run_id", "finding_id", "item_id", "topic", "status")
    with REVIEWS_PATH.open("a", encoding="utf-8") as f:
        for i in items:
            entry = {k: str(i.get(k, ""))[:300] for k in keep}
            entry.update(decision=decision, note=note, reviewer=reviewer, at=at)
            f.write(json.dumps(entry) + "\n")
    return JSONResponse({"saved": len(items), "reviews": _latest_reviews()})


async def api_reviews_csv(request: Request) -> Response:
    """The full review log, every decision in order, as CSV."""
    buf = io.StringIO()
    cols = ["at", "reviewer", "decision", "note", "agent", "item_id", "topic", "status", "run_id", "finding_id", "key"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(_review_log())
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="amber_review_log.csv"'})


async def index(request: Request) -> HTMLResponse:
    return HTMLResponse(PAGE_FILE.read_text(encoding="utf-8"))



app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/tools", api_tools),
        Route("/api/docs", api_docs),
        Route("/api/doc", api_doc_text),
        Route("/api/page", api_page),
        Route("/api/run-agent", api_run_agent, methods=["POST"]),
        Route("/api/run-demo", api_run_demo, methods=["POST"]),
        Route("/api/ripple", api_ripple, methods=["POST"]),
        Route("/api/whatif", api_whatif, methods=["POST"]),
        Route("/api/reviews", api_reviews),
        Route("/api/library/upload", api_library_upload, methods=["POST"]),
        Route("/api/review", api_review, methods=["POST"]),
        Route("/api/reviews.csv", api_reviews_csv),
        Route("/api/upload-spec", api_upload_spec, methods=["POST"]),
        Mount("/proofs", app=StaticFiles(directory=str(PROOFS_ROOT)), name="proofs"),
    ]
)

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8765"))
    print(f"Amber demo at http://127.0.0.1:{port} (calls mcp_server.py over stdio)")
    uvicorn.run(app, host=host, port=port, log_level="warning")
