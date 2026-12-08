"""HussHussHuss — Kaya AI Grand Challenge (Track 03) MCP Server.

Exposes all 7 construction procurement specialist agents as MCP tools for Kaya's
main agent Amber (plus `run_procurement_chain` for end-to-end orchestration with
a 1-page Decision Memo and linked `run_id` audit trail).

Every tool returns structured JSON conforming to `shared.schemas.AgentOutput`,
cites exact verified quotes, reports confidence/cost/time, and hands off to a
human (`needs_human: true`) whenever evidence is missing, unverified, or risky.

Run (stdio — default for Amber / Claude Desktop / MCP Inspector):
    python mcp_server.py

Run (HTTP):
    python mcp_server.py --transport streamable-http
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Literal

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

mcp = _MCPServer(
    "kaya-procurement-experts",
    instructions=(
        "Construction procurement specialist suite (Track 03) for Kaya AI's Amber. "
        "Call individual experts (check_spec_compliance, level_bids, check_delivery_risk, "
        "discover_alternatives, draft_clarifications, predict_lead_time, simulate_schedule_impact) "
        "or call run_procurement_chain to execute the full cross-checked workflow. "
        "Never invent values; escalate to a human whenever `needs_human` is true."
    ),
)


def _safe_run(agent_name: str, fn: Callable[[], Any]) -> dict[str, Any]:
    """Run an agent tool safely, returning structured JSON instead of raw tracebacks."""
    try:
        out = fn()
        if hasattr(out, "model_dump"):
            return out.model_dump(mode="json")
        return out
    except Exception as exc:
        return {
            "agent": agent_name,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "needs_human": True,
            "human_reason": f"{agent_name} failed: {exc}",
        }


@mcp.tool()
def check_spec_compliance(
    item_id: str,
    spec_path: str,
    product_paths: list[str],
    vendor_id: str | None = None,
    project_id: str = "alpha",
    two_pass: bool = True,
    enable_self_repair: bool = True,
    highlight_dir: str | None = None,
) -> dict[str, Any]:
    """Expert 1 — Check supplier product datasheets line-by-line against the project spec.

    Returns verified quotes, status counts (complies/deviates/missing/unclear),
    overall verdict (passes/fails/needs_review), flag-only unit checks, supplier
    contradictions, prioritized gaps for Expert 5, and optional highlighted PDF proofs.
    """
    from agents.spec_compliance.agent import Input, run

    return _safe_run(
        "spec_compliance",
        lambda: run(
            Input(
                project_id=project_id,
                item_id=item_id,
                vendor_id=vendor_id,
                spec_path=spec_path,
                product_paths=product_paths,
                two_pass=two_pass,
                enable_self_repair=enable_self_repair,
                highlight_dir=highlight_dir,
            )
        ),
    )


@mcp.tool()
def level_bids(
    item_id: str,
    bids: list[dict[str, Any]],
    project_id: str = "alpha",
    spec_verdicts: dict[str, str] | None = None,
    spec_questions: dict[str, list[str]] | None = None,
    spec_documents: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Expert 2 — Level 2 to 5 supplier bids onto one common scope and recommend a winner.

    Catches hidden exclusions, quote validity traps, and bid revision diffs (rev0 -> rev1),
    and cross-checks against Expert 1's `spec_verdicts` so a failing cheap bid is never
    blindly recommended.
    """
    from agents.bid_leveler.agent import Input, run

    return _safe_run(
        "bid_leveler",
        lambda: run(
            Input(
                project_id=project_id,
                item_id=item_id,
                bids=bids,
                spec_verdicts=spec_verdicts or {},
                spec_questions=spec_questions or {},
                spec_documents=spec_documents or {},
            )
        ),
    )


@mcp.tool()
def check_delivery_risk(
    schedule_path: str,
    orders_path: str | None = None,
    item_id: str | None = None,
    bids: list[dict[str, Any]] | None = None,
    recommended_vendor_id: str | None = None,
    order_date: str | None = None,
    today: str | None = None,
    buffer_days: int = 14,
    project_id: str = "alpha",
) -> dict[str, Any]:
    """Expert 3 — Compare expected equipment arrival windows against project need-by dates.

    Accepts either placed purchase orders (`orders_path`) or leveled bids (`bids` + `item_id`).
    Flags high/medium/low risk, ambiguous Excel dates, conflicting schedule dates, and faster
    alternatives. Zero LLM cost.
    """
    from agents.delivery_risk.agent import Input, run

    payload: dict[str, Any] = {
        "project_id": project_id,
        "schedule_path": schedule_path,
        "buffer_days": buffer_days,
    }
    if orders_path is not None:
        payload["orders_path"] = orders_path
    if item_id is not None:
        payload["item_id"] = item_id
    if bids is not None:
        payload["bids"] = bids
    if recommended_vendor_id is not None:
        payload["recommended_vendor_id"] = recommended_vendor_id
    if order_date is not None:
        payload["order_date"] = order_date
    if today is not None:
        payload["today"] = today

    return _safe_run("delivery_risk", lambda: run(Input.model_validate(payload)))


@mcp.tool()
def discover_alternatives(
    item_id: str,
    spec_path: str,
    reason: Literal["failed_spec", "too_late", "both"] = "failed_spec",
    catalog_dir: str = "data/datasheets/real",
    catalog_paths: list[str] | None = None,
    exclude_paths: list[str] | None = None,
    max_candidates: int = 3,
    two_pass: bool = True,
    order_date: str | None = None,
    need_by_date: str | None = None,
    lead_times_weeks: dict[str, list[float]] | None = None,
    project_id: str = "alpha",
) -> dict[str, Any]:
    """Expert 4 — Find real equivalent products ONLY from the local datasheet catalog.

    Never searches the open web or invents model numbers. Every candidate is verified
    through Expert 1 (Spec Compliance) before being ranked (full / partial / none).
    """
    from agents.product_discovery.agent import Input, run

    lt_tuples: dict[str, tuple[float, float]] = {}
    for k, v in (lead_times_weeks or {}).items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            lt_tuples[k] = (float(v[0]), float(v[1]))

    return _safe_run(
        "product_discovery",
        lambda: run(
            Input(
                project_id=project_id,
                item_id=item_id,
                reason=reason,
                spec_path=spec_path,
                catalog_dir=catalog_dir,
                catalog_paths=catalog_paths or [],
                exclude_paths=exclude_paths or [],
                max_candidates=max_candidates,
                two_pass=two_pass,
                order_date=order_date,
                need_by_date=need_by_date,
                lead_times_weeks=lt_tuples,
            )
        ),
    )


@mcp.tool()
def draft_clarifications(
    item_id: str | None = None,
    project_id: str = "alpha",
    project_name: str | None = None,
    buyer_name: str = "Procurement Team",
    response_due_date: str | None = None,
    spec_outputs: list[dict[str, Any]] | None = None,
    bid_outputs: list[dict[str, Any]] | None = None,
    delivery_outputs: list[dict[str, Any]] | None = None,
    spec_output_paths: list[str] | None = None,
    bid_output_paths: list[str] | None = None,
    max_questions_per_vendor: int = 10,
) -> dict[str, Any]:
    """Expert 5 — Turn missing, unclear, or contradictory items into supplier RFI emails.

    Groups questions by vendor, ranks blocking issues first, cites exact files and pages,
    never guesses answers, and ALWAYS sets `needs_human: true` for buyer sign-off.
    """
    from agents.clarification_drafter.agent import Input, run

    payload: dict[str, Any] = {
        "project_id": project_id,
        "item_id": item_id,
        "project_name": project_name,
        "buyer_name": buyer_name,
        "response_due_date": response_due_date,
        "spec_outputs": spec_outputs or [],
        "bid_outputs": bid_outputs or [],
        "spec_output_paths": spec_output_paths or [],
        "bid_output_paths": bid_output_paths or [],
        "max_questions_per_vendor": max_questions_per_vendor,
    }
    if delivery_outputs:
        payload["delivery_outputs"] = delivery_outputs

    return _safe_run("clarification_drafter", lambda: run(Input.model_validate(payload)))


@mcp.tool()
def predict_lead_time(
    items: list[dict[str, Any]] | None = None,
    bid_leveler_outputs: list[dict[str, Any]] | None = None,
    orders_path: str | None = None,
    history_paths: list[str] | None = None,
    schedule_path: str | None = None,
    as_of: str | None = None,
    order_date: str | None = None,
    project_id: str = "alpha",
) -> dict[str, Any]:
    """Expert 6 — Predict a realistic lead-time range (P10/P50/P90) and explain what drives it.

    Evidence, best first: the vendor's quote (checked against its document), our received orders
    (vendor overrun history), and published market figures in `data/lead_times/market.csv`, each
    with its public link, date and exact sentence. Quotes shorter than the market are flagged; a
    range from market figures alone is an estimate and always goes to a person.
    """
    from agents.lead_time.agent import Input, run

    payload: dict[str, Any] = {
        "project_id": project_id,
        "items": items or [],
        "bid_leveler_outputs": bid_leveler_outputs or [],
        "orders_path": orders_path,
        "history_paths": history_paths or [],
        "schedule_path": schedule_path,
    }
    if as_of is not None:
        payload["as_of"] = as_of
    if order_date is not None:
        payload["order_date"] = order_date

    return _safe_run("lead_time_predictor", lambda: run(Input.model_validate(payload)))


@mcp.tool()
def simulate_schedule_impact(
    activities_path: str,
    data_date: str,
    delivery_outputs: list[dict[str, Any]] | None = None,
    delivery_output_paths: list[str] | None = None,
    deliveries: list[dict[str, Any]] | None = None,
    spec_verdicts: dict[str, str] | None = None,
    simulations: int = 1000,
    seed: int = 42,
    project_id: str = "alpha",
) -> dict[str, Any]:
    """Expert 7 — Simulate critical-path and Monte Carlo milestone impact of late deliveries.

    Computes P10/P50/P80/P90 milestone dates, probability of meeting each milestone target,
    and per-vendor award scenarios. Zero LLM cost.
    """
    from agents.schedule_impact.agent import Input, run

    payload: dict[str, Any] = {
        "project_id": project_id,
        "activities_path": activities_path,
        "data_date": data_date,
        "delivery_outputs": delivery_outputs or [],
        "delivery_output_paths": delivery_output_paths or [],
        "deliveries": deliveries or [],
        "spec_verdicts": spec_verdicts or {},
        "simulations": simulations,
        "seed": seed,
    }
    return _safe_run("schedule_impact", lambda: run(Input.model_validate(payload)))


@mcp.tool()
def audit_post_award(
    item_id: str | None = None,
    vendor_id: str | None = None,
    po_path: str | None = None,
    acknowledgment_path: str | None = None,
    receipt_path: str | None = None,
    invoice_path: str | None = None,
    paid_invoice_ids: list[str] | None = None,
    rev0_spec_path: str | None = None,
    rev1_spec_path: str | None = None,
    rev0_spec_output: dict[str, Any] | None = None,
    rev1_spec_output: dict[str, Any] | None = None,
    project_id: str = "alpha",
) -> dict[str, Any]:
    """Expert 8: check what a supplier sends after award against the signed PO. No AI model.

    PO + order acknowledgment: model, lines, total, added surcharges, ship date, lead-time weeks and
    clock, shipping terms, warranty length, payment terms, PO number and supplier; a PO term the
    acknowledgment leaves out is "not confirmed". PO + delivery receipt + invoice: billed <= received
    <= ordered, unit prices, arithmetic, lines and charges not on the PO, freight, tax, paid invoice
    numbers; returns approve_payment, hold_payment or dispute. Rev 0 + Rev 1 spec outputs: resolved,
    still failing, regressed, newly failing or dropped requirements. Every finding quotes its document.
    """
    from agents.post_award_auditor.agent import Input, run

    return _safe_run(
        "post_award_auditor",
        lambda: run(
            Input(
                project_id=project_id,
                item_id=item_id,
                vendor_id=vendor_id,
                po_path=po_path,
                acknowledgment_path=acknowledgment_path,
                receipt_path=receipt_path,
                invoice_path=invoice_path,
                paid_invoice_ids=paid_invoice_ids or [],
                rev0_spec_path=rev0_spec_path,
                rev1_spec_path=rev1_spec_path,
                rev0_spec_output=rev0_spec_output,
                rev1_spec_output=rev1_spec_output,
            )
        ),
    )


@mcp.tool()
def score_vendors(
    history_path: str,
    vendor_ids: list[str] | None = None,
    recommended_vendor_id: str | None = None,
    bid_leveler_output: dict[str, Any] | None = None,
    as_of: str | None = None,
    item_id: str | None = None,
    project_id: str = "alpha",
) -> dict[str, Any]:
    """Expert 9: score suppliers 0-100 from the buyer's past purchase orders (CSV). No AI model.

    On-time rate (open orders past their promised date count as late when `as_of` is given), days
    late, price creep net of approved changes, and spec issues, each citing its CSV rows. Warns when
    the bid leveler's recommended vendor is rated caution or high risk, or has no history at all.
    """
    from agents.vendor_scorecard.agent import Input, run

    return _safe_run(
        "vendor_scorecard",
        lambda: run(
            Input(
                project_id=project_id,
                item_id=item_id,
                history_path=history_path,
                as_of=as_of,
                vendor_ids=vendor_ids or [],
                recommended_vendor_id=recommended_vendor_id,
                bid_leveler_output=bid_leveler_output,
            )
        ),
    )


@mcp.tool()
def run_procurement_chain(
    item_id: str,
    spec_path: str,
    vendor_datasheets: dict[str, str],
    bids: list[dict[str, Any]],
    schedule_path: str = "data/schedule/schedule.csv",
    activities_path: str | None = None,
    catalog_dir: str = "data/datasheets/real",
    run_discovery_if_needed: bool = True,
    order_date: str | None = None,
    project_id: str = "alpha",
    project_name: str = "Project Alpha",
) -> dict[str, Any]:
    """Run the full cross-checked procurement chain and return a 1-page Decision Memo + Audit Trail.

    Orchestrates:
      1. Spec Compliance on every vendor datasheet
      2. Bid Leveler cross-checked with Expert 1 verdicts & gaps
      3. Delivery Risk on the leveled bids vs project schedule
      4. Lead-Time Prediction (P10-P90 and drivers) on the bids
      5. Product Discovery (if any bid failed spec or all bids are late)
      6. Clarification Drafter on all open gaps (always requires human approval)
      7. Schedule Impact simulation (if `activities_path` is provided)
    """
    started = time.perf_counter()
    today_str = order_date or date.today().isoformat()
    audit_trail: list[dict[str, Any]] = []
    human_checklist: list[str] = []

    def _record(step_name: str, out: dict[str, Any]) -> None:
        ev_all = [e for f in out.get("findings", []) for e in f.get("evidence", [])]
        ev_ok = sum(1 for e in ev_all if e.get("verified"))
        audit_trail.append(
            {
                "step": step_name,
                "agent": out.get("agent"),
                "run_id": out.get("run_id"),
                "model": out.get("model"),
                "cost_usd": out.get("cost_usd", 0.0),
                "tokens_in": out.get("tokens_in", 0),
                "tokens_out": out.get("tokens_out", 0),
                "time_seconds": out.get("time_seconds", 0.0),
                "verified_quotes": f"{ev_ok}/{len(ev_all)}",
                "needs_human": out.get("needs_human", False),
                "human_reason": out.get("human_reason"),
            }
        )
        if out.get("needs_human"):
            human_checklist.append(f"[{step_name}] {out.get('human_reason') or 'Requires human review'}")

    # 1. Spec compliance per vendor.
    spec_outputs: dict[str, dict[str, Any]] = {}
    for vendor_id, ds_path in vendor_datasheets.items():
        s_out = check_spec_compliance(
            item_id=item_id,
            spec_path=spec_path,
            product_paths=[ds_path],
            vendor_id=vendor_id,
            project_id=project_id,
        )
        spec_outputs[vendor_id] = s_out
        _record(f"spec_compliance:{vendor_id}", s_out)

    spec_verdicts = {
        v: (s.get("result") or {}).get("verdict", "needs_review")
        for v, s in spec_outputs.items()
    }
    spec_questions = {
        v: [g.get("question", "") for g in (s.get("result") or {}).get("gaps", []) if g.get("question")]
        for v, s in spec_outputs.items()
    }

    # 2. Bid leveling cross-checked against spec verdicts.
    bid_out = level_bids(
        item_id=item_id,
        bids=bids,
        project_id=project_id,
        spec_verdicts=spec_verdicts,
        spec_questions=spec_questions,
        spec_documents={v: [p] for v, p in vendor_datasheets.items()},
    )
    _record("bid_leveler", bid_out)

    # 3. Delivery risk on the leveled bids.
    newest_bids: dict[str, dict[str, Any]] = {}
    for b in (bid_out.get("result") or {}).get("bids", []):
        vid = b.get("vendor_id")
        if vid and (vid not in newest_bids or b.get("revision", 0) > newest_bids[vid].get("revision", 0)):
            newest_bids[vid] = b

    bid_paths = {b.get("vendor_id"): b.get("path") for b in bids if b.get("vendor_id") and b.get("path")}
    delivery_bids = []
    for vid, b in newest_bids.items():
        lead_f = next(
            (f for f in bid_out.get("findings", []) if f.get("topic") == f"{vid}/lead_time" and f.get("evidence")),
            None,
        )
        ev0 = lead_f["evidence"][0] if lead_f else None
        delivery_bids.append(
            {
                "vendor_id": vid,
                "path": bid_paths.get(vid, ""),
                "lead_time_weeks_min": b.get("lead_time_weeks_min"),
                "lead_time_weeks_max": b.get("lead_time_weeks_max"),
                "lead_time_quote": ev0.get("quote") if ev0 else None,
                "leveled_price": b.get("leveled_price"),
                "spec_verdict": b.get("spec_verdict"),
            }
        )

    delivery_out = check_delivery_risk(
        schedule_path=schedule_path,
        item_id=item_id,
        bids=delivery_bids,
        recommended_vendor_id=(bid_out.get("result") or {}).get("recommended_vendor_id"),
        order_date=today_str,
        today=today_str,
        project_id=project_id,
    )
    _record("delivery_risk", delivery_out)

    # 4. Lead-time prediction on the bids (P10-P90 and drivers).
    lead_time_out = predict_lead_time(
        bid_leveler_outputs=[bid_out],
        as_of=today_str,
        order_date=today_str,
        project_id=project_id,
    )
    _record("lead_time_predictor", lead_time_out)

    # 5. Product discovery (only if any vendor failed spec or all bids are late).
    discovery_out: dict[str, Any] | None = None
    any_failed = any(v == "fails" for v in spec_verdicts.values())
    deliv_bids_res = (delivery_out.get("result") or {}).get("bids", [])
    all_late = bool(deliv_bids_res) and all((b.get("days_late") or 0) > 0 for b in deliv_bids_res)
    if run_discovery_if_needed and (any_failed or all_late):
        reason: Literal["failed_spec", "too_late", "both"] = (
            "both" if (any_failed and all_late) else "failed_spec" if any_failed else "too_late"
        )
        need_by = deliv_bids_res[0].get("need_by") if deliv_bids_res else None
        discovery_out = discover_alternatives(
            item_id=item_id,
            spec_path=spec_path,
            reason=reason,
            catalog_dir=catalog_dir,
            exclude_paths=list(vendor_datasheets.values()),
            order_date=today_str,
            need_by_date=need_by,
            project_id=project_id,
        )
        _record("product_discovery", discovery_out)

    # 6. Clarification drafter on all gaps.
    draft_out = draft_clarifications(
        item_id=item_id,
        project_id=project_id,
        project_name=project_name,
        spec_outputs=list(spec_outputs.values()),
        bid_outputs=[bid_out],
        delivery_outputs=[delivery_out],
    )
    _record("clarification_drafter", draft_out)

    # 7. Optional schedule impact simulation.
    schedule_impact_out: dict[str, Any] | None = None
    if activities_path and Path(activities_path).exists():
        schedule_impact_out = simulate_schedule_impact(
            activities_path=activities_path,
            data_date=today_str,
            delivery_outputs=[delivery_out],
            spec_verdicts=spec_verdicts,
            project_id=project_id,
        )
        _record("schedule_impact", schedule_impact_out)

    total_cost = round(sum(a["cost_usd"] for a in audit_trail), 4)
    total_time = round(time.perf_counter() - started, 2)
    rec_vendor = (bid_out.get("result") or {}).get("recommended_vendor_id")

    memo_lines = [
        f"# Award Decision Memo — {project_name} ({item_id})",
        f"- **Recommended Vendor:** {rec_vendor or 'None (manual review required)'}",
        f"- **Spec Verdicts:** {json.dumps(spec_verdicts)}",
        f"- **Draft RFI Emails Prepared:** {(draft_out.get('result') or {}).get('vendors_contacted', 0)} (all require buyer approval)",
        f"- **Total AI Cost / Time:** ${total_cost:.4f} / {total_time:.2f}s across {len(audit_trail)} agent runs",
        "",
        "## Human Sign-Off Checklist",
        *([f"- {item}" for item in human_checklist] or ["- None; all checks passed automatically."]),
    ]

    return {
        "agent": "procurement_chain",
        "project_id": project_id,
        "item_id": item_id,
        "recommended_vendor_id": rec_vendor,
        "needs_human": bool(human_checklist),
        "human_checklist": human_checklist,
        "decision_memo_markdown": "\n".join(memo_lines),
        "total_cost_usd": total_cost,
        "total_tokens_in": sum(a["tokens_in"] for a in audit_trail),
        "total_tokens_out": sum(a["tokens_out"] for a in audit_trail),
        "total_time_seconds": total_time,
        "audit_trail": audit_trail,
        "outputs": {
            "spec_compliance": spec_outputs,
            "bid_leveler": bid_out,
            "delivery_risk": delivery_out,
            "lead_time_predictor": lead_time_out,
            "product_discovery": discovery_out,
            "clarification_drafter": draft_out,
            "schedule_impact": schedule_impact_out,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaya AI Track 03 Procurement Experts MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    args = parser.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
