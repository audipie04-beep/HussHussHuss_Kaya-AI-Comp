"""Score check_delivery_risk against a hand-written answer key.

Usage (from the repo root):
    PYTHONPATH=. .venv/bin/python3.14 data/delivery_eval/score.py data/delivery_eval/case_01 [output.json]

Without output.json it runs the agent through mcp_server.check_delivery_risk with the
case's schedule.csv, orders.csv and the key's "today". Prints a strict score (primary
key values only) and a convention-adjusted score (also accepts the alternatives
pre-registered in expected.json before the agent was run).
"""
import json
import sys
from datetime import date
from pathlib import Path

RISK_ALIASES = {
    "low": {"low", "on_track", "on_time", "ok", "none"},
    "medium": {"medium", "at_risk", "may_be_late"},
    "high": {"high", "late", "critical"},
    "unknown": {"unknown", "missing", "no_data", "no_po"},
}
RECEIVED_ALIASES = {"received", "delivered", "done"}


def days(a, b):
    return (date.fromisoformat(a) - date.fromisoformat(b)).days


def load_output(case_dir, key, out_path):
    if out_path:
        return json.loads(Path(out_path).read_text())
    import mcp_server
    return mcp_server.check_delivery_risk(
        schedule_path=str(case_dir / "schedule.csv"),
        orders_path=str(case_dir / "orders.csv"),
        today=key["today"],
    )


def needs_person_of(out, item):
    for k in ("needs_person", "needs_human"):
        if k in item:
            return item[k]
    for f in out.get("findings", []):
        if f.get("topic") == f"delivery_{item['item_id']}":
            return f.get("needs_human")
    return None


def check_item(exp, got, needs):
    """Return list of (field, expected, got, strict_ok, adjusted_ok)."""
    rows = []
    received = "alt_arrival_earliest" in exp  # received item: computed window is the alternative
    for f in ("arrival_earliest", "arrival_latest"):
        g = got.get(f)
        strict = g == exp[f]
        adj = strict or (received and g == exp.get("alt_" + f))
        rows.append((f, exp[f], g, strict, adj))

    g = got.get("days_late")
    e = exp["days_late"]
    strict = g == e
    adj = strict
    if not adj and e is not None and g is not None:
        nb = exp["need_by_date"]
        ok_vals = {e, exp.get("days_late_from_earliest")}
        if exp["arrival_latest"]:
            ok_vals.add(days(exp["arrival_latest"], nb))           # signed, latest
        if exp["arrival_earliest"]:
            ok_vals.add(days(exp["arrival_earliest"], nb))         # signed, earliest
        adj = g in ok_vals
    if not adj and e == 0 and g is None:
        adj = True                                                  # null when on time
    rows.append(("days_late", e, g, strict, adj))

    g = got.get("risk")
    strict = g == exp["risk"]
    adj = strict or (isinstance(g, str) and g.lower() in RISK_ALIASES[exp["risk"]]) \
        or (received and isinstance(g, str) and g.lower() in RECEIVED_ALIASES)
    rows.append(("risk", exp["risk"], g, strict, adj))

    strict = needs == exp["needs_person"]
    adj = strict or (exp["risk"] == "medium" and isinstance(needs, bool))
    rows.append(("needs_person", exp["needs_person"], needs, strict, adj))
    return rows


def main():
    case_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/delivery_eval/case_01")
    key = json.loads((case_dir / "expected.json").read_text())
    out = load_output(case_dir, key, sys.argv[2] if len(sys.argv) > 2 else None)
    items = out["result"]["items"]

    strict_n = adj_n = total = 0
    print(f"{'item':18} {'field':16} {'expected':12} {'got':12} strict adj")
    for exp in key["items"]:
        matches = [i for i in items if i.get("item_id") == exp["item_id"]]
        if len(matches) != 1:
            total += 5
            print(f"{exp['item_id']:18} found {len(matches)} rows in output (expected 1): 0/5")
            continue
        got = matches[0]
        for field, e, g, s, a in check_item(exp, got, needs_person_of(out, got)):
            total += 1
            strict_n += s
            adj_n += a
            if not (s and a):
                print(f"{exp['item_id']:18} {field:16} {str(e):12} {str(g):12} "
                      f"{'ok' if s else 'X':6} {'ok' if a else 'X'}")

    # Cancelled POs must be ignored: none may appear in the output.
    orders = (case_dir / "orders.csv").read_text().splitlines()
    hdr = orders[0].split(",")
    cancelled = {dict(zip(hdr, r.split(",")))["po_id"] for r in orders[1:]
                 if dict(zip(hdr, r.split(","))).get("status", "").strip().lower() == "cancelled"}
    leaked = [i for i in items if i.get("po_id") in cancelled]
    ok = not leaked
    total += 1
    strict_n += ok
    adj_n += ok
    if not ok:
        print(f"cancelled PO(s) appear in output: {[i['po_id'] for i in leaked]}")
    extra = {i.get("item_id") for i in items} - {e["item_id"] for e in key["items"]}
    if extra:
        print(f"note: output has items not in the key: {sorted(extra)}")

    print(f"\nstrict:              {strict_n}/{total}")
    print(f"convention-adjusted: {adj_n}/{total}  (pre-registered alternatives in expected.json)")


if __name__ == "__main__":
    main()
