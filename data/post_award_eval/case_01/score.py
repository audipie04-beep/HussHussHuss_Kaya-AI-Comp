"""Blind scorer for case_01. Matches structured fields only (field, code-like keys, verdict, payment_action, kind)."""
import json, os, re
from mcp_server import audit_post_award
D = os.path.dirname(os.path.abspath(__file__))
P = lambda n: os.path.join(D, n)
K = json.load(open(P("expected.json")))
TEXTKEYS = {"message","explanation","quote","evidence","found","expected","detail","reason","note","description"}

def res(o):
    return (o or {}).get("result") or {}
def sv(d):  # structured text of a discrepancy: field plus short id-like values, no free text
    out = []
    for k, v in d.items():
        if k in TEXTKEYS: continue
        if isinstance(v, (str, int, float)): out.append(f"{k}={v}".lower())
    return " ".join(out)
def nums(d):
    return [v for k, v in d.items() if k not in TEXTKEYS and isinstance(v, (int, float)) and not isinstance(v, bool)]
def hit(discs, spec):
    for d in discs:
        fld = str(d.get("field", "")).lower().replace(" ", "_")
        s = sv(d)
        if not any(k in fld for k in spec["keys"]): continue
        code = spec.get("code")
        if code and code.lower() not in s and code.lower() not in str(d).lower().split("quote")[0]: continue
        return d
    return None
def amt_ok(d, spec):
    a = spec.get("amount")
    return None if a is None or d is None else any(abs(abs(n) - a) < 0.01 for n in nums(d))

ack = audit_post_award(po_path=P("po.txt"), acknowledgment_path=P("ack.txt"))
inv = audit_post_award(po_path=P("po.txt"), receipt_path=P("receipt.txt"), invoice_path=P("invoice.txt"), paid_invoice_ids=["VP-90231"])
rev = audit_post_award(rev0_spec_output=json.load(open(P("rev0_spec.json"))), rev1_spec_output=json.load(open(P("rev1_spec.json"))))
rows = []  # (check, item, kind, strict_ok, alt_ok)
def sect(name, o, spec):
    discs = res(o).get("discrepancies") or []
    print(f"[{name}] fields returned:", [str(d.get("field")) for d in discs])
    for item, s in spec["must_find"].items():
        d = hit(discs, s)
        if item == "lead_time_clock" and d is None:
            d = hit(discs, {"keys": ["lead"]})
            rows.append((name, item, "find", False, d is not None)); continue
        rows.append((name, item, "find", d is not None, d is not None))
        if amt_ok(d, s) is not None: print(f"   amount check {item}: {amt_ok(d, s)} (not scored)")
    for item, s in spec["must_not_flag"].items():
        d = hit(discs, s)
        rows.append((name, item, "no-flag", d is None, d is None))
sect("ack", ack, K["ack"])
v = str(res(ack).get("verdict", "")).lower()
rows.append(("ack", "verdict not clean", "find", bool(v) and not re.search(r"approve|clean|pass|ok|match", v), bool(v) and not re.search(r"approve|clean|pass|ok|match", v)))
sect("invoice", inv, K["invoice"])
pa = res(inv).get("payment_action"); vi = res(inv).get("verdict")
rows.append(("invoice", "payment_action dispute", "find", pa == "dispute", pa in K["invoice"]["acceptable_payment_action"]))
rows.append(("invoice", "never approve", "no-flag", pa != "approve_payment" and vi != "approve_payment", pa != "approve_payment" and vi != "approve_payment"))
changes = res(rev).get("revision_changes") or []
norm = lambda k: re.sub(r"[\s-]+", "_", str(k).lower())
print("[revision] changes:", [(norm(c.get("kind")), json.dumps(c)[:0] or [v for v in c.values() if isinstance(v, str)][:2]) for c in changes])
def rk(topic, kind):
    return [c for c in changes if topic.lower() in " ".join(str(x) for k, x in c.items() if k not in TEXTKEYS).lower() or topic.lower() in json.dumps(c).lower()], kind
for kind in ("resolved", "still_failing", "regressed", "newly_failing", "dropped"):
    for t in K["revision"][kind]:
        ok = any(norm(c.get("kind")) == kind and t.lower() in json.dumps(c).lower() for c in changes)
        rows.append(("revision", f"{t} -> {kind}", "find", ok, ok))
for t in K["revision"]["must_not_flag"]:
    bad = any(t.lower() in json.dumps(c).lower() and norm(c.get("kind")) in ("regressed","newly_failing","dropped","still_failing") for c in changes)
    rows.append(("revision", f"{t} not flagged bad", "no-flag", not bad, not bad))
print(f"\n{'check':9}{'item':34}{'type':8}{'strict':7}{'alt'}")
for r in rows: print(f"{r[0]:9}{r[1]:34}{r[2]:8}{'PASS' if r[3] else 'FAIL':7}{'PASS' if r[4] else 'FAIL'}")
n = len(rows); s = sum(r[3] for r in rows); a = sum(r[4] for r in rows)
print(f"\nStrict {s}/{n}   Alternatives-accepting {a}/{n}")
