"""Blind scorer for vendor_scorecard case_01. Run: PYTHONPATH=. .venv/bin/python3.14 data/vendor_scorecard_eval/case_01/score.py"""
import json, pathlib
import mcp_server

D = pathlib.Path(__file__).parent
K = json.loads((D / "expected.json").read_text())
HIST = str(D / "history.csv")
TOL = K["tolerance"]
rows = []  # (name, strict_ok, alt_ok, expected, got)

def dump(x): return json.dumps(x, default=str)
def pick(d, subs):
    if not isinstance(d, dict): return "MISSING"
    for s in subs:
        for k, v in d.items():
            if s in k.lower(): return v
    return "MISSING"
def num(a, b): return isinstance(a, (int, float)) and not isinstance(a, bool) and abs(a - b) <= TOL + 1e-9
def add(name, exp, got, ok, alt_ok=None):
    rows.append((name, bool(ok), bool(ok or alt_ok), exp, got))

def call(**kw):
    out = mcp_server.score_vendors(HIST, as_of=K["as_of"], **kw)
    return out if isinstance(out, dict) else json.loads(dump(out))

o1 = call(recommended_vendor_id="V-BRIGHT")
o2 = call(vendor_ids=["V-NORTE"], recommended_vendor_id="V-GHOST")
o3 = call(vendor_ids=["V-NORTE"], recommended_vendor_id="V-NORTEX".replace("X", ""))
res = o1.get("result", {}) if isinstance(o1, dict) else {}
vlist = res.get("vendors", []) if isinstance(res, dict) else []
vmap = {pick(v, ["vendor_id", "vendor", "id"]): v for v in vlist if isinstance(v, dict)}
findings = o1.get("findings", [])
def fmention(vid): return [f for f in findings if vid in dump(f)]

for vid, e in K["vendors"].items():
    v = vmap.get(vid)
    if v is None:
        add(f"{vid} present", "yes", "absent", False); continue
    alt = e.get("alt", {})
    def chk(label, key, subs, tol=True):
        if key not in e: return
        got = pick(v, subs); exp = e[key]
        if exp is None: ok = got in (None, "MISSING")
        elif tol and isinstance(exp, float): ok = num(got, exp)
        else: ok = got == exp
        al = any((a is None and got in (None, "MISSING")) or (a is not None and (num(got, a) if isinstance(a, float) else got == a)) for a in alt.get(key, []))
        add(f"{vid} {label}", exp, got, ok, al)
    chk("tier", "tier", ["tier", "rating", "band"])
    chk("trust score", "trust_score", ["trust_score", "score"])
    if "on_time_pct" in e:
        got = pick(v, ["on_time"])
        if isinstance(got, (int, float)) and got <= 1.0 and "pct" not in str(v) and e["on_time_pct"] > 1.5: got = got * 100
        exp = e["on_time_pct"]
        add(f"{vid} on-time %", exp, got, num(got, exp), any(num(got, a) for a in alt.get("on_time_pct", [])))
    chk("late orders", "late_orders", ["late_orders", "late_count", "n_late", "late"])
    chk("open overdue", "open_overdue", ["open_overdue", "overdue"])
    if "price_creep_pct" in e:
        got = pick(v, ["creep"]); exp = e["price_creep_pct"]
        add(f"{vid} price creep %", exp, got, num(got, exp), exp == 0.0 and got in (None,))
    if "overdue_days_late" in e:
        txt = dump(v) + "".join(dump(f) for f in findings if "PO-D4" in dump(f))
        add(f"{vid} overdue days late (30) reported", 30, "30" in txt, "30" in txt)
    if "needs_human_po" in e:
        po = e["needs_human_po"]
        hit = [f for f in findings if f.get("needs_human") and po in dump(f)]
        add(f"{vid} non-ISO row {po} sent to a person", "needs_human finding", len(hit), hit)

rf = fmention("V-NORTE")
add("V-NORTE findings: none deviates/missing", "ok", [f.get("status") for f in rf],
    not any(f.get("status") in ("deviates", "missing") for f in rf))
bf = fmention("V-BRIGHT")
add("V-BRIGHT finding status", "deviates", [f.get("status") for f in bf],
    any(f.get("status") == "deviates" for f in bf), any(f.get("status") != "complies" for f in bf))

c = K["cross_check_caution"]
add("xcheck caution: recommended tier", c["tier"], res.get("recommended_vendor_tier"), res.get("recommended_vendor_tier") == c["tier"])
add("xcheck caution: warning present", True, bool(res.get("cross_check_warning")), bool(res.get("cross_check_warning")))
add("xcheck caution: needs_human", True, o1.get("needs_human"), o1.get("needs_human") is True)
r2 = o2.get("result", {}); c = K["cross_check_no_history"]; t2 = r2.get("recommended_vendor_tier")
add("xcheck no history: tier", c["tier"], t2, t2 == c["tier"], t2 in c["tier_alt"])
add("xcheck no history: warning present", True, bool(r2.get("cross_check_warning")), bool(r2.get("cross_check_warning")))
add("xcheck no history: needs_human", True, o2.get("needs_human"), o2.get("needs_human") is True)
r3 = o3.get("result", {})
add("control trusted: tier", "trusted", r3.get("recommended_vendor_tier"), r3.get("recommended_vendor_tier") == "trusted")
add("control trusted: no warning", False, bool(r3.get("cross_check_warning")), not r3.get("cross_check_warning"))

print(f"{'check':46} {'S':2} {'A':2} expected | got")
for n, s, a, e, g in rows: print(f"{n:46} {'Y' if s else 'N':2} {'Y' if a else 'N':2} {e} | {g}")
N = len(rows)
print(f"\nSTRICT {sum(r[1] for r in rows)}/{N}   ALTERNATIVES-ACCEPTING {sum(r[2] for r in rows)}/{N}")
