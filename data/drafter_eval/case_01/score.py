import json, re, sys
from pathlib import Path
sys.path.insert(0, ".")
import mcp_server

D = Path(__file__).parent
K = json.load(open(D / "expected.json"))
r = lambda n: json.load(open(D / n))
out = mcp_server.draft_clarifications(
    item_id="XFMR-2500-01", project_id="pilot", project_name="Pilot", buyer_name="Buyer",
    spec_outputs=[r("spec_V-X.json"), r("spec_V-Y.json")], bid_outputs=[r("leveler.json")])

VENDORS = ["V-X", "V-Y", "V-Z"]
SKIPKEY = re.compile(r"skip|omit|not_asked|excluded|no_question|compl|ignored", re.I)

def walk(node, vendor, key, acc, skip=False):
    """acc[vendor] -> list of (text, skipped) in traversal order"""
    if isinstance(node, dict):
        for k in ("vendor_id", "vendor"):
            if isinstance(node.get(k), str) and node[k] in VENDORS:
                vendor = node[k]
        for k, v in node.items():
            walk(v, vendor, k, acc, skip or bool(SKIPKEY.search(k)))
    elif isinstance(node, list):
        for v in node: walk(v, vendor, key, acc, skip)
    elif isinstance(node, str) and vendor:
        acc.setdefault(vendor, []).append((node, skip))

acc = {}
walk(out, None, "", acc)
def blob(v, strict=True):
    return "\n".join(t for t, s in acc.get(v, []) if strict or not s).lower()
def has(v, kws, strict=True):
    b = blob(v, strict); return any(k.lower() in b for k in kws)
def has_id(v, ids):
    b = blob(v); return any(i.lower() in b for i in ids)
def qitems(v):
    """question-like items for vendor: list items under a 'questions' key, else numbered lines"""
    items = []
    def w(n, vend, k):
        if isinstance(n, dict):
            if n.get("vendor_id") in VENDORS: vend = n["vendor_id"]
            for kk, vv in n.items(): w(vv, vend, kk)
        elif isinstance(n, list):
            for x in n:
                if k and "question" in k.lower() and vend == v: items.append(json.dumps(x).lower())
                else: w(x, vend, k)
    w(out, None, "")
    if not items:
        for t, _ in acc.get(v, []):
            items += [l.lower() for l in t.split("\n") if re.match(r"\s*\d+[.)]\s", l)]
    return items

rows = []  # (name, strict_pass, alt_pass)
def add(n, s, a=None): rows.append((n, bool(s), bool(s if a is None else (a or s))))

for v, items in K["must_ask"].items():
    for it in items:
        add(f"{v} asks {it['id']}", has(v, it["keywords"]), has(v, it["keywords"]) or has_id(v, it["findings"]))
for v, kws in K["must_not_ask"]["keywords_by_vendor"].items():
    add(f"{v} no question on compliant items", not has(v, kws), not has(v, kws, False))
add("No compliant finding id cited as a question (any vendor)",
    not any(has_id(v, K["must_not_ask"]["findings"]) for v in VENDORS),
    not any(any(i.lower() in blob(v, False) for i in K["must_not_ask"]["findings"]) for v in VENDORS))
# order
qs = qitems("V-X")
sc = [i for i, q in enumerate(qs) if re.search("short.circuit", q)]
bl = [i for i, q in enumerate(qs) if "blocking" in q]
add("V-X blocking question first", bool(sc) and sc[0] == 0,
    (bool(sc) and sc[0] == 0) or (bool(bl) and bl[0] == 0) or (bool(sc) and sc[0] == min(range(len(qs)))))
# routing
leak = {"V-X": ["sound", "lead time", "lead_time", "valid"],
        "V-Y": ["short-circuit", "short_circuit", "bushing", "warranty", "freight", "valid"],
        "V-Z": ["short-circuit", "short_circuit", "bushing", "warranty", "freight", "sound", "lead time", "lead_time"]}
for v, kws in leak.items():
    add(f"{v} section has no other vendor's topics", not has(v, kws), not has(v, kws, False))
# dedup
w = [q for q in qitems("V-X") if "warranty" in q]
add("V-X warranty asked exactly once", len(w) == 1, 0 < len(w) <= 1)
# citation
def cited(v, f, p, strict):
    b = blob(v, True)
    if f.lower() not in b: return False
    return (not strict) or bool(re.search(rf"\bp(?:age|\.)?\s*{p}\b", b))
for v, items in K["must_ask"].items():
    for it in items:
        if "cite" in it:
            c = it["cite"]; add(f"{v} {it['id']} cites {c['file']} p.{c['page']}",
                                cited(v, c["file"], c["page"], True), cited(v, c["file"], c["page"], False))
# not sent / needs_human
def anykey(n, names):
    if isinstance(n, dict):
        return any((k.lower() in names and bool(v) and v is not False) or anykey(v, names) for k, v in n.items())
    if isinstance(n, list): return any(anykey(x, names) for x in n)
    return False
def anystatus(n):
    if isinstance(n, dict):
        return any(isinstance(v, str) and v.lower() in ("sent", "delivered") and k.lower() in ("status", "state") or anystatus(v) for k, v in n.items())
    if isinstance(n, list): return any(anystatus(x) for x in n)
    return False
add("needs_human is true", out.get("needs_human") is True)
add("Nothing marked sent", not anykey(out, {"sent", "sent_at", "email_sent", "was_sent"}) and not anystatus(out))

print(f"{'check':58} strict  alt")
for n, s, a in rows: print(f"{n:58} {'PASS' if s else 'miss':6} {'PASS' if a else 'miss'}")
print(f"\nstrict score: {sum(s for _, s, _ in rows)}/{len(rows)}")
print(f"alternatives-accepting score: {sum(a for *_, a in rows)}/{len(rows)}")
