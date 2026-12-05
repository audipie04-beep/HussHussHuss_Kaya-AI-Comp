"""Turn a bid leveler output into one page a person can read: the decision, a price chart with
every estimate's range, what each bid includes (with its quotes), the vendor emails, and links to
the bids with their evidence highlighted.

Run:
    python -m agents.bid_leveler.agent data/bids/case_02/input.json > output.json
    python -m agents.bid_leveler.report output.json data/bids/case_02/input.json [out_folder]

Writes out_folder/report.html (default: highlights/) next to the highlighted PDFs.
"""

import json
import sys
from html import escape
from pathlib import Path

from shared.highlight import highlight

STATUS = {"included": ("✓", "Included", "good"), "excluded": ("✕", "Excluded", "bad"),
          "not_mentioned": ("?", "Not mentioned", "warn"), "unclear": ("~", "Unclear", "warn")}

CSS = """
.viz-root { color-scheme: light; --surface-1:#ffffff; --surface-2:#f6f6f4; --border:#e2e2de;
  --text-primary:#191919; --text-secondary:#666666; --text-tertiary:#9a9a9a;
  --series-1:#257de0; --series-1-soft:#b6d5f8; --series-2:#f47230;
  --good:#006c10; --good-bg:#e6f4e8; --bad:#b4361f; --bad-bg:#fbe9e4; --warn:#8a5a00; --warn-bg:#fdf3dc; }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --surface-1:#191919; --surface-2:#222222;
  --border:#383838; --text-primary:#efefef; --text-secondary:#9c9c9c; --text-tertiary:#6e6e6e;
  --series-1:#338ced; --series-1-soft:#1b4f8f; --series-2:#e76624;
  --good:#5fd06f; --good-bg:#16301a; --bad:#f18a6a; --bad-bg:#3a1d16; --warn:#f2c14e; --warn-bg:#3a2e12; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface-2); }
.viz-root { font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--text-primary);
  background: var(--surface-2); padding: 28px; max-width: 1040px; margin: 0 auto; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 0 0 12px; }
.meta, .muted { color: var(--text-secondary); } .small { font-size: 12px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; margin-top: 16px; }
.banner { display: flex; gap: 14px; align-items: flex-start; }
.banner .icon { font-size: 22px; width: 36px; height: 36px; border-radius: 50%; display: grid; place-items: center; flex: none; }
.banner.warn .icon { background: var(--warn-bg); color: var(--warn); } .banner.good .icon { background: var(--good-bg); color: var(--good); }
.banner .big { font-size: 18px; font-weight: 600; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; }
.step { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
.step b { display: block; font-size: 12px; color: var(--text-secondary); font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.step .num { font-size: 20px; font-weight: 600; } .step .who { font-size: 11px; color: var(--text-tertiary); }
.legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 12px; color: var(--text-secondary); margin-bottom: 6px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
svg text { fill: var(--text-primary); font-size: 13px; } svg .muted-text { fill: var(--text-secondary); }
svg .axis line { stroke: var(--border); } svg .axis text { fill: var(--text-secondary); font-size: 12px; }
.hit { fill: transparent; cursor: default; } .row:hover .hit { fill: var(--surface-2); }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--text-secondary); font-weight: 600; font-size: 12px; } td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.cell { border-radius: 6px; padding: 5px 7px; cursor: help; }
.cell.good { background: var(--good-bg); } .cell.bad { background: var(--bad-bg); } .cell.warn { background: var(--warn-bg); }
.cell .label { font-weight: 600; } .cell.good .label { color: var(--good); } .cell.bad .label { color: var(--bad); } .cell.warn .label { color: var(--warn); }
.cell .add { font-size: 12px; color: var(--text-secondary); }
ul { margin: 0; padding-left: 20px; } li { margin: 3px 0; }
details summary { cursor: pointer; color: var(--text-secondary); margin-top: 10px; }
.email { display: grid; grid-template-columns: 1fr; gap: 10px; }
.email pre { white-space: pre-wrap; font: 12.5px/1.5 ui-monospace, Menlo, monospace; background: var(--surface-2); border-radius: 8px; padding: 12px; margin: 8px 0 0; }
.badge { font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: 8px; }
.badge.warn { background: var(--warn-bg); color: var(--warn); } .badge.muted { background: var(--surface-2); color: var(--text-secondary); }
button { font: inherit; font-size: 12px; border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary); border-radius: 6px; padding: 3px 10px; cursor: pointer; float: right; }
a { color: var(--series-1); }
.scroll { overflow-x: auto; } .scroll svg { min-width: 640px; } .scroll table { min-width: 520px; }
@media (max-width: 680px) { .viz-root { padding: 14px; } .card { padding: 14px; } h1 { font-size: 20px; } }
#tip { position: fixed; pointer-events: none; z-index: 9; max-width: 380px; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-size: 12.5px; line-height: 1.45;
  box-shadow: 0 6px 24px rgba(0,0,0,.14); white-space: pre-line; display: none; }
"""

JS = """
const tip = document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el => {
  el.addEventListener('mousemove', e => {
    tip.textContent = el.dataset.tip; tip.style.display = 'block';
    const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
    const y = e.clientY + 16 + tip.offsetHeight > innerHeight ? e.clientY - tip.offsetHeight - 12 : e.clientY + 16;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  });
  el.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
});
document.querySelectorAll('button[data-copy]').forEach(b => b.addEventListener('click', () => {
  navigator.clipboard.writeText(document.getElementById(b.dataset.copy).textContent);
  b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy', 1200);
}));
"""


def _money(amount, currency="USD") -> str:
    symbol = "$" if currency in (None, "USD") else f"{currency} "
    return f"{symbol}{amount:,.0f}"


def _source(text: str) -> str:
    """Short label for where an estimate came from."""
    if text.startswith("price quoted for the same item by"):
        vendors = [part.split(" (")[0] for part in text.split(" by ", 1)[1].split(" and ")]
        return f"{' & '.join(vendors)}'s price"
    if text.startswith("this vendor's own price"):
        return "own price, if not included"
    return "our rule of thumb"


def _ticks(low: float, high: float) -> tuple[float, float, float]:
    span = high - low
    step = next((s for s in (1000, 2000, 2500, 5000, 10000, 20000, 25000, 50000, 100000) if span / s <= 7), 250000)
    start = (low // step) * step
    end = -(-high // step) * step
    return start, end, step


def _chart(bids: list[dict], winner: str | None) -> str:
    priced = [b for b in bids if b["leveled_price"] is not None]
    if not priced:
        return "<p class='muted'>No bid has a firm price.</p>"
    start, end, step = _ticks(min(b["base_price"] for b in priced) * 0.995, max(b["leveled_price_high"] for b in priced) * 1.005)
    left, right, top, row_h = 150, 640, 30, 48
    height = top + row_h * len(bids) + 10
    x = lambda v: left + (v - start) / (end - start) * (right - left)  # noqa: E731
    parts = [f"<svg viewBox='0 0 760 {height}' width='100%' role='img' aria-label='Leveled price per bid, "
             "with each estimate shown from zero to double'>", "<g class='axis'>"]
    tick = start
    while tick <= end:
        parts.append(f"<line x1='{x(tick):.1f}' x2='{x(tick):.1f}' y1='{top - 6}' y2='{height - 6}'/>"
                     f"<text x='{x(tick):.1f}' y='{top - 12}' text-anchor='middle'>${tick / 1000:g}k</text>")
        tick += step
    parts.append("</g>")
    win = next((b for b in priced if b["vendor_id"] == winner), None)
    for i, b in enumerate(bids):
        y = top + i * row_h + row_h / 2
        failed = b["spec_verdict"] == "fails"
        tag = ("fails spec, left out" if failed else "no firm price" if b["leveled_price"] is None
               else "spec needs review" if b["spec_verdict"] == "needs_review" else "")
        weight = "700" if b["vendor_id"] == winner else "500"
        label = (f"<text x='12' y='{y - 2:.1f}' font-weight='{weight}'>{escape(b['vendor_id'])}"
                 f"{' (leading)' if b['vendor_id'] == winner else ''}</text>"
                 f"<text x='12' y='{y + 13:.1f}' class='muted-text' font-size='11'>{tag}</text>")
        if b["leveled_price"] is None:
            parts.append(f"<g class='row'>{label}<text x='{left}' y='{y + 4:.1f}' class='muted-text'>"
                         "Not ranked: the bid gives no firm price</text></g>")
            continue
        cur = b["currency"]
        lines = [f"{b['vendor_id']}  ({b['file']})", f"Base price: {_money(b['base_price'], cur)}"]
        lines += [f"+ {name}: {_money(v, cur)} (vendor's own price)" for name, v in b["quoted_adders"].items()]
        lines += [f"+ {name}: {_money(v, cur)} estimate, {b['estimate_sources'][name]}" for name, v in b["estimates"].items()]
        lines += ["", f"Leveled price: {_money(b['leveled_price'], cur)}",
                  f"Estimates at zero: {_money(b['leveled_price_low'], cur)}   doubled: {_money(b['leveled_price_high'], cur)}"]
        if failed:
            lines.append("Left out: fails spec compliance")
        dot, soft, own = (("var(--text-tertiary)",) * 3 if failed
                          else ("var(--series-1)", "var(--series-1-soft)", "var(--series-2)"))
        lo, hi = x(b["leveled_price_low"]), x(b["leveled_price_high"])
        parts.append(
            f"<g class='row' data-tip='{escape(chr(10).join(lines))}'>"
            f"<rect class='hit' x='4' y='{y - row_h / 2 + 2:.1f}' width='752' height='{row_h - 4}' rx='6'/>{label}"
            f"<line x1='{x(b['base_price']):.1f}' x2='{x(b['base_price']):.1f}' y1='{y - 9:.1f}' y2='{y + 9:.1f}' "
            "stroke='var(--text-secondary)' stroke-width='2'/>"
            + (f"<line x1='{x(b['base_price']):.1f}' x2='{lo:.1f}' y1='{y:.1f}' y2='{y:.1f}' stroke='{own}' stroke-width='4'/>"
               if b["quoted_adders"] else "")
            + (f"<rect x='{lo:.1f}' y='{y - 6:.1f}' width='{max(hi - lo, 2):.1f}' height='12' rx='4' fill='{soft}'/>"
               if b["estimates"] else "")
            + f"<circle cx='{x(b['leveled_price']):.1f}' cy='{y:.1f}' r='6' fill='{dot}' stroke='var(--surface-1)' stroke-width='2'/>"
            f"<text x='748' y='{y + 4:.1f}' text-anchor='end' font-weight='{weight}'>{_money(b['leveled_price'], cur)}</text></g>")
    if win and len(priced) > 1:
        wx = x(win["leveled_price_high"])
        parts.append(f"<line x1='{wx:.1f}' x2='{wx:.1f}' y1='{top - 4}' y2='{height - 6}' stroke='var(--text-secondary)' "
                     "stroke-dasharray='4 4' stroke-width='1.5'/>")
    parts.append("</svg>")
    return "".join(parts)


def _table(bids: list[dict]) -> str:
    rows = []
    for b in bids:
        cur = b["currency"]
        cell = lambda key: _money(b[key], cur) if b[key] is not None else "–"  # noqa: E731
        lead = (f"{b['lead_time_weeks_min']:g}–{b['lead_time_weeks_max']:g} wk" if b["lead_time_weeks_max"] is not None
                and b["lead_time_weeks_min"] not in (None, b["lead_time_weeks_max"])
                else f"{b['lead_time_weeks_max']:g} wk" if b["lead_time_weeks_max"] is not None else "–")
        rows.append(f"<tr><td>{escape(b['vendor_id'])}</td><td class='num'>{cell('base_price')}</td>"
                    f"<td class='num'>{cell('leveled_price_low')}</td><td class='num'>{cell('leveled_price')}</td>"
                    f"<td class='num'>{cell('leveled_price_high')}</td><td>{lead}</td>"
                    f"<td>{b['validity_days'] or '–'}{' days' if b['validity_days'] else ''}</td>"
                    f"<td>{escape(', '.join(b['risky_terms']) or '–')}</td><td>{escape(b['spec_verdict'] or 'not checked')}</td></tr>")
    return ("<table><tr><th>Vendor</th><th class='num'>Base</th><th class='num'>Estimates at zero</th>"
            "<th class='num'>Leveled</th><th class='num'>Estimates doubled</th><th>Lead time</th><th>Valid for</th>"
            "<th>Risky terms</th><th>Spec</th></tr>" + "".join(rows) + "</table>")


def _scope(bids: list[dict], findings: dict[str, dict]) -> str:
    names = list(bids[0]["scope"])
    head = "".join(f"<th>{escape(b['vendor_id'])}</th>" for b in bids)
    rows = []
    for name in names:
        cells = []
        for b in bids:
            icon, label, tone = STATUS[b["scope"][name]]
            cur = b["currency"]
            if name in b["quoted_adders"]:
                add = f"+{_money(b['quoted_adders'][name], cur)} · own price"
            elif name in b["estimates"]:
                add = f"+{_money(b['estimates'][name], cur)} · est. ({_source(b['estimate_sources'][name])})"
            else:
                add = ""
            f = findings.get(f"{b['vendor_id']}/{name}", {})
            tip = [f.get("explanation", "")]
            for ev in f.get("evidence", []):
                mark = "found in the bid" if ev["verified"] else "NOT found in the bid, check by hand"
                tip.append(f'\n"{ev["quote"]}"\n({ev["file"]}, page {ev["page"]}, {mark})')
            cells.append(f"<td><div class='cell {tone}' data-tip='{escape(chr(10).join(tip))}'>"
                         f"<span class='label'>{icon} {label}</span>"
                         f"{f'<div class=add>{escape(add)}</div>' if add else ''}</div></td>")
        rows.append(f"<tr><th>{escape(name.replace('_', ' '))}</th>{''.join(cells)}</tr>")
    return f"<table><tr><th>Scope item</th>{head}</tr>{''.join(rows)}</table>"


def report(output: dict, agent_input: dict, out: Path) -> Path:
    pdfs = highlight(output, agent_input, out)
    r, findings = output["result"], output["findings"]
    by_topic = {f["topic"]: f for f in findings}
    bids, winner = r["bids"], r["recommended_vendor_id"]
    files = {b["path"] for b in agent_input.get("bids", [])}
    evidence = [ev for f in findings for ev in f["evidence"]]
    verified = sum(ev["verified"] for ev in evidence)
    sources = [_source(s) for b in bids for s in b["estimate_sources"].values()]
    own = sum(len(b["quoted_adders"]) for b in bids)
    rule = sum(s == "our rule of thumb" for s in sources)
    real = len(sources) - rule + own  # vendor's own prices, plus amounts taken from other bids
    reason = (output.get("human_reason") or "").split(" Check:")[0].strip().rstrip(".")

    steps = [("Read", f"{len(files)} bids", f"by {output['model']}"
              + (f", {len(r['self_corrections'])} re-read" if r["self_corrections"] else "")),
             ("Check", f"{verified}/{len(evidence)}", "quotes found in the bids"),
             ("Level", f"{real}/{real + rule}", "missing items priced from real bid prices"),
             ("Compare", str(len(r["revisions"])), "revisions tracked"),
             ("Decide", "Person" if output["needs_human"] else "Agent", "makes the final call"),
             ("Ask", str(len(r["questions"])), "vendor emails drafted")]
    step_html = "".join(f"<div class='step'><b>{i}. {name}</b><div class='num'>{num}</div><div class='who'>{escape(note)}</div></div>"
                        for i, (name, num, note) in enumerate(steps, start=1))

    if output["needs_human"]:
        banner = (f"<div class='banner warn'><div class='icon'>!</div><div><div class='big'>A person should decide"
                  f"{f' · {escape(winner)} is leading' if winner else ''}</div><div class='muted'>{escape(reason)}.</div></div></div>")
    else:
        banner = (f"<div class='banner good'><div class='icon'>✓</div><div><div class='big'>Recommended: {escape(winner)}</div>"
                  "<div class='muted'>It stays cheapest with every estimate at zero and at double.</div></div></div>")

    revisions = [f for f in findings if f["topic"].endswith("/revision") and f["evidence"]]
    checks = [f for f in findings if f["needs_human"] and f["topic"] != "recommendation"]
    emails = "".join(
        f"<div class='card' style='margin-top:0'><b>{escape(q['vendor_id'])}</b>"
        + ("<span class='badge warn'>could change the winner</span>" if q["affects_recommendation"]
           else "<span class='badge muted'>unlikely to change the winner</span>")
        + f"<button data-copy='email-{i}'>Copy</button><pre id='email-{i}'>{escape(q['email'])}</pre></div>"
        for i, q in enumerate(r["questions"]))
    links = "".join(f"<li><a href='{escape(p.name)}'>{escape(p.name)}</a></li>" for p in pdfs)

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bid leveling: {escape(output['item_id'])}</title><style>{CSS}</style></head>
<body><div class="viz-root">
<h1>Bid leveling: {escape(output['item_id'])}</h1>
<div class="meta">{len(files)} bid files from {len(bids)} vendors · {output['time_seconds']:.0f} s · ${output['cost_usd']:.4f} at paid-tier prices · run {escape(output['run_id'])}</div>
<div class="card">{banner}</div>
<div class="steps" style="margin-top:16px">{step_html}</div>
<div class="card"><h2>Leveled price per bid</h2>
<div class="legend"><span><svg width="12" height="14"><line x1="6" x2="6" y1="1" y2="13" stroke="var(--text-secondary)" stroke-width="2"/></svg>Base price</span>
<span><svg width="18" height="8"><line x1="0" x2="18" y1="4" y2="4" stroke="var(--series-2)" stroke-width="4"/></svg>+ vendor's own prices for excluded items</span>
<span><svg width="22" height="12"><rect width="22" height="12" rx="4" fill="var(--series-1-soft)"/></svg>Estimates (other bids' prices or our rule of thumb), from zero to double</span>
<span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="var(--series-1)"/></svg>Leveled price</span>
<span><svg width="14" height="12"><line x1="7" x2="7" y1="0" y2="12" stroke="var(--text-secondary)" stroke-dasharray="3 3" stroke-width="1.5"/></svg>Leader with estimates doubled</span></div>
<div class="scroll">{_chart(bids, winner)}</div>
<div class="small muted">A bid whose range starts left of the dashed line could still win once its missing items are priced. Hover a row for the breakdown.</div>
<details><summary>Show as a table</summary><div class="scroll">{_table(bids)}</div></details></div>
<div class="card"><h2>Why</h2><ul>{''.join(f'<li>{escape(x)}</li>' for x in r['reasons'])}</ul></div>
<div class="card"><h2>What each bid includes</h2><div class="small muted" style="margin-bottom:8px">Hover a cell to see the bid's own words and page.</div><div class="scroll">{_scope(bids, by_topic)}</div></div>
{f'<div class="card"><h2>Revisions</h2><ul>{"".join(f"<li><b>{escape(f['topic'].split('/')[0])}</b>: {escape(f['explanation'])}</li>" for f in revisions)}</ul></div>' if revisions else ''}
{f'<div class="card"><h2>Check these first</h2><ul>{"".join(f"<li><b>{escape(f['topic'])}</b>: {escape(f['explanation'])}</li>" for f in checks)}</ul></div>' if checks else ''}
<div class="card"><h2>Questions to send the vendors</h2><div class="email">{emails or '<span class="muted">Nothing to ask.</span>'}</div></div>
<div class="card"><h2>Evidence</h2><div class="small muted">Every verified quote highlighted in its bid (green = included, red = excluded or risky, yellow = unclear).</div><ul>{links}</ul></div>
<div id="tip"></div></div><script>{JS}</script></body></html>"""
    target = out / "report.html"
    target.write_text(html)
    return target


if __name__ == "__main__":
    output = json.loads(Path(sys.argv[1]).read_text())
    agent_input = json.loads(Path(sys.argv[2]).read_text())
    print("wrote", report(output, agent_input, Path(sys.argv[3] if len(sys.argv) > 3 else "highlights")))
