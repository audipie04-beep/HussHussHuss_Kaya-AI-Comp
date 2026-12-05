"""Run the bid leveler once, record every step, and show the whole loop as a walkthrough page:
input -> read (AI) -> check -> level -> compare -> decide -> ask -> output.

Run:  python -m agents.bid_leveler.demo data/bids/case_02/input.json [out_folder]
Writes out_folder/demo.html (default: highlights/demo/), plus output.json, report.html and the
highlighted bids. Nothing is faked: it wraps the real model calls and checks to record them.
"""

import base64
import json
import re
import sys
import threading
from html import escape
from pathlib import Path

import pymupdf

import agents.bid_leveler.agent as agent
from agents.bid_leveler.eval import score
from agents.bid_leveler.report import CSS, _chart, report
from shared.documents import load


def _record(inp: dict) -> tuple[agent.AgentOutput, dict[str, list[dict]]]:
    """Run the agent, keeping each model answer and what the checker said about it, per bid file."""
    reads: dict[str, list[dict]] = {}
    lock = threading.Lock()
    real_ask, real_problems = agent.ask, agent._problems

    def ask(system, prompt, schema):
        result = real_ask(system, prompt, schema)
        file = re.search(r'file="([^"]+)"', prompt).group(1)
        with lock:
            reads.setdefault(file, []).append({"retry": "<problems>" in prompt, "seconds": round(result.seconds, 1),
                                               "answer": result.parsed.model_dump(mode="json")})
        return result

    def problems(doc, extract):
        found = real_problems(doc, extract)
        with lock:
            for attempt in reads.get(doc.path.name, []):
                if "problems" not in attempt:
                    attempt["problems"] = found
                    break
        return found

    agent.ask, agent._problems = ask, problems
    try:
        output = agent.run(agent.Input.model_validate(inp))
    finally:
        agent.ask, agent._problems = real_ask, real_problems
    return output, reads


def _changes(before: dict, after: dict) -> list[list[str]]:
    """What the retry changed, as [field, first answer, after retry]."""
    out = []
    show = lambda v: json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v  # noqa: E731
    for key in ("base_price", "currency", "lead_time_weeks_min", "lead_time_weeks_max", "validity_days"):
        if before.get(key) != after.get(key):
            out.append([key, show(before.get(key)), show(after.get(key))])
    for key in ("price_quote", "lead_time_quote"):
        a, b = (before.get(key) or {}).get("text"), (after.get(key) or {}).get("text")
        if a != b:
            out.append([key, show(a), show(b)])
    old = {s["scope"]: s for s in before["scope"]}
    for item in after["scope"]:
        prev = old.get(item["scope"])
        if prev is None:
            out.append([item["scope"], "(not reported)", item["status"]])
            continue
        for key in ("status", "price_if_added"):
            if prev.get(key) != item.get(key):
                out.append([f"{item['scope']} {key}", show(prev.get(key)), show(item.get(key))])
        a, b = (prev.get("quote") or {}).get("text"), (item.get("quote") or {}).get("text")
        if a != b:
            out.append([f"{item['scope']} quote", show(a), show(b)])
    return out


def _pages(path: Path) -> list[str]:
    """Each page of a PDF as a base64 JPEG, so the walkthrough shows the real document."""
    if path.suffix.lower() != ".pdf":
        return []
    with pymupdf.open(path) as pdf:
        return [base64.b64encode(page.get_pixmap(dpi=110).tobytes("jpg", jpg_quality=82)).decode() for page in pdf]


def build(input_path: Path, out: Path) -> Path:
    inp = json.loads(input_path.read_text())
    output, reads = _record(inp)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(output.model_dump_json())
    (out / "output.json").write_text(json.dumps(data, indent=2))
    report(data, inp, out)  # report.html + highlighted bids, linked from the last step

    expected = input_path.parent / "expected.json"
    checks, misses = score(output, json.loads(expected.read_text())) if expected.exists() else ({}, [])
    docs = []
    for bid in inp["bids"]:
        path = Path(bid["path"])
        doc = load(path)
        attempts = reads.get(path.name, [])
        docs.append({"vendor": bid["vendor_id"], "revision": bid.get("revision", 0), "file": path.name,
                     "pages": doc.pages, "images": _pages(path), "attempts": attempts,
                     "changes": _changes(attempts[0]["answer"], attempts[1]["answer"]) if len(attempts) > 1 else []})
    blob = {"input": inp, "input_file": str(input_path), "docs": docs, "system": agent.SYSTEM,
            "scope_rates": {k: r for k, (_, r) in agent.SCOPE.items()}, "output": data,
            "chart": _chart(data["result"]["bids"], data["result"]["recommended_vendor_id"]),
            "score": {"checks": checks, "misses": misses}}
    html = PAGE.replace("/*CSS*/", CSS + DEMO_CSS).replace("/*JS*/", DEMO_JS).replace(
        "/*DATA*/", json.dumps(blob).replace("</", "<\\/")).replace("{TITLE}", escape(data["item_id"]))
    target = out / "demo.html"
    target.write_text(html)
    return target


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Bid leveler walkthrough: {TITLE}</title>
<style>/*CSS*/</style></head><body><div class="viz-root">
<h1>Bid leveler, one full run: {TITLE}</h1><div class="meta" id="meta"></div>
<nav class="flow" id="flow"></nav>
<div class="controls"><button id="back">← Back</button><button id="play">▶ Play</button><button id="next">Next →</button>
<span class="muted small">or use the arrow keys</span></div>
<main id="step"></main><div id="tip"></div></div>
<script id="data" type="application/json">/*DATA*/</script><script>/*JS*/</script></body></html>"""

DEMO_CSS = """
.flow { display: flex; gap: 6px; overflow-x: auto; margin: 18px 0 10px; padding-bottom: 4px; }
.flow a { flex: none; display: flex; flex-direction: column; align-items: center; min-width: 86px; padding: 8px 10px;
  border-radius: 10px; border: 1px solid var(--border); background: var(--surface-1); color: var(--text-secondary);
  text-decoration: none; cursor: pointer; font-size: 13px; position: relative; }
.flow a .who { font-size: 10.5px; text-transform: uppercase; letter-spacing: .05em; color: var(--text-tertiary); }
.flow a.done { color: var(--text-primary); } .flow a.done .who { color: var(--good); }
.flow a.now { border-color: var(--series-1); box-shadow: 0 0 0 2px var(--series-1-soft); color: var(--text-primary); font-weight: 600; }
.flow .arrow { flex: none; align-self: center; color: var(--text-tertiary); }
.controls { display: flex; gap: 8px; align-items: center; margin-bottom: 4px; }
.controls button { float: none; font-size: 13px; padding: 5px 12px; }
.lead { font-size: 15px; margin: 2px 0 14px; max-width: 760px; }
.tag { display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: 6px; vertical-align: middle; }
.tag.ai { background: #efe9ff; color: #5b3fd6; } .tag.code { background: var(--good-bg); color: var(--good); }
@media (prefers-color-scheme: dark) { .tag.ai { background: #2b2350; color: #b9a8ff; } }
.three { display: grid; grid-template-columns: 1fr auto 1.3fr auto 1fr; gap: 10px; align-items: stretch; }
.three .arrow { align-self: center; font-size: 22px; color: var(--text-tertiary); }
@media (max-width: 760px) { .three { grid-template-columns: 1fr; } .three .arrow { transform: rotate(90deg); justify-self: center; } }
.box { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.box h3 { margin: 0 0 8px; font-size: 13px; text-transform: uppercase; letter-spacing: .05em; color: var(--text-secondary); }
ol.loop { margin: 0; padding-left: 20px; } ol.loop li { margin: 5px 0; }
pre.json { background: var(--surface-2); border-radius: 8px; padding: 12px; font: 12px/1.5 ui-monospace, Menlo, monospace;
  overflow: auto; max-height: 420px; margin: 0; white-space: pre; }
.tabs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
.tabs button { float: none; } .tabs button.on { border-color: var(--series-1); color: var(--series-1); font-weight: 600; }
.paper { display: grid; gap: 10px; max-height: 640px; overflow-y: auto; margin-top: 8px; }
.paper img { width: 100%; height: auto; border: 1px solid var(--border); border-radius: 4px; background: #fff; }
.paper pre { overflow: auto; background: var(--surface-2); border-radius: 6px;
  padding: 10px; font: 11.5px/1.45 ui-monospace, Menlo, monospace; white-space: pre-wrap; margin: 0; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }
.kv td:first-child { color: var(--text-secondary); white-space: nowrap; width: 1%; }
.q { color: var(--text-secondary); font-size: 12px; } .q::before { content: "“"; } .q::after { content: "”"; }
.ok { color: var(--good); font-weight: 600; } .no { color: var(--bad); font-weight: 600; } .maybe { color: var(--warn); font-weight: 600; }
.receipt td { padding: 4px 6px; border: 0; } .receipt tr.total td { border-top: 1px solid var(--border); font-weight: 700; }
.receipt .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.chip { background: var(--surface-2); border-radius: 8px; padding: 6px 10px; font-size: 13px; }
.chip b { display: block; font-size: 11px; color: var(--text-secondary); font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.fade { animation: fade .35s ease; } @keyframes fade { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; } }
"""

DEMO_JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const O = D.output, R = O.result;
const el = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls;
  for (const k of kids) if (k != null) e.append(k instanceof Node ? k : document.createTextNode(String(k))); return e; };
const money = (v, c) => v == null ? '–' : (c && c !== 'USD' ? c + ' ' : '$') + Math.round(v).toLocaleString('en-US');
const nice = s => s.replace(/_/g, ' ');
const STATUS = {included: ['ok', '✓ included'], excluded: ['no', '✕ excluded'], not_mentioned: ['maybe', '? not mentioned'], unclear: ['maybe', '~ unclear']};
const card = (...kids) => el('div', 'card', ...kids);
const h2 = (text, who) => { const h = el('h2', null, text); if (who) h.append(el('span', 'tag ' + (who === 'AI' ? 'ai' : 'code'), who === 'AI' ? 'done by AI' : 'done by code')); return h; };
const quote = q => q ? el('div', 'q', `${q.text}`) : null;
const evidence = O.findings.flatMap(f => f.evidence);
const verified = evidence.filter(e => e.verified).length;
const calls = D.docs.flatMap(d => d.attempts);
const retried = D.docs.filter(d => d.attempts.length > 1);
const right = Object.values(D.score.checks).reduce((a, [r]) => a + r, 0), total = Object.values(D.score.checks).reduce((a, [, t]) => a + t, 0);

document.getElementById('meta').textContent = `${D.docs.length} bid files · read by ${O.model} · ${O.time_seconds.toFixed(0)} s in total · $${O.cost_usd.toFixed(4)} at paid-tier prices`;

const STEPS = [
  {name: 'The job', who: '', render: job}, {name: 'Input', who: '', render: input},
  {name: 'Read', who: 'AI', render: read}, {name: 'Check', who: 'code', render: check},
  {name: 'Level', who: 'code', render: level}, {name: 'Compare', who: 'code', render: compare},
  {name: 'Decide', who: 'code', render: decide}, {name: 'Ask', who: 'code', render: ask},
  {name: 'Output', who: '', render: output}];

function job() {
  const inBox = el('div', 'box', el('h3', null, 'In'), el('div', null, el('code', null, D.input_file)),
    el('ul', null, ...D.docs.map(d => el('li', null, `${d.vendor}: ${d.file}${d.revision ? ' (revision ' + d.revision + ')' : ''}`))),
    el('div', 'small muted', 'plus each vendor\'s spec verdict from the spec compliance agent'));
  const loop = el('ol', 'loop', ...[
    ['Read', 'AI', 'pulls price, lead time, scope and risky terms out of each bid, with exact quotes'],
    ['Check', 'code', 'every quote must be in the bid and every number in the bid itself; problems go back to the AI once'],
    ['Level', 'code', 'adds the cost of what each bid leaves out, from real prices first'],
    ['Compare', 'code', 'shows what changed between revisions of a bid'],
    ['Decide', 'code', 'cheapest complete bid; decides alone only if the answer is safe'],
    ['Ask', 'code', 'drafts emails asking vendors about what they left out']].map(([n, w, t]) =>
      el('li', null, el('b', null, n), el('span', 'tag ' + (w === 'AI' ? 'ai' : 'code'), w), ' ' + t)));
  const outBox = el('div', 'box', el('h3', null, 'Out'), el('div', null, el('code', null, 'output.json')),
    el('ul', null, el('li', null, 'the decision, or why a person must decide'), el('li', null, `${O.findings.length} findings; ${O.findings.filter(f => f.evidence.length).length} of them quote the bid with a page`),
      el('li', null, 'each bid\'s leveled price and where every added amount came from'), el('li', null, `${R.questions.length} draft vendor emails`)));
  return [el('p', 'lead', 'The question: which bid is really the cheapest for the same complete job, and can we trust the answer? The AI only reads and quotes. Code checks its work, does all the maths and makes the call.'),
    el('div', 'three', inBox, el('div', 'arrow', '→'), el('div', 'box', el('h3', null, 'Agent loop'), loop), el('div', 'arrow', '→'), outBox)];
}

function input() {
  const notes = el('table', 'kv', ...[
    ['item_id', 'what is being bought'], ['bids', 'one entry per bid file: vendor, file path, and a revision number if a vendor sent updates'],
    ['spec_verdicts', 'from the spec compliance agent: passes, fails or needs_review'], ['spec_questions', 'optional: the spec agent\'s questions per vendor, added to its email'], ['allowance_rates', 'optional: fallback % used only when no bid prices an item']]
    .map(([k, v]) => el('tr', null, el('td', null, el('code', null, k)), el('td', null, v))));
  const view = el('div');
  const tabs = el('div', 'tabs');
  let showText = false, current = 0;
  const draw = () => {
    const d = D.docs[current];
    [...tabs.children].forEach((b, i) => b.className = i === current ? 'on' : '');
    const paper = el('div', 'paper');
    if (d.images.length && !showText) d.images.forEach(src => { const img = el('img'); img.src = 'data:image/jpeg;base64,' + src; img.alt = d.file; paper.append(img); });
    else d.pages.forEach((text, i) => paper.append(el('pre', null, `page ${i + 1}\n\n${text}`)));
    const toggle = el('button', null, showText || !d.images.length ? 'Show the document' : 'Show the text the AI receives');
    toggle.onclick = () => { showText = !showText; draw(); };
    view.replaceChildren(el('div', 'small muted', `${d.file} · ${d.pages.length} page(s) `, d.images.length ? toggle : null), paper);
  };
  D.docs.forEach((d, i) => { const b = el('button', null, `${d.vendor} · ${d.file}`); b.onclick = () => { current = i; draw(); }; tabs.append(b); });
  draw();
  return [el('p', 'lead', 'The agent gets one small JSON file. It names the item and points to each vendor\'s bid document.'),
    el('div', 'grid2', card(h2('input.json'), el('pre', 'json', JSON.stringify(D.input, null, 2)), notes),
      card(h2('The bids it points to'), tabs, view))];
}

function answerTable(a) {
  const rows = [['Price', a.base_price == null ? 'not found' : money(a.base_price, a.currency), a.price_quote],
    ['Lead time', a.lead_time_weeks_max == null ? 'not found' : (a.lead_time_weeks_min !== a.lead_time_weeks_max && a.lead_time_weeks_min != null ? `${a.lead_time_weeks_min}–${a.lead_time_weeks_max}` : a.lead_time_weeks_max) + ' weeks', a.lead_time_quote],
    ['Price valid for', a.validity_days == null ? 'not found' : a.validity_days + ' days', null]];
  const t = el('table', 'kv', ...rows.map(([k, v, q]) => el('tr', null, el('td', null, k), el('td', null, el('b', null, v), quote(q)))));
  for (const s of a.scope) {
    const [cls, label] = STATUS[s.status];
    t.append(el('tr', null, el('td', null, nice(s.scope)), el('td', null, el('span', cls, label),
      s.price_if_added != null ? el('span', null, ` · priced at ${money(s.price_if_added)}`) : null, quote(s.quote))));
  }
  for (const term of a.terms) t.append(el('tr', null, el('td', null, nice(term.kind)),
    el('td', null, term.risky ? el('span', 'no', '⚠ risky ') : el('span', 'ok', 'ok '), term.summary, quote(term.quote))));
  return t;
}

function read() {
  const sys = el('details', null, el('summary', null, 'The fixed instructions every request gets'), el('pre', 'json', D.system));
  const cards = D.docs.map(d => {
    const first = d.attempts[0];
    return card(h2(`${d.vendor} · ${d.file}`), el('div', 'small muted', `Answered in ${first.seconds} s` +
      (d.attempts.length > 1 ? ' · the checker will send this one back (next step)' : '')), answerTable(first.answer),
      el('details', null, el('summary', null, 'Raw answer (JSON)'), el('pre', 'json', JSON.stringify(first.answer, null, 2))));
  });
  return [el('p', 'lead', `Each bid goes to the AI in its own request, all ${D.docs.length} at the same time. The request is the bid's text plus fixed instructions, and the AI must answer by filling in a fixed form: numbers, a status for each of 7 scope items, risky terms, and the exact words that prove each answer. This is its first answer for each bid.`),
    sys, el('div', 'grid2', ...cards)];
}

function check() {
  const cards = D.docs.map(d => {
    const first = d.attempts[0], problems = first.problems || [];
    if (!problems.length) return card(h2(`${d.vendor} · ${d.file}`), el('div', 'ok', '✓ Every quote is in the bid and every number is in its quote. Accepted.'));
    const left = (d.attempts[1] && d.attempts[1].problems) || [];
    const changes = el('table', null, el('tr', null, el('th', null, 'Field'), el('th', null, 'First answer'), el('th', null, 'After retry')),
      ...d.changes.map(([f, a, b]) => el('tr', null, el('td', null, nice(f)), el('td', null, a), el('td', null, b))));
    return card(h2(`${d.vendor} · ${d.file}`), el('div', 'no', `✕ ${problems.length} problem(s) in the first answer:`),
      el('ul', null, ...problems.map(p => el('li', null, p))),
      el('div', null, `→ Sent back to the AI once, with these problems listed (${d.attempts[1].seconds} s).`),
      el('div', left.length ? 'maybe' : 'ok', left.length ? `${problems.length - left.length} of ${problems.length} fixed. The rest aren't trusted: they're flagged for a person or not used.` : `✓ All ${problems.length} fixed.`),
      d.changes.length ? el('details', null, el('summary', null, 'What the retry changed'), changes) : null);
  });
  const list = el('table', null, el('tr', null, el('th', null, 'Found?'), el('th', null, 'Quote'), el('th', null, 'Where')),
    ...evidence.map(e => el('tr', null, el('td', e.verified ? 'ok' : 'no', e.verified ? '✓' : '✕'), el('td', null, e.quote), el('td', 'small', `${e.file} p.${e.page}`))));
  return [el('p', 'lead', 'Code never trusts the AI. First it compares each answer with the bid: is every quote really there, and is every number inside its own quote? If not, the AI gets one retry with the problems listed.'),
    el('div', 'grid2', ...cards),
    card(h2('Then every quote in the final findings is checked again'), el('div', 'chips', el('div', 'chip', el('b', null, 'found in the bid'), `${verified} of ${evidence.length}`)),
      el('div', 'small muted', 'The match ignores case and spacing and allows tiny wording differences (90% the same); numbers must appear exactly. A quote that isn\'t found is never passed off as true: its finding goes to a person.'),
      el('details', null, el('summary', null, 'See every quote'), list))];
}

function level() {
  const rates = Object.entries(D.scope_rates).filter(([, r]) => r).map(([k, r]) => `${nice(k)} ${(r * 100).toFixed(1)}%`).join(', ');
  const cards = R.bids.map(b => {
    if (b.base_price == null) return card(h2(b.vendor_id), el('div', 'muted', 'No firm price in this bid, so it can\'t be leveled or ranked.'));
    const t = el('table', 'receipt', el('tr', null, el('td', null, 'Base price'), el('td', 'num', money(b.base_price, b.currency)), el('td', 'small muted', 'from the bid')));
    for (const [k, v] of Object.entries(b.quoted_adders)) t.append(el('tr', null, el('td', null, el('span', 'swatch', ''), '+ ' + nice(k)), el('td', 'num', money(v, b.currency)), el('td', 'small muted', 'this vendor\'s own price')));
    for (const [k, v] of Object.entries(b.estimates)) t.append(el('tr', null, el('td', null, el('span', 'swatch', ''), '+ ' + nice(k)), el('td', 'num', money(v, b.currency)), el('td', 'small muted', 'estimate: ' + b.estimate_sources[k])));
    t.append(el('tr', 'total', el('td', null, '= Leveled price'), el('td', 'num', money(b.leveled_price, b.currency)), el('td')));
    [...t.querySelectorAll('.swatch')].forEach((s, i) => s.style.background = i < Object.keys(b.quoted_adders).length ? 'var(--series-2)' : 'var(--series-1-soft)');
    const included = Object.entries(b.scope).filter(([, s]) => s === 'included').map(([k]) => nice(k));
    const flagged = Object.entries(b.scope).filter(([k, s]) => s !== 'included' && !(k in b.quoted_adders) && !(k in b.estimates)).map(([k]) => nice(k));
    return card(h2(b.vendor_id + (b.spec_verdict === 'fails' ? ' (fails spec)' : '')), t,
      el('div', 'small', `If every estimate were zero: ${money(b.leveled_price_low, b.currency)} · doubled: ${money(b.leveled_price_high, b.currency)}`),
      el('div', 'small muted', `Already included: ${included.join(', ') || 'nothing'}` + (flagged.length ? ` · flagged but not priced: ${flagged.join(', ')}` : '')));
  });
  return [el('p', 'lead', 'Bids leave different things out, so code adds the cost of each missing item to put every bid on the same scope. It uses real prices first: the vendor\'s own price for the item, then what other vendors quoted for the same item. Only if no bid prices an item does it use a rule of thumb (' + rates + ' of base price). The rule of thumb is our assumption, not from any bid, so every amount that isn\'t this vendor\'s own price is labeled an estimate and the decision is tested with it at zero and at double.'),
    el('div', 'grid2', ...cards)];
}

function compare() {
  if (!R.revisions.length) return [el('p', 'lead', 'When a vendor sends a revised bid, this step lists what changed: price, scope items, lead time, new risky terms, and whether the bid really got cheaper once leveled.'),
    card(el('div', 'muted', 'No vendor sent a revision in this case, so there is nothing to compare.'))];
  const rev = O.findings.filter(f => f.topic.endsWith('/revision'));
  return [el('p', 'lead', 'Code compares each vendor\'s newest bid with the one before. If a revision is only a letter changing a few terms, the rest is carried over from the earlier bid.'),
    ...R.revisions.map(c => card(h2(`${c.vendor_id}: revision ${c.from_revision} → ${c.to_revision}`),
      el('table', 'kv', el('tr', null, el('td', null, 'Base price'), el('td', null, c.price_change == null ? '–' : (c.price_change > 0 ? '+' : '') + money(c.price_change))),
        el('tr', null, el('td', null, 'Leveled price'), el('td', null, c.leveled_price_change == null ? '–' : (c.leveled_price_change > 0 ? '+' : '') + money(c.leveled_price_change))),
        el('tr', null, el('td', null, 'Scope changes'), el('td', null, Object.entries(c.scope_changes).map(([k, v]) => `${nice(k)}: ${v}`).join('; ') || 'none')),
        el('tr', null, el('td', null, 'Max lead time'), el('td', null, c.lead_time_max_change_weeks ? `${c.lead_time_max_change_weeks > 0 ? '+' : ''}${c.lead_time_max_change_weeks} weeks` : 'no change')),
        el('tr', null, el('td', null, 'New risky terms'), el('td', null, c.new_risky_terms.join(', ') || 'none'))),
      ...rev.filter(f => f.topic.startsWith(c.vendor_id + '/')).map(f => el('p', null, f.explanation))))];
}

function decide() {
  const chart = el('div', 'scroll'); chart.innerHTML = D.chart;
  const banner = O.needs_human ? el('div', 'banner warn', el('div', 'icon', '!'), el('div', null, el('div', 'big', 'A person should decide' + (R.recommended_vendor_id ? ` · ${R.recommended_vendor_id} is leading` : '')), el('div', 'muted', (O.human_reason || '').split(' Check:')[0])))
    : el('div', 'banner good', el('div', 'icon', '✓'), el('div', null, el('div', 'big', `Recommended: ${R.recommended_vendor_id}`), el('div', 'muted', 'It stays cheapest with every estimate at zero and at double.')));
  return [el('p', 'lead', 'Code ranks the bids by leveled price, leaving out bids that fail the spec check or have no firm price. Then the safety test: the leader must stay cheapest even if its own estimates double and every rival\'s estimates drop to zero. If it passes, the agent decides. If not, a person decides, with the amounts that would change the answer.'),
    card(h2('The safety test'), chart, el('div', 'small muted', 'Dot = leveled price. Blue band = estimates from zero to double. Orange = the vendor\'s own prices. Dashed line = the leader with its estimates doubled: any bid whose band starts left of it could still win.')),
    card(h2('Reasons'), el('ul', null, ...R.reasons.map(r => el('li', null, r)))), card(banner)];
}

function ask() {
  return [el('p', 'lead', 'Instead of guessing what a missing item costs, the agent drafts an email asking the vendor. Emails whose answers could change the winner are marked. A person reviews and sends them.'),
    ...R.questions.map(q => card(h2(q.vendor_id), el('span', 'badge ' + (q.affects_recommendation ? 'warn' : 'muted'), q.affects_recommendation ? 'could change the winner' : 'unlikely to change the winner'),
      el('pre', null, q.email)))];
}

function output() {
  const counts = {}; O.findings.forEach(f => counts[f.status] = (counts[f.status] || 0) + 1);
  const chips = el('div', 'chips', ...[['needs_human', String(O.needs_human)], ['recommended_vendor_id', R.recommended_vendor_id || 'none'],
    ['findings', `${O.findings.length} (${Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(', ')})`], ['quotes found', `${verified}/${evidence.length}`],
    ['model', O.model], ['time', `${O.time_seconds.toFixed(0)} s`], ['cost', `$${O.cost_usd.toFixed(4)}`]].map(([k, v]) => el('div', 'chip', el('b', null, k), v)));
  const example = O.findings.find(f => f.evidence.length && f.status === 'deviates') || O.findings[0];
  const scored = total ? card(h2('Checked against the answer key'), el('div', 'chips', el('div', 'chip', el('b', null, 'checks right'), `${right} of ${total}`)),
    el('table', null, ...Object.entries(D.score.checks).map(([k, [r, t]]) => el('tr', null, el('td', null, nice(k)), el('td', r === t ? 'ok' : 'no', `${r}/${t}`)))),
    D.score.misses.length ? el('div', 'small muted', 'Notes: ' + D.score.misses.join('; ')) : null) : null;
  const link = el('a', null, 'Open the one-page report for a person'); link.href = 'report.html';
  return [el('p', 'lead', 'Everything ends up in one JSON file in the format all three of our agents share, so Kaya\'s agent can read any of them the same way.'),
    card(h2('output.json at a glance'), chips, el('div', null, el('b', null, 'human_reason: '), O.human_reason || 'none'), el('p', null, link)),
    el('div', 'grid2', card(h2('One finding, as it appears in the output'), el('pre', 'json', JSON.stringify(example, null, 2))), scored),
    card(h2('The whole output.json'), el('pre', 'json', JSON.stringify(O, null, 2)))];
}

let now = 0, timer = null;
const flow = document.getElementById('flow');
STEPS.forEach((s, i) => { if (i) flow.append(el('span', 'arrow', '→'));
  const a = el('a', null, `${i}. ${s.name}`, el('span', 'who', s.who ? `by ${s.who}` : '')); a.onclick = () => go(i); flow.append(a); });
function go(i) {
  now = Math.max(0, Math.min(STEPS.length - 1, i));
  [...flow.querySelectorAll('a')].forEach((a, j) => a.className = j < now ? 'done' : j === now ? 'now' : '');
  flow.querySelectorAll('a')[now].scrollIntoView({block: 'nearest', inline: 'center'});
  const main = document.getElementById('step');
  main.replaceChildren(el('div', 'fade', ...STEPS[now].render()));
  document.getElementById('back').disabled = now === 0; document.getElementById('next').disabled = now === STEPS.length - 1;
}
document.getElementById('back').onclick = () => go(now - 1);
document.getElementById('next').onclick = () => go(now + 1);
document.getElementById('play').onclick = e => {
  if (timer) { clearInterval(timer); timer = null; e.target.textContent = '▶ Play'; return; }
  if (now === STEPS.length - 1) go(0);
  e.target.textContent = '❚❚ Pause';
  timer = setInterval(() => { if (now === STEPS.length - 1) { clearInterval(timer); timer = null; e.target.textContent = '▶ Play'; } else go(now + 1); }, 7000);
};
document.addEventListener('keydown', e => { if (e.key === 'ArrowRight') go(now + 1); if (e.key === 'ArrowLeft') go(now - 1); });
go(0);
"""


if __name__ == "__main__":
    print("wrote", build(Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else "highlights/demo")))
