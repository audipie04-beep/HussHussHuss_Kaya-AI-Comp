from agents.delivery_risk.agent import Input, run

SCHED = "data/schedule/schedule.csv"
ORDERS = "data/schedule/orders.csv"


def _risks():
    out = run(Input(schedule_path=SCHED, orders_path=ORDERS))
    return out, {i.item_id: i for i in out.result.items}


def test_risk_levels():
    _, r = _risks()
    assert r["XFMR-2000KVA-01"].risk == "high"      # earliest arrival already after need-by
    assert r["SWGR-480V-01"].risk == "medium"       # only the slow end is late
    assert r["CHILLER-01"].risk == "unknown"        # blank lead time


def test_unordered_item_is_flagged():
    out, r = _risks()
    assert r["PANEL-LV-01"].po_id == "NONE"
    assert any(f.topic == "delivery_PANEL-LV-01" and f.needs_human for f in out.findings)


def test_every_quote_verified_and_sorted():
    out, _ = _risks()
    assert all(e.verified for f in out.findings for e in f.evidence)
    assert out.result.items[0].risk == "high"
    assert out.model is None and out.cost_usd == 0
