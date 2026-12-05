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


# ---- hard cases (files written to a temp folder) ----
def _run_text(tmp_path, sched, orders, buffer_days=0, today=None):
    s, o = tmp_path / "s.csv", tmp_path / "o.csv"
    s.write_bytes(sched.encode("utf-8"))
    o.write_bytes(orders.encode("utf-8"))
    out = run(Input(schedule_path=str(s), orders_path=str(o), buffer_days=buffer_days, today=today))
    return out, [i for i in out.result.items]


HDR = "po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max\n"


def test_excel_bom_does_not_crash(tmp_path):
    out, items = _run_text(tmp_path, "\ufeffitem_id,need_by_date\nA,2027-03-01\n", "\ufeff" + HDR + "P1,A,V,2026-12-01,10,12\n")
    assert items[0].risk == "low"


def test_min_greater_than_max_goes_to_human(tmp_path):
    out, items = _run_text(tmp_path, "item_id,need_by_date\nA,2027-03-01\n", HDR + "P1,A,V,2026-12-01,20,10\n")
    assert items[0].risk == "unknown"
    assert out.findings[0].status == "unclear" and out.findings[0].needs_human


def test_arrival_exactly_on_need_by_is_not_late(tmp_path):
    # 2026-12-01 + 12 weeks = 2027-02-23
    out, items = _run_text(tmp_path, "item_id,need_by_date\nA,2027-02-23\n", HDR + "P1,A,V,2026-12-01,12,12\n")
    assert items[0].risk == "low" and items[0].days_late == 0


def test_duplicate_pos_reported_separately_and_bad_rows_survive(tmp_path):
    sched = "item_id,need_by_date\r\nA,2027-03-01\r\n\r\nB,not-a-date\r\n"
    orders = HDR.replace("\n", "\r\n") + "P1,A,V1,2026-12-01,10,12\r\nP2,A,V2,2026-12-01,30,35\r\nP3,B,V1,2026-12-01,5,6\r\nP4,ZZ,V1,2026-12-01,5,6\r\n"
    out, items = _run_text(tmp_path, sched, orders)
    by_po = {i.po_id: i.risk for i in items}
    assert by_po == {"P1": "low", "P2": "high", "P3": "unknown", "P4": "unknown"}


# ---- nasty inputs ----
import pytest

S = "item_id,need_by_date\n"


@pytest.mark.parametrize("weeks", ["1e9", "nan", "inf", "-5"])
def test_absurd_lead_times_become_unknown_not_a_crash(tmp_path, weeks):
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", HDR + f"P1,A,V,2026-12-01,{weeks},{weeks}\n")
    assert items[0].risk == "unknown"


def test_item_ids_match_ignoring_spaces_and_case(tmp_path):
    out, items = _run_text(tmp_path, S + "A-1,2027-03-01\n", HDR + "P1, a-1 ,V,2026-12-01,5,6\n")
    assert [i.po_id for i in items] == ["P1"] and items[0].risk == "low"


def test_duplicate_schedule_rows_use_earlier_date_and_flag(tmp_path):
    out, items = _run_text(tmp_path, S + "A,2027-03-01\nA,2026-12-20\n", HDR + "P1,A,V,2026-12-01,5,6\n")
    assert items[0].risk == "high"  # judged against the earlier date, 2026-12-20
    assert any(f.topic == "duplicate_schedule_A" and f.needs_human for f in out.findings)


def test_misspelled_column_gives_clear_error(tmp_path):
    with pytest.raises(ValueError, match="order_date"):
        _run_text(tmp_path, S + "A,2027-03-01\n", HDR.replace("order_date", "orderdate") + "P1,A,V,2026-12-01,5,6\n")


def test_quoted_comma_and_short_rows_survive(tmp_path):
    out, items = _run_text(tmp_path, S + "A,2027-03-01\nB,2027-03-01\n",
                           HDR + 'P1,A,"Vendor, Inc",2026-12-01,5,6\nP2,B,V\n')
    assert {i.po_id: i.risk for i in items} == {"P1": "low", "P2": "unknown"}


# ---- realistic Excel / procurement mess ----
@pytest.mark.parametrize("sched_date,order_date", [("01-03-2027", "01-12-2026"), ("01/03/2027", "01/12/2026")])
def test_excel_style_dates_are_flagged_as_data_problem_not_vendor_problem(tmp_path, sched_date, order_date):
    out, items = _run_text(tmp_path, S + f"A,{sched_date}\n", HDR + f"P1,A,V,{order_date},10,12\n")
    f = out.findings[0]
    assert items[0].risk == "unknown" and f.status == "unclear" and f.needs_human
    assert "YYYY-MM-DD" in f.explanation and "vendor" not in items[0].action.lower()


def test_blank_order_date_says_confirm_order_placed(tmp_path):
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", HDR + "P1,A,V,,,\n")
    assert items[0].risk == "unknown" and "placed" in items[0].action


def test_single_lead_time_value_is_used_but_flagged(tmp_path):
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", HDR + "P1,A,V,2026-12-01,,30\n")
    assert items[0].risk == "high"
    assert out.findings[0].needs_human and out.findings[0].confidence < 0.7


def test_lead_time_with_units(tmp_path):
    # 98-105 days = 14-15 weeks: earliest arrival 2027-03-09 is after the 2027-03-01 need-by date.
    out, items = _run_text(tmp_path, S + "A,2027-03-01\nB,2027-03-01\n",
                           HDR + "P1,A,V,2026-12-01,12 weeks,14 wks\nP2,B,V,2026-12-01,98 days,105 days\n")
    assert {i.po_id: i.risk for i in items} == {"P1": "medium", "P2": "high"}


def test_repeated_po_number_is_flagged(tmp_path):
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", HDR + "P1,A,V,2026-12-01,10,12\nP1,A,V,2026-12-01,30,35\n")
    assert any(f.topic == "duplicate_po_P1" and f.needs_human for f in out.findings)


def test_excel_encodings(tmp_path):
    for enc in ("cp1252", "utf-16", "utf-8-sig"):
        s, o = tmp_path / f"s_{enc}.csv", tmp_path / f"o_{enc}.csv"
        s.write_bytes((S + "A,2027-03-01\n").encode(enc))
        o.write_bytes((HDR + "P1,A,Müller GmbH,2026-12-01,10,12\n").encode(enc))
        out = run(Input(schedule_path=str(s), orders_path=str(o), buffer_days=0))
        assert out.result.items[0].vendor_id == "Müller GmbH" and out.result.items[0].risk == "low"


# ---- company-style rules: buffer, delivery status, cancelled POs, not-yet-ordered ----
from datetime import date

TODAY = date(2026, 12, 5)
HDR_R = HDR.strip() + ",received_date,status\n"


def test_default_buffer_marks_tight_arrivals_medium(tmp_path):
    # latest arrival 2027-02-23 is 6 days before need-by 2027-03-01
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", HDR + "P1,A,V,2026-12-01,10,12\n", buffer_days=14)
    assert items[0].risk == "medium" and "within 14 days" in out.findings[0].explanation
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", HDR + "P1,A,V,2026-12-01,10,12\n", buffer_days=0)
    assert items[0].risk == "low"


def test_not_ordered_yet_assumes_order_today_and_says_so(tmp_path):
    # 30-40 weeks from 2026-12-05 lands after a 2027-03-01 need-by: too late before it is even placed
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", HDR + "P1,A,V,,30,40\n", today=TODAY)
    assert items[0].risk == "high" and "assumed to be placed today" in out.findings[0].explanation


def test_delivered_items(tmp_path):
    orders = HDR_R + "P1,A,V,2026-06-01,10,12,2026-08-20,\nP2,B,V,2026-06-01,10,12,2026-10-01,\n"
    out, items = _run_text(tmp_path, S + "A,2026-09-01\nB,2026-09-01\n", orders, today=TODAY)
    by = {i.po_id: i for i in items}
    assert by["P1"].risk == "low" and by["P1"].action == "Delivered on time"
    assert by["P2"].risk == "high" and by["P2"].days_late == 30


def test_overdue_when_received_column_exists_but_item_not_received(tmp_path):
    orders = HDR_R + "P1,A,V,2026-06-01,10,12,,\n"  # expected by 2026-08-24, today is 2026-12-05
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", orders, today=TODAY)
    assert items[0].risk == "high" and items[0].action.startswith("Overdue")


def test_no_received_column_means_no_overdue_guessing(tmp_path):
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", HDR + "P1,A,V,2026-06-01,10,12\n", today=TODAY)
    assert items[0].risk == "low"  # we cannot know it was not delivered, so we do not invent a problem


def test_cancelled_po_is_ignored_and_item_shows_as_unordered(tmp_path):
    orders = HDR_R + "P1,A,V,2026-12-01,10,12,,cancelled\n"
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", orders, today=TODAY)
    assert [(i.po_id, i.risk) for i in items] == [("NONE", "unknown")]


def test_worst_risk_by_item_rolls_up_multiple_pos(tmp_path):
    orders = HDR + "P1,A,V1,2026-12-01,10,12\nP2,A,V2,2026-12-01,30,35\n"
    out, items = _run_text(tmp_path, S + "A,2027-03-01\n", orders)
    assert out.result.worst_risk_by_item == {"A": "high"}
