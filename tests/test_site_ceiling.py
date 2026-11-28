from decimal import Decimal
from types import SimpleNamespace

import pytest

from depotload.depot_allocation.contracts import Allocation, Order, ShiftPlan
from depotload.depot_allocation.priority import plan_shift
from depotload.depot_allocation.site_ceiling import (
    ReplayGroup, broaden, choose_site_ceiling, replay_groups, released_trips, site_report,
)
from depotload.dispatch_recheck.contracts import GateIssue
from depotload.dispatch_recheck.reconciliation import audit_plan
from depotload.plug_windows.contracts import Interval, Opportunity, Plug
from depotload.traction_history.contracts import TractionLog


def request(duty="R1", coach="B1", needed=10, window=(0, 15), feed="E", kw=60,
            accessible=False, manual=False, departure=90):
    choices = tuple(Opportunity(Interval(start, start + 15), Plug(name, feed, kw, True), kw)
                    for start in window for name in ("A", "B"))
    from depotload.depot_allocation.contracts import ChargeRequest
    return ChargeRequest(duty, coach, departure, needed, accessible, manual, choices)


def log(trip, completed, actual, booked=None, distance=40):
    return TractionLog(trip, 0, completed, booked if booked is not None else completed,
                       distance, 100, 8, 60, actual + 5, 5)


class FixedModel:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict_center(self, features):
        return self.prediction


def group_of(hour, trips, error):
    return ReplayGroup(hour, tuple(trips), error, error)


def test_site_cap_limits_all_feeders_in_the_same_slot():
    rows = [request("R1", "B1", feed="E", kw=120, departure=80),
            request("R2", "B2", feed="F", kw=120, departure=90)]
    feeds = {("E", 0): 120, ("F", 0): 120}
    unbounded = plan_shift(rows, feeds, 3)
    assert released_trips(unbounded) == {"R1", "R2"}
    capped = plan_shift(rows, feeds, 3, site_kw=60)
    # 60 kW × 15 min = 15 kWh 全场合计；先到的 R1 吃掉 10 kWh，R2 只余 5 kWh。
    assert released_trips(capped) == {"R1"}
    assert capped.site_limit == Decimal("60.0")


def test_feed_limits_alone_would_have_allowed_both():
    rows = [request("R1", "B1", feed="E", kw=120, departure=80),
            request("R2", "B2", feed="F", kw=120, departure=90)]
    feeds = {("E", 0): 120, ("F", 0): 120}
    capped = plan_shift(rows, feeds, 3, site_kw=60.0)
    # 两条馈线各自仍在 120 kW 之内，但全场合计不得超过签发档位。
    peak = {}
    for cell in capped.cells:
        peak[cell.start] = peak.get(cell.start, Decimal(0)) + cell.raw_grid_kw
    assert all(value <= Decimal("60.0") for value in peak.values())


def test_invalid_site_ceiling_rejected():
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="全场"):
            plan_shift([request()], {("E", 0): 60}, 1, site_kw=bad)


def test_replay_groups_use_completion_hour_and_skip_late_booking():
    model = FixedModel(50.0)
    held = [log("A", 60, 52), log("B", 75, 51), log("C", 130, 70), log("LATE", 140, 99, booked=200)]
    history = SimpleNamespace(held_out=tuple(held), not_booked=("LATE",))
    groups = replay_groups(model, history, 150)
    assert [group.hour for group in groups] == [60, 120]
    first = groups[0]
    assert set(first.trips) == {"A", "B"}
    assert first.error_kwh == pytest.approx(3.0)
    assert groups[1].trips == ("C",)


def test_broaden_only_touches_positive_deficits():
    rows = [request("R1", "B1", needed=10), request("R2", "B2", needed=0)]
    widened = broaden(rows, 5)
    assert widened[0].needed == pytest.approx(15.0)
    assert widened[1].needed == 0
    assert broaden(rows, 0) == list(rows)


def test_lowest_tier_that_keeps_every_releasable_trip():
    rows = [request("R1", "B1", needed=10, feed="E", kw=120, departure=80),
            request("R2", "B2", needed=10, feed="F", kw=120, departure=90)]
    feeds = {("E", 0): 120, ("F", 0): 120}
    baseline = plan_shift(rows, feeds, 3)
    groups = (group_of(60, ("A",), 0.0), group_of(120, ("B",), 0.0))
    # 一格 15 分钟，两车合计 20 kWh。60 kW 只有 15 kWh，挤掉 R2；90 kW 有 22.5 kWh 才够。
    picked = choose_site_ceiling(rows, feeds, 3, baseline, groups, coverage=0.9,
                                 tiers=(45, 60, 90, 120))
    assert picked.tier_kw == 90
    assert picked.pass_rate == 1.0
    assert all(outcome.passed for outcome in picked.outcomes if outcome.tier_kw == 90)


def test_group_fails_when_even_one_trip_is_squeezed_out():
    rows = [request("R1", "B1", needed=10, feed="E", kw=120, departure=80),
            request("R2", "B2", needed=10, feed="F", kw=120, departure=90)]
    feeds = {("E", 0): 120, ("F", 0): 120}
    baseline = plan_shift(rows, feeds, 3)
    # 本组把整个缺口抬到 30 kWh，低档位下 R2 必然被挤掉。
    groups = (group_of(60, ("A", "B"), 30.0), group_of(120, ("C",), 0.0))
    picked = choose_site_ceiling(rows, feeds, 3, baseline, groups, coverage=0.9,
                                 tiers=(60, 120))
    assert picked.tier_kw is None
    assert "保留原排班" in picked.reason
    assert any(not outcome.passed and outcome.lost == ("R2",) for outcome in picked.outcomes)


def test_fewer_than_two_groups_keeps_original_schedule():
    rows = [request()]
    feeds = {("E", 0): 60}
    baseline = plan_shift(rows, feeds, 1)
    picked = choose_site_ceiling(rows, feeds, 1, baseline, (group_of(60, ("A",), 1.0),),
                                 coverage=0.9, tiers=(45, 60))
    assert picked.tier_kw is None
    assert "两组" in picked.reason


def test_missing_coverage_keeps_original_schedule():
    baseline = plan_shift([request()], {("E", 0): 60}, 1)
    picked = choose_site_ceiling([request()], {("E", 0): 60}, 1, baseline,
                                 (group_of(60, ("A",), 1.0), group_of(120, ("B",), 1.0)),
                                 coverage=None, tiers=(45, 60))
    assert picked.tier_kw is None


def test_pass_rate_below_coverage_does_not_qualify():
    rows = [request("R1", "B1", needed=10, feed="E", kw=120, departure=80),
            request("R2", "B2", needed=10, feed="F", kw=120, departure=90)]
    feeds = {("E", 0): 120, ("F", 0): 120}
    baseline = plan_shift(rows, feeds, 3)
    # 只有一个组在低档位下安然，通过率 0.5 低于覆盖率 0.9。
    groups = (group_of(60, ("A",), 0.0), group_of(120, ("B",), 30.0))
    picked = choose_site_ceiling(rows, feeds, 3, baseline, groups, coverage=0.9,
                                 tiers=(60,))
    assert picked.tier_kw is None
    assert picked.pass_rate is None


def test_site_overload_is_not_hidden_by_rounding():
    def plan(kwh):
        cell = Allocation("D", "B", "G", "F", 0, 15, Decimal(kwh))
        order = Order("D", "安排充电", Decimal(kwh), Decimal(kwh), ())
        return ShiftPlan((order,), (cell,), Decimal(kwh), Decimal("60.0"))

    # 14.999999 kWh × 4 = 59.999996 kW < 60 kW，合格。
    ok = audit_plan(plan("14.999999"), {"D": 90}, {("F", 0): 100}, 0, "d")
    assert GateIssue.SITE_OVERLOAD not in {issue.name for issue in ok.issues}
    # 15.000001 kWh × 4 = 60.000004 kW 只超出一点点，也不能算合格。
    bad = audit_plan(plan("15.000001"), {"D": 90}, {("F", 0): 100}, 0, "d")
    assert GateIssue.SITE_OVERLOAD in {issue.name for issue in bad.issues}


def test_site_report_marks_over_limit_slots():
    cell = Allocation("D", "B", "G", "F", 0, 15, Decimal("20"))
    rows = site_report((cell,), {0}, 60.0)
    assert rows[0]["site_peak_kw"] == pytest.approx(80.0)
    assert rows[0]["over_limit"] is True
    relaxed = site_report((cell,), {0}, None)
    assert relaxed[0]["over_limit"] is False


def test_site_ceiling_is_part_of_the_handover_signature():
    from dataclasses import replace
    from depotload.dispatch_recheck.reconciliation import audit_plan
    base = ShiftPlan((Order("D", "安排充电", Decimal(5), Decimal(5), ()),),
                     (Allocation("D", "B", "G", "F", 30, 45, Decimal(5)),), Decimal(5))
    plain = audit_plan(base, {"D": 50}, {("F", 30): 20}, 5, "d")
    capped = audit_plan(replace(base, site_limit=Decimal("20")), {"D": 50}, {("F", 30): 20}, 5, "d")
    assert plain.ready and capped.ready
    # 签发的上限不同，交班指纹必须随之变化，旧证据不可复用。
    assert plain.fingerprint != capped.fingerprint


def test_pipeline_signs_a_site_ceiling_with_group_replay():
    from depotload.pipeline import run
    batch = run()
    records = batch["stages"][4]["records"]
    decision = next(row for row in records if "site_decision" in row)
    assert decision["replay_groups"] >= 2
    assert decision["site_tier_kw"] is not None
    assert decision["pass_rate"] >= decision["coverage_target"]
    assert not any(row.get("over_limit") for row in records if "site_peak_kw" in row)
    assert batch["stages"][5]["records"][0]["ready"]
