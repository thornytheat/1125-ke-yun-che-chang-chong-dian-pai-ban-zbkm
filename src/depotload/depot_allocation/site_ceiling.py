"""全场功率上限的整组回放。

本班在峰段分派时会签一个全场（各馈线合计）功率上限。档位越低，削峰越多，
但同一时段并行的车次越多，回归低估越容易被放大，把本来可以交班的车次挤掉。
因此对每个候选档位，按「同一小时完结的留出班次」分组回放：

* 该组留出班次的回归绝对误差合计后计入本班补电缺口；
* 回放后原可交班车次只要少一辆，整组就不通过；
* 通过率达到现行留出覆盖率的最低档即为本班签发档位；
* 不足两组或没有档位通过时保留原排班（不设全场上限）。
"""

from collections import defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_CEILING
from math import fsum, isfinite

from .contracts import ShiftPlan
from .priority import plan_shift

RELEASED = frozenset({"安排充电", "可直接交班"})

# 无配置时的候选档位（kW，全场合计）。升序排列，档位越低削峰越强。
DEFAULT_SITE_TIERS = (60.0, 75.0, 90.0, 105.0, 120.0, 135.0, 150.0, 165.0, 180.0, 200.0)

GROUP_MINUTES = 60


@dataclass(frozen=True, slots=True)
class ReplayGroup:
    hour: int
    trips: tuple[str, ...]
    error_kwh: float
    under_kwh: float

    @property
    def count(self) -> int:
        return len(self.trips)


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    tier_kw: float
    hour: int
    error_kwh: float
    released: int
    lost: tuple[str, ...]
    passed: bool


@dataclass(frozen=True, slots=True)
class SiteCeiling:
    tier_kw: float | None
    coverage: float | None
    groups: tuple[ReplayGroup, ...]
    outcomes: tuple[ReplayOutcome, ...]
    pass_rate: float | None
    reason: str

    @property
    def selected(self) -> bool:
        return self.tier_kw is not None

    def replay_evidence(self) -> list[dict]:
        rows = [{"site_tier_kw": self.tier_kw, "coverage_target": self.coverage,
                 "replay_groups": len(self.groups), "pass_rate": self.pass_rate,
                 "site_decision": self.reason}]
        for group in self.groups:
            rows.append({"replay_hour": group.hour, "held_out_trips": len(group.trips),
                         "replay_error_kwh": group.error_kwh, "under_error_kwh": group.under_kwh})
        for outcome in self.outcomes:
            rows.append({"site_tier_kw": outcome.tier_kw, "replay_hour": outcome.hour,
                         "released": outcome.released, "lost": list(outcome.lost),
                         "replay_pass": outcome.passed})
        return rows


def replay_groups(model, history, available_at: int) -> tuple[ReplayGroup, ...]:
    """按完结小时聚合留出班次；未入账的晚到样本不参与回放。"""
    late = set(history.not_booked)
    buckets = defaultdict(list)
    for row in history.held_out:
        if row.trip in late or row.booked > available_at or row.completed > available_at:
            continue
        buckets[row.completed // GROUP_MINUTES * GROUP_MINUTES].append(row)
    result = []
    for hour in sorted(buckets):
        rows = buckets[hour]
        signed = [row.response - model.predict_center(row.features) for row in rows]
        result.append(ReplayGroup(hour, tuple(sorted(row.trip for row in rows)),
                                  round(fsum(abs(value) for value in signed), 6),
                                  round(fsum(value for value in signed if value > 0), 6)))
    return tuple(result)


def broaden(requests, extra_kwh: float):
    """把整组回归误差按现有缺口比例摊入本班补电需求。"""
    total = fsum(row.needed for row in requests if row.needed > 0)
    if not isfinite(extra_kwh) or extra_kwh <= 0 or total <= 0:
        return list(requests)
    share = extra_kwh / total
    return [replace(row, needed=row.needed * (1 + share)) if row.needed > 0 else row
            for row in requests]


def released_trips(plan: ShiftPlan) -> set[str]:
    return {row.duty for row in plan.orders if row.state in RELEASED}


def replay_tier(requests, feed_kw, quota, baseline_released, groups, tier_kw,
                per_plug_kw: float = 150) -> tuple[ReplayOutcome, ...]:
    """对一个档位逐组回放，任何原可交班车次丢失即整组失败。"""
    outcomes = []
    for group in groups:
        replay = plan_shift(broaden(requests, group.error_kwh), feed_kw, quota,
                            per_plug_kw, site_kw=tier_kw)
        lost = tuple(sorted(baseline_released - released_trips(replay)))
        outcomes.append(ReplayOutcome(tier_kw, group.hour, group.error_kwh,
                                      len(released_trips(replay)), lost, not lost))
    return tuple(outcomes)


def choose_site_ceiling(requests, feed_kw, quota, baseline: ShiftPlan,
                        groups: tuple[ReplayGroup, ...], coverage: float | None,
                        tiers=DEFAULT_SITE_TIERS, per_plug_kw: float = 150) -> SiteCeiling:
    """选择整组通过率达到现行覆盖率的最低档；否则保留原排班。"""
    if coverage is None or not 0 <= coverage <= 1:
        return SiteCeiling(None, coverage, groups, (), None, "缺少留出覆盖率，保留原排班")
    if len(groups) < 2:
        return SiteCeiling(None, coverage, groups, (), None, "留出班次不足两组，保留原排班")
    ladder = sorted({float(tier) for tier in tiers if isfinite(tier) and tier > 0})
    if not ladder:
        return SiteCeiling(None, coverage, groups, (), None, "没有可用档位，保留原排班")
    baseline_released = released_trips(baseline)
    threshold = Decimal(str(coverage))
    seen = []
    for tier in ladder:
        outcomes = replay_tier(requests, feed_kw, quota, baseline_released, groups,
                               tier, per_plug_kw)
        seen.extend(outcomes)
        passed = sum(outcome.passed for outcome in outcomes)
        rate = Decimal(passed) / Decimal(len(outcomes))
        if rate >= threshold:
            return SiteCeiling(tier, coverage, groups, tuple(seen), round(float(rate), 5),
                               f"档位 {tier:g} kW 整组回放通过率达标，签发全场上限")
    return SiteCeiling(None, coverage, groups, tuple(seen), None,
                       "没有档位能整组通过回放，保留原排班")


def site_demand(cells) -> dict[int, Decimal]:
    """同一时段各馈线合计功率，按分钟聚合，保留分到分的精确值。"""
    load = defaultdict(Decimal)
    for row in cells:
        load[row.start] += row.raw_grid_kw
    return dict(load)


def ceiling_kw(limit_kw: float) -> Decimal:
    return Decimal(str(limit_kw))


def compared_peak(demand: Decimal) -> Decimal:
    # 向上取到 1e-6 kW：舍入误差只能让上限更严，绝不会把超限算成合格。
    return demand.quantize(Decimal("0.000001"), rounding=ROUND_CEILING)


def site_report(cells, minutes, limit_kw: float | None = None) -> list[dict]:
    load = site_demand(cells)
    cap = None if limit_kw is None else ceiling_kw(limit_kw)
    report = []
    for minute in sorted(set(minutes)):
        peak = compared_peak(load.get(minute, Decimal(0)))
        report.append({"minute": minute, "site_peak_kw": float(peak),
                       "site_limit_kw": None if cap is None else float(cap),
                       "over_limit": bool(cap is not None and peak > cap)})
    return report
