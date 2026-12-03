from dataclasses import dataclass
from datetime import date, datetime
from fractions import Fraction
from math import inf
from typing import NamedTuple

import numpy as np

from .splits import DAY, dates, midnight

ALLOW, BLOCK, ESCALATE = 0, 1, 2


def rng_for(*entropy):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def capacities(beta, weekly_rate):
    cap = int(Fraction(str(beta)) * weekly_rate)
    audit = min(cap, max(4, cap // 4))
    return cap, audit, cap - audit


def water_fill(populations, proxies, budget):
    n = tuple(map(int, populations))
    floors = [min(2, value) for value in n]
    effective = min(budget, sum(n))
    order = sorted(range(2), key=lambda a: (-n[a], a))
    if budget >= sum(floors):
        assigned = floors
    else:
        priority = [a for a in order if n[a] > 0][:effective]
        assigned = [int(a in priority) for a in range(2)]
    weights = np.asarray(n) * proxies
    while (left := effective - sum(assigned)) > 0:
        active = [a for a in order if assigned[a] < n[a]]
        weight = weights[active]
        if not weight.sum():
            weight = np.ones(len(active))
        shares = left * weight / weight.sum()
        whole = [int(s) for s in shares]
        for a, value in zip(active, whole):
            assigned[a] += min(value, n[a] - assigned[a])
        left = effective - sum(assigned)
        for i in sorted(range(len(active)), key=lambda i: -(shares[i] - whole[i])):
            a = active[i]
            if left and assigned[a] < n[a]:
                assigned[a] += 1
                left -= 1
    return tuple(assigned)


def sample_indices(population, size, rng):
    return rng.permutation(population)[:size] if size else np.empty(0, dtype=np.int64)


def srswor(ranks, size, seed, dataset_id, phase_id, bin_idx, action_id):
    ordered = np.sort(np.asarray(ranks, dtype=np.int64))
    if not size:
        return ordered[:0]
    rng = rng_for(seed, dataset_id, phase_id, bin_idx, action_id)
    return ordered[sample_indices(len(ordered), size, rng)]


def allocate_audits(strata, scores, budget, seed, dataset_id, phase, bin_idx):
    populations = tuple(map(len, strata))
    proxies = [
        np.sqrt(np.mean(scores[ids] * (1 - scores[ids]))) if len(ids) else 0.0
        for ids in strata
    ]
    sizes = water_fill(populations, proxies, budget)
    phase_id = {"cal": 0, "blind": 1}[phase]
    return tuple(
        srswor(ids, n, seed, dataset_id, phase_id, bin_idx, a)
        for a, (ids, n) in enumerate(zip(strata, sizes))
    )


def daily_quota(weekly, day):
    return weekly // 7 + int(day <= weekly % 7)


def rank_hurdle(quota, closed_archive):
    if quota == 0:
        return inf
    count = sum(map(len, closed_archive.values()))
    keep = quota * len(closed_archive)
    if count == 0 or keep >= count:
        return -inf
    rank = count - keep - 1
    return float(
        np.partition(np.concatenate(list(closed_archive.values())), rank)[rank]
    )


def candidate_actions(prob, thresholds):
    low, high = thresholds
    return np.where(prob >= high, BLOCK, np.where(prob <= low, ALLOW, ESCALATE))


@dataclass(frozen=True)
class Decision:
    final: int
    remaining: int
    quota_overflow_flag: bool = False
    hurdle_rejected_flag: bool = False


def decide_slice(prob, candidate, priority, quota, hurdle, infeasible=False):
    fallback = np.where(prob >= 1 / 6, BLOCK, ALLOW)
    if infeasible:
        return (
            fallback,
            np.zeros(len(prob), dtype=bool),
            np.zeros(len(prob), dtype=bool),
        )
    candidates = candidate == ESCALATE
    below = priority < hurdle
    accepted = np.flatnonzero(candidates & ~below)[:quota]
    used = np.zeros(len(prob), dtype=np.int8)
    used[accepted] = 1
    overflow = candidates & (np.cumsum(used) - used >= quota)
    final = np.where(candidates, fallback, candidate)
    final[accepted] = ESCALATE
    return final, overflow, candidates & below


def decide(prob, candidate, priority, remaining, hurdle, infeasible=False):
    final, overflow, rejected = decide_slice(
        np.asarray([prob]),
        np.asarray([candidate]),
        np.asarray([priority]),
        remaining,
        hurdle,
        infeasible,
    )
    return Decision(
        int(final[0]),
        remaining - int(final[0] == ESCALATE),
        bool(overflow[0]),
        bool(rejected[0]),
    )


class EventKey(NamedTuple):
    physical: datetime
    sub_order: int
    rank: int
    stage: int = 0


@dataclass(frozen=True)
class Close:
    key: EventKey
    role: str
    case: str


@dataclass(frozen=True)
class DaySlice:
    phase: str
    day: date
    bin_idx: int
    weekday: int
    ranks: range
    close: Close | None
    case: str


def phase_slices(stream, phase):
    idx = ("val", "cal", "blind").index(phase)
    phase_ranks = stream.ranks(phase)
    first, last = stream.phase_days(phase)
    cut = phase_ranks.stop
    same_date_exit = (
        phase != "blind"
        and stream.ember_start is None
        and stream.timestamps[cut].date() == last
    )
    same_date_entry = (
        phase != "val"
        and stream.ember_start is None
        and stream.timestamps[phase_ranks.start - 1].date() == first
    )
    rank = phase_ranks.start
    for offset, day in enumerate(dates(first, last + DAY)):
        start = rank
        while rank < cut and stream.timestamps[rank].date() == day:
            rank += 1
        bin_idx, day_in_bin = divmod(offset, 7)
        closing = None
        if day == last:
            role = ("val_to_cal", "cal_to_blind", "blind_bin_close")[idx]
            if same_date_exit or (phase == "blind" and stream.ember_start is None):
                key = EventKey(stream.timestamps[cut - 1], 2 * idx + 5, cut)
                closing = Close(key, role, "T2")
            else:
                closing = Close(EventKey(midnight(day + DAY), 0, 0), role, "T1")
        elif phase == "val" or day_in_bin == 6:
            role = {
                "val": "val_date_close",
                "cal": "cal_bin_close",
                "blind": "blind_bin_close",
            }[phase]
            closing = Close(EventKey(midnight(day + DAY), 0, 0), role, "T1")
        yield DaySlice(
            phase,
            day,
            bin_idx + 1,
            day_in_bin + 1,
            range(start, rank),
            closing,
            "T2" if offset == 0 and same_date_entry else "T1",
        )


def dispatch_close(close, draw_and_admit, settle_due, update):
    if close.role in ("val_date_close", "val_to_cal"):
        return update(close, None)
    if close.role not in ("cal_bin_close", "cal_to_blind", "blind_bin_close"):
        raise ValueError(f"Unknown close role: {close.role}")
    admitted = draw_and_admit(close)
    settlement = settle_due(close)
    return update(close, (admitted, settlement))
