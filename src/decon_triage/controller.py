import heapq
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from math import ceil, floor, inf, sqrt

import numpy as np

from .allocator import (
    ESCALATE,
    EventKey,
    allocate_audits,
    candidate_actions,
    capacities,
    daily_quota,
    decide_slice,
    dispatch_close,
    phase_slices,
    rank_hurdle,
    rng_for,
)
from .auditor import clip
from .config import (
    ABLATIONS,
    ALPHA_0,
    ALPHA_1,
    DECON,
    FIFO,
    GAMMA_K,
    K_INFEAS,
    RETRAIN,
    SIGMA_DRIFT,
    W_CTRL,
    XI_SAFE,
    T_study,
)
from .models import (
    fit_base_predictor,
    fit_platt,
    lambda_cal_selection_rule,
    prepare_model,
    raw_prob,
    uncertainty,
    validation_handoff,
)
from .splits import DATASET_IDS, DAY, dates

ALPHA = ALPHA_0, ALPHA_1
ORACLE = "ExAUL-Adapt-Oracle", "tau-DACI-Full"
CA = "CA-OCRC-StrongAdapt-DR", "CA-OCRC-StrongAdapt-HT/IPW"
UNC = "OCPQ-Adapt", "Aurora-PE", RETRAIN, "C-GUARD-Style"
STATIC = "Static-Cal-EMBER (2611.24474)"
MADCAT = "MADCAT-Causal-PE"
EXAUL = "ExAUL-Adapt-Visible", ORACLE[0]
DACI = "tau-DACI-Adapt", ORACLE[1]
CONTROLLED = (DECON, *ABLATIONS)


@dataclass(frozen=True)
class ControllerState:
    thresholds: tuple
    risk_streak: int = 0
    support_streak: int = 0

    @property
    def risk_infeasible_flag(self):
        return self.risk_streak >= K_INFEAS

    @property
    def supp_infeasible_flag(self):
        return self.support_streak >= K_INFEAS

    @property
    def ctrl_infeasible_flag(self):
        return self.risk_infeasible_flag or self.supp_infeasible_flag

    def step(self, support, counts, total, risk):
        if not total:
            return self
        shares = tuple(n / total for n in counts)
        moments = tuple(p * (r - float(a)) for p, r, a in zip(shares, risk, ALPHA))
        shift = tuple(g + p * float(XI_SAFE) for g, p in zip(moments, shares))
        u, v = self.thresholds
        return ControllerState(
            support.project((u - GAMMA_K * shift[0], v + GAMMA_K * shift[1])),
            self.risk_streak + 1 if max(moments) > 0 else 0,
            self.support_streak + 1 if min(shares) < 0.05 else 0,
        )


def tau_daci_update(thresholds, support, current, pooled):
    proposed = list(thresholds)
    for a in (0, 1):
        errors = current[a] if len(current[a]) else pooled[a]
        if len(errors):
            proposed[a] -= (
                (1 - 2 * a) * GAMMA_K * (float(np.mean(errors)) - float(ALPHA[a]))
            )
    return support.project(proposed)


def exaul_update(thresholds, support, p, y):
    if not len(p):
        return thresholds
    order = np.argsort(p, kind="stable")
    p, y = p[order], y[order]
    cumulative = np.r_[0, np.cumsum(y, dtype=np.int64)]
    candidates = [
        np.unique(np.r_[p[(p >= lower) & (p <= upper)], lower, upper])
        for lower, upper in (support.low, support.high)
    ]
    left = np.searchsorted(p, candidates[1], side="left")
    n = len(p) - left
    fp = n - (cumulative[-1] - cumulative[left])
    valid = candidates[1][(n > 0) & (fp * ALPHA_1.denominator <= n * ALPHA_1.numerator)]
    v = valid[0] if len(valid) else support.high[1]
    n = np.minimum(
        np.searchsorted(p, candidates[0], side="right"),
        np.searchsorted(p, v, side="left"),
    )
    valid = candidates[0][
        (n > 0) & (cumulative[n] * ALPHA_0.denominator <= n * ALPHA_0.numerator)
    ]
    u = valid[-1] if len(valid) else support.low[0]
    return support.project((u, v))


@dataclass(frozen=True)
class Ticket:
    admitted: EventKey
    terminal: datetime
    failed: bool
    label: int
    pending_at_admission: int


class Ledger:
    def __init__(self):
        self.operational = {}
        self.shadow = {}
        self._pending = []
        self._latest_operational_key = None
        self._unsettled = []
        self.completed = {}
        self.failed = set()

    def pending_snapshot(self, key):
        if (
            self._latest_operational_key is not None
            and self._latest_operational_key >= key
        ):
            return sum(
                t.admitted < key and t.terminal > key.physical
                for t in self.operational.values()
            )
        while self._pending and self._pending[0][0] <= key.physical:
            heapq.heappop(self._pending)
        return len(self._pending)

    def admit(self, rank, ticket, *, shadow=False):
        if rank in self.operational or rank in self.shadow:
            raise ValueError(f"Duplicate admission for rank {rank}")
        table = self.shadow if shadow else self.operational
        table[rank] = ticket
        heapq.heappush(self._unsettled, (ticket.terminal, rank, ticket))
        if not shadow:
            self._latest_operational_key = ticket.admitted
            heapq.heappush(self._pending, (ticket.terminal, rank))

    def settle(self, key):
        completed, failed = {}, set()
        while self._unsettled and self._unsettled[0][0] <= key.physical:
            _, rank, ticket = heapq.heappop(self._unsettled)
            if ticket.failed:
                failed.add(rank)
            else:
                completed[rank] = ticket.label
        self.completed.update(completed)
        self.failed.update(failed)
        return completed, failed

    def snapshot(self, key, ranks, *, oracle=False):
        completed, failed, pending = {}, set(), set()
        for r in ranks:
            ticket = self.operational.get(r)
            if oracle and ticket is None:
                ticket = self.shadow.get(r)
            if ticket is None or ticket.admitted > key:
                continue
            if ticket.terminal > key.physical or (
                key.stage == 1 and ticket.admitted == key
            ):
                pending.add(r)
            elif ticket.failed:
                failed.add(r)
            else:
                completed[r] = ticket.label
        return completed, failed, pending

    def O_oracle(self, key, ranks):
        return self.snapshot(key, ranks, oracle=True)[0]

    def admin_right_censored(self, cutoff):
        return frozenset(
            r
            for table in (self.operational, self.shadow)
            for r, ticket in table.items()
            if ticket.terminal > cutoff
        )


@dataclass(frozen=True)
class Stress:
    regime: str
    delta_ctrl: float
    seed: int
    dataset_id: int

    @property
    def eta(self):
        return (
            float(self.regime.rsplit("_", 1)[-1])
            if self.regime.startswith("track")
            else 0.0
        )

    @property
    def stride(self):
        return int(1 / self.eta) if self.regime.startswith("track1_") else 0

    @property
    def branches(self):
        if self.stride:
            return ("5a",)
        return ("5b", "5c") if self.eta else ("clean",)

    def label(self, rank, index, y):
        if self.stride:
            return y ^ int(index % self.stride == 0)
        if self.eta:
            draw = rng_for(
                self.seed, self.dataset_id, 77, 5, round(self.eta * 10000), rank
            )
            return y ^ int(draw.random() < self.eta)
        return y

    def terminal(self, rank, y, high_drift, pending, cap):
        regime = self.regime
        delay, failed = self.delta_ctrl, False
        if regime == "heavy_tailed_pareto_delay":
            u = rng_for(self.seed, self.dataset_id, 77, 1, rank).random()
            delay = min(365.0, 3.0 * ((1 - u) ** -0.5 - 1))
        elif regime == "class_dependent_delay":
            delay = 21.0 if y else 2.0
        elif regime == "queue_congestion_delay":
            delay = 1.0 + 14.0 * min(1.0, pending / max(1, cap))
        elif regime == "informative_dropout_pi_comp_x_y":
            u = rng_for(self.seed, self.dataset_id, 77, 4, rank).random()
            delay = 7.0
            failed = u >= (0.9 if not y else 0.5 if high_drift else 0.75)
        return timedelta(days=delay), failed


@dataclass(frozen=True)
class SliceLog:
    slice: object
    quota: int
    hurdle: float


@dataclass(frozen=True)
class Week:
    phase: str
    index: int
    close: EventKey
    start: int
    stop: int
    strata: tuple
    draws: tuple
    state: ControllerState
    slices: tuple
    budget: tuple
    batch_pending_snapshot: int

    @property
    def ranks(self):
        return range(self.start, self.stop)


@dataclass
class Run:
    exec_id: tuple
    arm: str
    seed: int
    stream: object
    frozen: object
    validation: object
    stress: Stress
    ledger: Ledger
    weeks: list
    probabilities: np.ndarray
    priority: np.ndarray
    candidate: np.ndarray
    actions: np.ndarray
    quota_overflow: np.ndarray
    hurdle_rejected: np.ndarray
    R_cal: tuple
    rho: float
    T_study: datetime
    roles: list
    backends: set

    @property
    def blind(self):
        return tuple(w for w in self.weeks if w.phase == "blind")

    def observed(self, week, cutoff):
        return self.ledger.snapshot(cutoff, week.ranks)[0]

    def replay(self, week, thresholds):
        result = np.empty(week.stop - week.start, dtype=np.int8)
        for log in week.slices:
            ids = slice(log.slice.ranks.start, log.slice.ranks.stop)
            probs = self.probabilities[ids]
            candidates = candidate_actions(probs, thresholds)
            final, _, _ = decide_slice(
                probs,
                candidates,
                self.priority[ids],
                log.quota,
                log.hurdle,
                week.state.ctrl_infeasible_flag,
            )
            result[ids.start - week.start : ids.stop - week.start] = final
        return result


def _pool(estimates, default):
    count = sum(n for n, _ in estimates)
    return sum(n * r for n, r in estimates) / count if count else default


def _completed_risk(weeks, a, p, observed, *, ipw=False):
    estimates = []
    m = p if a == 0 else 1 - p
    for w in weeks:
        ids = [int(i) for i in w.draws[a] if i in observed]
        if ids:
            err = np.array([observed[i] != a for i in ids])
            if ipw:
                value = err.mean()
            else:
                value = m[w.strata[a]].mean() + np.mean(err - m[ids])
            estimates.append((len(w.strata[a]), float(value)))
    return estimates


def _controller_risk(weeks, a, p, ledger, now, anchor, drift, delta, arm):
    m = p if a == 0 else 1 - p
    if arm == ABLATIONS[1]:
        return clip(_pool(_completed_risk(weeks, a, p, ledger.completed), anchor))
    if arm == ABLATIONS[2]:
        estimates = []
        for w in weeks:
            if len(w.draws[a]):
                ids = w.draws[a]
                errors = [
                    int(ledger.completed[int(i)] != a) if i in ledger.completed else 1
                    for i in ids
                ]
                estimates.append(
                    (len(w.strata[a]), m[w.strata[a]].mean() + np.mean(errors - m[ids]))
                )
        return clip(
            _pool(estimates, 1.0 if any(len(w.strata[a]) for w in weeks) else anchor)
        )

    estimates = []
    matured = 0
    for w in weeks:
        ids = w.draws[a]
        if not len(ids):
            continue
        residual = 0.0
        for i in ids:
            if i in ledger.completed:
                residual += int(ledger.completed[i] != a) - m[i]
                matured += 1
            elif i in ledger.failed:
                residual += 0.50 * (1 - m[i])
            else:
                age = (now - ledger.operational[i].admitted.physical) / DAY
                residual += 0.15 * min(
                    1 - m[i], SIGMA_DRIFT * age * drift[i] / (delta + 1)
                )
        estimates.append(
            (len(w.strata[a]), m[w.strata[a]].mean() + residual / len(ids))
        )
    rho_mat = matured / (matured + 20)
    return (1 - rho_mat) * anchor + rho_mat * _pool(estimates, anchor)


def _errors(ids, observed, action):
    return tuple(int(observed[i] != action) for i in ids if i in observed)


class _Simulator:
    def __init__(self, key, seed, arm, stream, frozen, validation, smoke):
        self.key, self.seed, self.arm = key, seed, arm
        self.stream, self.frozen, self.val, self.smoke = (
            stream,
            frozen,
            validation,
            smoke,
        )
        self.stress = Stress(
            key.stress_regime, key.delta_ctrl, seed, DATASET_IDS[key.dataset]
        )
        self.ledger = Ledger()
        self.oracle = arm in ORACLE
        self.omega = validation.omega_drift
        self.unc = arm in UNC
        self.hurdled = self.unc or arm in (*CONTROLLED[:-1], MADCAT)
        self.closed = dict(
            validation.closed_archive_unc if self.unc else validation.closed_archive
        )
        self.open = {
            day: list(values)
            for day, values in (
                validation.open_date_buffer_unc
                if self.unc
                else validation.open_date_buffer
            ).items()
        }
        self.cal = frozen.calibrator
        self.predictor = frozen.predictor
        self.backends = {self.predictor.backend}
        self.state = ControllerState(frozen.thresholds)
        self.p = np.full(len(stream.y), np.nan)
        self.priority = np.full_like(self.p, np.nan)
        self.drift = np.r_[np.zeros(stream.cuts[1]), frozen.drift]
        self.actions = np.full(len(self.p), -1, dtype=np.int8)
        self.candidate = self.actions.copy()
        self.overflow = np.zeros(len(self.p), dtype=bool)
        self.rejected = self.overflow.copy()
        self.weeks, self.roles = [], []
        self.R_cal = (1.0, 1.0)
        self.budget = self._budget(validation.cal_budget)
        self.rho = 0.0
        self.last_day = max(self.open)
        self.run_start = stream.cuts[2]

    def _budget(self, matched):
        cap, aud, tri = matched
        if self.arm in (*UNC, STATIC):
            return cap, 0, cap
        return cap, 0 if self.oracle or self.arm == ABLATIONS[0] else aud, tri

    def _admit(self, rank, index, key, pending, *, shadow=False):
        y = int(self.stream.y[rank])
        delay, failed = self.stress.terminal(
            rank,
            y,
            self.drift[rank] >= self.frozen.tau_drift_val,
            pending,
            self.budget[0],
        )
        ticket = Ticket(
            key,
            key.physical + delay,
            failed,
            self.stress.label(rank, index, y),
            pending,
        )
        self.ledger.admit(rank, ticket, shadow=shadow)

    def _draw(self, close, sl, logs):
        start, stop = self.run_start, sl.ranks.stop
        ranks = np.arange(start, stop)
        strata = tuple(ranks[self.actions[ranks] == a] for a in (0, 1))
        draws = allocate_audits(
            strata,
            self.p,
            self.budget[1],
            self.seed,
            self.stress.dataset_id,
            sl.phase,
            sl.bin_idx,
        )
        snapshot = self.ledger.pending_snapshot(close.key)
        key = close.key._replace(stage=1)
        for group in draws:
            for r in group:
                self._admit(int(r), int(r) - start + 1, key, snapshot)
        if self.oracle and sl.phase == "blind":
            for group in strata:
                for r in group:
                    self._admit(int(r), int(r) - start + 1, key, snapshot, shadow=True)
        self.weeks.append(
            Week(
                sl.phase,
                sl.bin_idx,
                close.key,
                start,
                stop,
                strata,
                draws,
                self.state,
                tuple(logs),
                self.budget,
                snapshot,
            )
        )
        self.run_start = stop
        return draws

    def _launch(self):
        frozen = self.frozen
        observed = self.ledger.completed
        if self.arm == ABLATIONS[0]:
            actions = candidate_actions(frozen.val_probs, frozen.thresholds)
            y = self.stream.y[self.stream.cuts[1] : self.stream.cuts[2]]
            self.R_cal = tuple(
                float(np.mean(y[actions == a] != a)) if np.any(actions == a) else 1.0
                for a in (0, 1)
            )
        else:
            self.R_cal = tuple(
                clip(_pool(_completed_risk(self.weeks, a, self.p, observed), 1.0))
                for a in (0, 1)
            )
        if self.arm == STATIC:
            ids = sorted(observed)
            p = np.r_[frozen.val_probs, self.p[ids]]
            y = np.r_[
                self.stream.y[self.stream.cuts[1] : self.stream.cuts[2]],
                np.array([observed[i] for i in ids], dtype=np.int8),
            ]
            self.state = ControllerState(lambda_cal_selection_rule(p, y, frozen.grid))
        rate = self.stream.weekly_rate("cal")
        self.rho = max(1.0, sqrt(rate))
        matched = capacities(self.key.beta, rate)
        if not self.smoke and min(self.val.cal_budget[0], matched[0]) < 4:
            raise ValueError("ineligible_low_volume")
        self.budget = self._budget(matched)

    def _refit(self, ids, labels):
        start, stop = self.stream.cuts[1:3]
        x, y = self.stream.x, self.stream.y
        val_x, val_y = x[start:stop], y[start:stop]
        if self.arm == RETRAIN:
            self.predictor = fit_base_predictor(
                np.concatenate((x[:start], x[ids])),
                np.r_[y[:start], labels],
                self.key.arch,
                self.seed,
                smoke=self.smoke,
            )
            self.backends.add(self.predictor.backend)
        else:
            val_x = np.concatenate((val_x, x[ids]))
            val_y = np.r_[val_y, labels]
        raw = raw_prob(self.predictor, val_x)
        self.cal = fit_platt(raw, val_y)
        return lambda_cal_selection_rule(self.cal.predict(raw), val_y, self.frozen.grid)

    def _blind_update(self, now):
        window = [
            w
            for w in self.weeks
            if w.phase == "blind" and now - W_CTRL * DAY < w.close.physical <= now
        ]
        counts = tuple(sum(len(w.strata[a]) for w in window) for a in (0, 1))
        total = sum(w.stop - w.start for w in window)
        support = self.frozen.support
        observed = self.ledger.completed
        current = self.state.thresholds
        arm = self.arm
        if arm in CONTROLLED:
            risks = tuple(
                _controller_risk(
                    window,
                    a,
                    self.p,
                    self.ledger,
                    now,
                    self.R_cal[a],
                    self.drift,
                    self.key.delta_ctrl,
                    arm,
                )
                for a in (0, 1)
            )
            self.state = self.state.step(support, counts, total, risks)
            return
        if arm in CA:
            new = list(current)
            for a in (0, 1):
                estimate = _completed_risk(
                    window, a, self.p, observed, ipw=arm == CA[1]
                )
                if estimate:
                    new[a] -= (
                        (1 - 2 * a) * GAMMA_K * (_pool(estimate, 0) - float(ALPHA[a]))
                    )
            self.state = ControllerState(support.project(new))
            return
        if arm in DACI:
            newest = window[-1]
            use = (lambda w: w.strata) if self.oracle else (lambda w: w.draws)
            cur = tuple(_errors(use(newest)[a], observed, a) for a in (0, 1))
            pooled = tuple(
                tuple(e for w in window for e in _errors(use(w)[a], observed, a))
                for a in (0, 1)
            )
            self.state = ControllerState(tau_daci_update(current, support, cur, pooled))
            return
        if arm not in (*EXAUL, *UNC):
            return
        ids = sorted(
            i
            for w in window
            for i in w.ranks
            if i in observed and (arm in EXAUL or self.actions[i] == ESCALATE)
        )
        if not ids:
            return
        p = self.p[ids]
        y = np.array([observed[i] for i in ids])
        if arm in EXAUL:
            new = exaul_update(current, support, p, y)
        elif arm == "OCPQ-Adapt":
            idx = ceil(Fraction(197, 200) * (len(ids) + 1))
            q = np.partition(abs(y - p), idx - 1)[idx - 1] if idx <= len(ids) else 1.0
            new = support.project((min(1 - q, 0.5), max(q, 0.5)))
        elif arm == "C-GUARD-Style":
            pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
            a, b = floor(ALPHA_0 * (len(pos) + 1)), ceil((1 - ALPHA_1) * (len(neg) + 1))
            u = (pos[a - 1] if a else support.low[0]) if len(pos) else current[0]
            v = (
                (neg[b - 1] if b <= len(neg) else support.high[1])
                if len(neg)
                else current[1]
            )
            new = support.project((u, v))
        elif arm == RETRAIN or (len(ids) >= 10 and len(set(y)) == 2):
            if arm == RETRAIN and self.run_start >= self.stream.cuts[4]:
                return
            new = self._refit(ids, y)
        else:
            return
        self.state = ControllerState(new)

    def _update(self, close, result):
        self.roles.append((close, result))
        if close.role == "cal_to_blind":
            self._launch()
        elif close.role == "blind_bin_close":
            self._blind_update(close.key.physical)

    def _arrival_slice(self, sl, phase):
        ranks = sl.ranks
        idx = slice(ranks.start, ranks.stop)
        if self.cal is self.frozen.calibrator:
            base = self.stream.cuts[1]
            self.p[idx] = self.frozen.probs[ranks.start - base : ranks.stop - base]
        elif ranks:
            self.p[idx] = self.cal.predict(raw_prob(self.predictor, self.stream.x[idx]))
        p = self.p[idx]
        omega = self.omega if self.hurdled and not self.unc else 0.0
        priority = uncertainty(p) + omega * self.drift[idx]
        self.priority[idx] = priority
        candidate = candidate_actions(p, self.state.thresholds)
        self.candidate[idx] = candidate
        quota = daily_quota(self.budget[2], sl.weekday)
        hurdle = rank_hurdle(quota, self.closed) if self.hurdled else -inf
        final, overflow, rejected = decide_slice(
            p,
            candidate,
            priority,
            quota,
            hurdle,
            self.state.ctrl_infeasible_flag,
        )
        self.actions[idx], self.overflow[idx], self.rejected[idx] = (
            final,
            overflow,
            rejected,
        )
        for offset in np.flatnonzero(final == ESCALATE):
            r = ranks.start + int(offset)
            key = EventKey(self.stream.timestamps[r], 6 if phase == "cal" else 8, r)
            pending = self.ledger.pending_snapshot(key)
            self._admit(r, r - self.run_start + 1, key, pending)
        self.open.setdefault(sl.day, []).extend(priority)
        return SliceLog(sl, quota, hurdle)

    def run(self):
        unused = lambda *_: None
        for sl in phase_slices(self.stream, "val"):
            dispatch_close(sl.close, unused, unused, self._update)
        for phase in ("cal", "blind"):
            logs = []
            for sl in phase_slices(self.stream, phase):
                for day in dates(self.last_day, sl.day):
                    self.closed[day] = self.open.pop(day, [])
                self.last_day = sl.day
                logs.append(self._arrival_slice(sl, phase))
                if sl.close is not None:
                    dispatch_close(
                        sl.close,
                        lambda c, sl=sl, logs=logs: self._draw(c, sl, logs),
                        lambda c: self.ledger.settle(c.key._replace(stage=2)),
                        self._update,
                    )
                    logs = []
        return Run(
            self.key,
            self.arm,
            self.seed,
            self.stream,
            self.frozen,
            self.val,
            self.stress,
            self.ledger,
            self.weeks,
            self.p,
            self.priority,
            self.candidate,
            self.actions,
            self.overflow,
            self.rejected,
            self.R_cal,
            self.rho,
            T_study(self.weeks[-1].close.physical),
            self.roles,
            self.backends,
        )


def simulate_exec_run(
    stream,
    exec_id,
    seed,
    arm=DECON,
    *,
    frozen=None,
    validation=None,
    smoke=False,
    device="cpu",
    omega_grid=(0.0, 0.25, 0.5, 1.0, 2.0),
):
    if stream.dataset != exec_id.dataset:
        raise ValueError("Execution key and stream dataset disagree")
    if arm not in (
        *CONTROLLED,
        *ORACLE,
        *CA,
        *UNC,
        *EXAUL,
        *DACI,
        STATIC,
        MADCAT,
        FIFO,
    ):
        raise ValueError(f"Unknown policy arm: {arm}")
    if arm == RETRAIN and exec_id.arch != "lightgbm":
        raise ValueError("Sliding-Retrain-LGBM requires a LightGBM execution key")
    if frozen is None:
        frozen = prepare_model(stream, exec_id.arch, seed, smoke=smoke, device=device)
    if validation is None:
        validation = validation_handoff(stream, frozen, exec_id.beta, omega_grid)
    return _Simulator(exec_id, seed, arm, stream, frozen, validation, smoke).run()
