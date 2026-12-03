from dataclasses import dataclass
from itertools import combinations
from math import log, log1p, sqrt

import numpy as np
from scipy.stats import chisquare

from .allocator import ESCALATE, rng_for, sample_indices

CLEAN, BOUNDED, BERNOULLI, DEBIASED = "clean", "5a", "5b", "5c"


def clip(value):
    return max(0.0, min(1.0, float(value)))


def phi(N, n):
    if n == N:
        return 0.0
    return min(1 - (n - 1) / N, (1 - n / N) * (1 + 1 / n))


def serfling(N, n, span, delta, *, tails=2):
    return span * sqrt(phi(N, n) * log(tails / delta) / (2 * n))


def batch_dr(m, draw, errors):
    draw = np.asarray(draw, dtype=int)
    m = np.asarray(m, dtype=np.float64)
    return (
        float(m.mean() + np.mean(np.asarray(errors) - m[draw])) if len(draw) else None
    )


def dr_variance(residuals, N):
    n = len(residuals)
    if n == N and n > 0:
        return 0.0
    return float((1 - n / N) * np.var(residuals, ddof=1) / n) if n >= 2 else None


def _error_bounds(branch, eta):
    if branch == DEBIASED:
        return -eta / (1 - 2 * eta), (1 - eta) / (1 - 2 * eta)
    return 0.0, 1.0


def delayed_envelope(m, draw, observed_errors, *, branch=CLEAN, eta=0.0):
    m = np.asarray(m, dtype=np.float64)
    n = len(draw)
    if not n:
        return (0.0, 1.0) if len(m) else None
    lo, hi = _error_bounds(branch, eta)
    errors = np.array([observed_errors.get(int(i), np.nan) for i in draw])
    seen = ~np.isnan(errors)
    err = lo + (hi - lo) * errors[seen]
    center = m.mean() + (err.sum() - m[np.asarray(draw, dtype=int)].sum()) / n
    missing = n - int(seen.sum())
    return float(center + missing * lo / n), float(center + missing * hi / n)


def _noise_padding(branch, eta, K, N, delta):
    if branch == BOUNDED:
        return min(1, K / N)
    if branch in (BERNOULLI, DEBIASED):
        pad = sqrt(log(1 / delta) / (2 * N))
        return eta + pad if branch == BERNOULLI else pad / (1 - 2 * eta)
    return 0.0


def _sampling_tail(branch, delta):
    return delta / 2 if branch in (BERNOULLI, DEBIASED) else delta


def _interval(lo, hi, radius):
    return clip(lo - radius), clip(hi + radius)


@dataclass(frozen=True)
class Certificate:
    envelope: tuple
    interval: tuple | str
    upper: float
    serfling_interval: tuple
    point: float | None
    variance_unidentifiable: bool
    count_variance_proxy: float


def fixed_queue_certificate(
    m, draw, observed_errors, *, branch=CLEAN, eta=0.0, K=0, weeks=1, delta=0.05
):
    N, n = len(m), len(draw)
    if not N:
        return None
    lo, hi = delayed_envelope(m, draw, observed_errors, branch=branch, eta=eta)
    if not n:
        return Certificate((lo, hi), (0.0, 1.0), 1.0, (0.0, 1.0), None, True, 0.0)
    lo_e, hi_e = _error_bounds(branch, eta)
    span = hi_e - lo_e + float(np.ptp(m))
    local = delta / 2 if branch == CLEAN else delta / (2 * weeks)
    tail1 = _sampling_tail(branch, local)
    tail2 = tail1 / 2
    pad1 = _noise_padding(branch, eta, K, N, tail1)
    pad2 = _noise_padding(branch, eta, K, N, tail2)
    upper = clip(hi + serfling(N, n, span, tail1, tails=1) + pad1)
    ordinary = _interval(lo, hi, serfling(N, n, span, tail2, tails=1) + pad2)
    hybrid = ordinary
    full = all(int(i) in observed_errors for i in draw)
    point = lo if full and branch in (CLEAN, DEBIASED) else None
    if branch == CLEAN:
        budget = local / 2
        serf = serfling(N, n, span, budget)
        hybrid = _interval(lo, hi, serf)
        if full and n < N and n > 8 * log(3 / budget):
            residual = (
                np.array([observed_errors[int(i)] for i in draw]) - np.asarray(m)[draw]
            )
            eb = sqrt((8 / 3) * np.var(residual) * log(3 / budget) / n)
            eb += 4.32 * span * log(3 / budget) / n
            hybrid = _interval(lo, hi, min(eb, serf))
    return Certificate(
        (lo, hi),
        hybrid,
        upper,
        ordinary,
        point,
        n == 1 < N,
        N * N * span * span * phi(N, n) / (4 * n),
    )


@dataclass(frozen=True)
class ReplayCertificate:
    envelope: tuple
    interval: tuple
    upper: float
    point: float | None
    oracle_latent_complete_DR: float | None
    B_zero: tuple
    contributors: frozenset
    count_variance_proxy: float
    kish_ess: float | None


def mode_a_certificate(
    p,
    executed,
    candidate,
    draws,
    observed,
    action,
    *,
    branch=CLEAN,
    eta=0.0,
    K=0,
    weeks=1,
    grid_size=1,
    delta=0.05,
    latent_labels=None,
):
    p = np.asarray(p, dtype=np.float64)
    target = np.asarray(candidate) == action
    N = int(target.sum())
    if not N:
        return None
    executed = np.asarray(executed)
    if latent_labels is not None:
        latent_labels = np.asarray(latent_labels)
    m = p if action == 0 else 1 - p
    lo_e, hi_e = _error_bounds(branch, eta)
    base = float(m[target].sum())
    lo = hi = oracle = base
    contributions = [(np.flatnonzero(target & (executed == ESCALATE)), 1.0)]
    zero = []
    variance = 0.0
    for b in (0, 1):
        intersection = target & (executed == b)
        if not np.any(intersection):
            continue
        draws_b = np.asarray(draws[b], dtype=int)
        n_b = len(draws_b)
        if not n_b:
            zero.append(b)
            lo += float((lo_e - m[intersection]).sum())
            hi += float((hi_e - m[intersection]).sum())
            continue
        N_b = int(np.count_nonzero(executed == b))
        domain = m[intersection]
        span = max(0.0, hi_e - float(domain.min())) - min(
            0.0, lo_e - float(domain.max())
        )
        variance += N_b**2 * span**2 * phi(N_b, n_b) / (4 * n_b)
        contributions.append((draws_b[target[draws_b]], N_b / n_b))

    contributors = frozenset(int(i) for ids, _ in contributions for i in ids)
    weights, squares = 0.0, 0.0
    for ids, weight in contributions:
        weights += len(ids) * weight
        squares += len(ids) * weight**2
        known = np.array([observed.get(int(i), -1) for i in ids], dtype=np.int8)
        value = lo_e + (hi_e - lo_e) * (known != action)
        unseen = known == -1
        lo += weight * float((np.where(unseen, lo_e, value) - m[ids]).sum())
        hi += weight * float((np.where(unseen, hi_e, value) - m[ids]).sum())
        if latent_labels is not None:
            oracle += weight * float(((latent_labels[ids] != action) - m[ids]).sum())
    local = delta / (2 * grid_size * (1 if branch == CLEAN else weeks))
    tail = _sampling_tail(branch, local)
    radii = [
        sqrt(2 * variance * log(1 / d)) / N + _noise_padding(branch, eta, K, N, d)
        for d in (tail, tail / 2)
    ]
    point = (
        lo / N
        if not zero and contributors.issubset(observed) and branch in (CLEAN, DEBIASED)
        else None
    )
    return ReplayCertificate(
        (lo / N, hi / N),
        _interval(lo / N, hi / N, radii[1]),
        clip(hi / N + radii[0]),
        point,
        oracle / N if latent_labels is not None and not zero else None,
        tuple(zero),
        contributors,
        variance,
        weights**2 / squares if squares else None,
    )


def anytime_upper(envelopes, rho, delta):
    N = sum(n for n, _, _ in envelopes)
    if not N:
        return None
    upper = sum(n * u for n, u, _ in envelopes)
    variance = sum(v for _, _, v in envelopes)
    radius = sqrt((variance + rho**2) * (2 * log(1 / delta) + log1p(variance / rho**2)))
    return clip((upper + radius) / N)


def run_gate_a():
    N, n, reps = 50, 10, 1000
    y = (np.arange(N) < 15).astype(int)
    m = 0.05 + 0.80 * np.arange(N) / 49
    draws = [sample_indices(N, n, rng_for(20261130, 99, 0, r)) for r in range(reps)]
    estimates = np.array([batch_dr(m, ids, y[ids]) for ids in draws])
    truth, variance = y.mean(), (1 - n / N) * np.var(y - m, ddof=1) / n
    mean_error = float(abs(estimates.mean() - truth))
    var_error = float(abs(estimates.var(ddof=1) - variance) / variance)
    radius = serfling(N, n, 1 + float(np.ptp(m)), 0.05)
    coverage = float(np.mean(abs(estimates - truth) <= radius))
    return {
        "passed": bool(
            mean_error <= 4 * sqrt(variance / reps)
            and var_error <= 0.25
            and coverage >= 0.95
        ),
        "abs_mean_error": mean_error,
        "rel_var_error": var_error,
        "serfling_95_coverage": coverage,
    }


def run_gate_b():
    counts = dict.fromkeys(combinations(range(6), 2), 0)
    for rep in range(15000):
        sample = tuple(sorted(sample_indices(6, 2, rng_for(20261130, 99, 1, rep))))
        counts[sample] += 1
    chi2, p = chisquare(list(counts.values()))
    return {
        "passed": bool(p >= 0.001),
        "chi2_df14": float(chi2),
        "p_value": float(p),
        "observed_pairs": sum(n > 0 for n in counts.values()),
    }
