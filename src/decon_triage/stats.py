from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction
from math import ceil, inf, lcm

import numpy as np

from .allocator import ALLOW, BLOCK, ESCALATE, EventKey
from .auditor import CLEAN, anytime_upper, fixed_queue_certificate, mode_a_certificate
from .config import ALPHA_0, ALPHA_1, DECON, FIFO, RETRAIN, XI_SAFE
from .splits import DAY, MISSING_TAGS, Fam_pre

METRIC_FAMILIES = ("FOR", "FDR", "accepted_risk", "accepted_risk_5_1", "MEC_w")


def ratio(n, d):
    return Fraction(int(n), int(d)) if d else None


def _mean(values):
    return sum(values, Fraction(0)) / len(values)


def weekly_metrics(y, actions, observed):
    y, actions = np.asarray(y), np.asarray(actions)
    allow, block, esc = (actions == a for a in (ALLOW, BLOCK, ESCALATE))
    positive = y == 1
    negative = ~positive
    review = np.full(len(y), -1, dtype=np.int8)
    for r, label in observed.items():
        review[r] = label
    unresolved = esc & (review == -1)
    fn = np.count_nonzero(allow & positive)
    fp = np.count_nonzero(block & negative)
    fn_post = fn + np.count_nonzero(esc & positive & (review == 0))
    fp_post = fp + np.count_nonzero(esc & negative & (review == 1))
    n0, n1, pos, neg = allow.sum(), block.sum(), positive.sum(), negative.sum()
    return {
        "FOR": ratio(fn, n0),
        "FDR": ratio(fp, n1),
        "accepted_risk": ratio(fn + fp, n0 + n1),
        "accepted_risk_5_1": ratio(5 * fn + fp, 5 * n0 + n1),
        "MEC_w": ratio(np.count_nonzero(esc & positive & (review >= 0)), pos),
        "BRW_w": ratio(np.count_nonzero(esc & negative), neg),
        "FNR_init": ratio(fn, pos),
        "FPR_init": ratio(fp, neg),
        "FNR_post": (
            ratio(fn_post, pos),
            ratio(fn_post + np.count_nonzero(unresolved & positive), pos),
        )
        if pos
        else None,
        "FPR_post": (
            ratio(fp_post, neg),
            ratio(fp_post + np.count_nonzero(unresolved & negative), neg),
        )
        if neg
        else None,
    }


def _signed_sums(values):
    sums = [0]
    for value in values:
        sums = [total - value for total in sums] + [total + value for total in sums]
    return sums


def sign_flip_test(differences):
    exact = tuple(map(Fraction, differences))
    denom = lcm(*(d.denominator for d in exact))
    numer = [d.numerator * (denom // d.denominator) for d in exact]
    observed = abs(sum(numer))
    if not observed:
        return Fraction(1)
    half = len(numer) // 2
    right = sorted(_signed_sums(numer[half:]))
    extreme = sum(
        bisect_right(right, -observed - left)
        + len(right)
        - bisect_left(right, observed - left)
        for left in _signed_sums(numer[:half])
    )
    return Fraction(extreme, 2 ** len(numer))


def holm_bonferroni(p_values, m_total=9):
    if len(p_values) != m_total:
        raise ValueError("The Holm family must include its unreportable contrasts")
    reportable = sorted(
        (value, name) for name, value in p_values.items() if value is not None
    )
    adjusted = dict.fromkeys(p_values)
    running = Fraction(0)
    for idx, (value, name) in enumerate(reportable):
        running = min(Fraction(1), max(running, (len(reportable) - idx) * value))
        adjusted[name] = running
    return adjusted


def week_bootstrap_ci(differences):
    values = np.array(differences, dtype=np.float64)
    if not len(values):
        return None
    rng = np.random.Generator(np.random.PCG64(20261130))
    indices = rng.integers(0, len(values), size=(2000, len(values)))
    return tuple(
        map(
            float,
            np.quantile(values[indices].mean(axis=1), (0.025, 0.975), method="linear"),
        )
    )


def _paired(decon, baseline, metric):
    paired = defaultdict(list)
    for seed in sorted(decon.keys() & baseline.keys()):
        for week in sorted(decon[seed].keys() & baseline[seed].keys()):
            a, b = decon[seed][week][metric], baseline[seed][week][metric]
            if a is not None and b is not None:
                paired[week].append(a - b)
    differences = [_mean(paired[week]) for week in sorted(paired)]
    n = len(differences)
    return {
        "eligible_weeks": tuple(sorted(paired)),
        "status": "reportable"
        if n >= 6
        else "UNREPORTABLE_INSUFFICIENT_ELIGIBLE_WEEKS",
        "mean_difference": _mean(differences) if n else None,
        "ci": week_bootstrap_ci(differences) if n >= 6 else None,
        "p_raw": sign_flip_test(differences) if n >= 6 else None,
    }


def paired_comparisons(spec, key, metrics, *, sign_invariance=False):
    if key not in (*spec.h2_holm_keys, *spec.resmlp_descriptive_keys):
        raise ValueError("No paired comparison family for this execution key")
    primary = key in spec.h2_holm_keys
    comparators = tuple(a for a in spec.baselines if primary or a != RETRAIN)
    families = {}
    for metric in METRIC_FAMILIES:
        rows = {
            arm: _paired(metrics[DECON], metrics[arm], metric) for arm in comparators
        }
        raw = {arm: result["p_raw"] for arm, result in rows.items()}
        if primary:
            adjusted = holm_bonferroni(raw)
            for arm, result in rows.items():
                p = adjusted[arm]
                mean = result["mean_difference"]
                favorable = mean is not None and (
                    mean > 0 if metric == "MEC_w" else mean < 0
                )
                result["p_holm"] = p
                result["h2_advantage"] = (
                    p <= Fraction(1, 20) and favorable
                    if sign_invariance and p is not None
                    else None
                )
        families[metric] = {
            "m_reportable": sum(p is not None for p in raw.values()),
            "m_total": len(comparators),
            "contrasts": rows,
            "descriptive_only": not (primary and sign_invariance),
        }
    return families


def _checkpoints(week, cutoff):
    return (
        week.close._replace(stage=2),
        EventKey(week.close.physical + 7 * DAY, inf, inf, inf),
        EventKey(min(cutoff, week.close.physical + 30 * DAY), inf, inf, inf),
    )


def _contains(interval, truth):
    return (
        interval != "EMPTY"
        and interval[0] <= float(truth) + 1e-12
        and float(truth) <= interval[1] + 1e-12
    )


def audit_coverage(run):
    output = {}
    weeks = run.blind
    grid = run.frozen.grid
    cumulative_fixed = defaultdict(list)
    cumulative_mode_a = defaultdict(list)
    study = EventKey(run.T_study, inf, inf, inf)
    for week in weeks:
        s = slice(week.start, week.stop)
        p, y, actual = run.probabilities[s], run.stream.y[s], run.actions[s]
        draws = tuple(ids - week.start for ids in week.draws)
        replays = [run.replay(week, pair) for pair in grid]
        observed = [
            {r - week.start: label for r, label in run.observed(week, k).items()}
            for k in (*_checkpoints(week, run.T_study), study)
        ]
        K = len(y) // run.stress.stride if run.stress.stride else 0
        for a in (0, 1):
            stratum = week.strata[a] - week.start
            m = p[stratum] if a == 0 else 1 - p[stratum]
            local_draws = np.searchsorted(stratum, draws[a])
            fixed_truth = ratio(np.count_nonzero(y[stratum] != a), len(stratum))
            replay_truths = [
                ratio(
                    np.count_nonzero((decision == a) & (y != a)),
                    np.count_nonzero(decision == a),
                )
                for decision in replays
            ]
            obs_errors = [
                {
                    j: int(labels[int(r)] != a)
                    for j, r in zip(local_draws, draws[a])
                    if r in labels
                }
                for labels in observed
            ]
            for branch in run.stress.branches:
                arguments = {
                    "branch": branch,
                    "eta": run.stress.eta,
                    "weeks": len(weeks),
                    "K": K,
                }
                fixed = [
                    fixed_queue_certificate(m, local_draws, obs, **arguments)
                    for obs in obs_errors
                ]
                fixed_hits = (
                    [
                        (
                            bool(_contains(c.interval, fixed_truth)),
                            bool(float(fixed_truth) <= c.upper + 1e-12),
                        )
                        for c in fixed[:3]
                    ]
                    if fixed_truth is not None
                    else None
                )
                replay_hits, candidates = [], []
                for g, (decision, truth) in enumerate(zip(replays, replay_truths)):
                    if truth is None:
                        continue
                    results = [
                        mode_a_certificate(
                            p,
                            actual,
                            decision,
                            draws,
                            obs,
                            a,
                            grid_size=len(grid),
                            latent_labels=y,
                            **arguments,
                        )
                        for obs in observed
                    ]
                    here = tuple(
                        (
                            bool(_contains(c.interval, truth)),
                            bool(float(truth) <= c.upper + 1e-12),
                        )
                        for c in results[:3]
                    )
                    replay_hits.append(here)
                    candidates.append(
                        {
                            "candidate": grid[g],
                            "hits": here,
                            "checkpoints": tuple(
                                {
                                    "interval": c.interval,
                                    "upper": c.upper,
                                    "point": c.point,
                                    "kish_ess": c.kish_ess,
                                    "oracle_latent_complete_DR": c.oracle_latent_complete_DR,
                                }
                                for c in results[:3]
                            ),
                        }
                    )
                    if branch == CLEAN:
                        n = int(np.count_nonzero(decision == a))
                        c = results[-1]
                        cumulative_mode_a[a, g].append(
                            (n, c.envelope[1], c.count_variance_proxy)
                        )
                row = {
                    "fixed": all(in_ci and in_upper for in_ci, in_upper in fixed_hits)
                    if fixed_hits is not None
                    else None,
                    "replay": all(
                        in_ci and in_upper
                        for hits in replay_hits
                        for in_ci, in_upper in hits
                    )
                    if replay_hits
                    else None,
                    "N": len(stratum),
                    "n": len(local_draws),
                    "p_sample": ratio(len(local_draws), len(stratum)),
                    "p_pair": ratio(
                        len(local_draws) * (len(local_draws) - 1),
                        len(stratum) * (len(stratum) - 1),
                    ),
                    "fixed_truth": fixed_truth,
                    "fixed_checkpoint_hits": fixed_hits,
                    "fixed_checkpoints": tuple(
                        {
                            "interval": c.interval,
                            "serfling_interval": c.serfling_interval,
                            "upper": c.upper,
                            "point": c.point,
                            "variance_unidentifiable": c.variance_unidentifiable,
                        }
                        for c in fixed[:3]
                    )
                    if fixed[-1]
                    else None,
                    "candidates": candidates,
                }
                if branch == CLEAN:
                    if fixed[-1] is not None:
                        c = fixed[-1]
                        cumulative_fixed[a].append(
                            (len(stratum), c.envelope[1], c.count_variance_proxy)
                        )
                    row["anytime_fixed_upper_at_study"] = anytime_upper(
                        cumulative_fixed[a],
                        run.rho,
                        0.05 / 2,
                    )
                    row["anytime_grid_upper_at_study"] = tuple(
                        anytime_upper(
                            cumulative_mode_a[a, i], run.rho, 0.05 / (2 * len(grid))
                        )
                        for i in range(len(grid))
                    )
                output[week.index, a, branch] = row
    return output


def coverage_gate(units):
    grouped = defaultdict(lambda: [0, 0])
    for exec_id, action, branch, hit in units:
        count = grouped[exec_id, action, branch]
        if hit is not None:
            count[0] += int(hit)
            count[1] += 1
    return {
        key: {
            "hits": h,
            "denominator": n,
            "rate": ratio(h, n),
            "passed": Fraction(h, n) >= Fraction(19, 20) if n else None,
        }
        for key, (h, n) in grouped.items()
    }


def summarize_run(run):
    cutoff = EventKey(run.T_study, inf, inf, inf)
    stream = run.stream
    start = stream.cuts[3]
    blind_y = stream.y[start:]
    p = stream.packed[start:]
    disposition = run.actions[start:]
    review = run.ledger.snapshot(cutoff, range(start, len(stream.y)))[0]
    captured = np.array([i in review for i in range(start, len(stream.y))]) & (
        disposition == ESCALATE
    )
    known = Fam_pre(stream)
    novel = np.array(
        [f not in MISSING_TAGS and f not in known for f in stream.families[start:]]
    )
    d = run.frozen.drift[start - stream.cuts[1] :]
    du = (blind_y == 1) & novel & (d >= run.frozen.tau_drift_val)
    pb = (blind_y == 0) & np.asarray(p, dtype=bool)
    npb = (
        (blind_y == 0) & ~pb
        if stream.dataset == "EMBER2024"
        else np.zeros(len(p), dtype=bool)
    )
    w_metrics, flags, du_weeks, attrition = {}, {}, {}, {}
    for w in run.blind:
        local = slice(w.start, w.stop)
        rel = slice(w.start - start, w.stop - start)
        observed = {r - w.start: review[r] for r in w.ranks if r in review}
        w_metrics[w.index] = weekly_metrics(
            stream.y[local], run.actions[local], observed
        )
        flags[w.index] = (
            w.state.risk_infeasible_flag,
            w.state.supp_infeasible_flag,
            w.state.ctrl_infeasible_flag,
        )
        du_weeks[w.index] = (int(du[rel].sum()), int((du[rel] & captured[rel]).sum()))
        attrition[w.index] = [
            tuple(map(len, run.ledger.snapshot(cp, w.ranks)))
            for cp in _checkpoints(w, run.T_study)
        ]
    return {
        "weeks": w_metrics,
        "applied_flags": flags,
        "R_cal": run.R_cal,
        "n_du": int(du.sum()),
        "cap_du": int((du & captured).sum()),
        "du_weeks": du_weeks,
        "n_pb": int(pb.sum()),
        "n_npb": int(npb.sum()),
        "esc_pb": int(np.count_nonzero(pb & (disposition == ESCALATE))),
        "esc_npb": int(np.count_nonzero(npb & (disposition == ESCALATE))),
        "n_mal": int(blind_y.sum()),
        "cap_mal": int((captured & (blind_y == 1)).sum()),
        "packed_benign_status": (
            "applicable"
            if stream.dataset == "EMBER2024"
            else "unsupported_prevectorized_ember_v2_benign_schema"
        ),
        "omega_drift": run.validation.omega_drift,
        "thresholds": run.frozen.thresholds,
        "backends": sorted(run.backends),
        "T_study": run.T_study,
        "cal_cap": run.validation.cal_budget[0],
        "blind_cap": run.blind[0].budget[0],
        "operational_tickets": len(run.ledger.operational),
        "shadow_tickets": len(run.ledger.shadow),
        "paid_draws": sum(len(ids) for w in run.weeks for ids in w.draws),
        "quota_overflow": int(run.quota_overflow.sum()),
        "hurdle_rejected": int(run.hurdle_rejected.sum()),
        "censored": len(run.ledger.admin_right_censored(run.T_study)),
        "checkpoint_counts": attrition,
        "val_draws": sum(
            result is not None
            for close, result in run.roles
            if close.role.startswith("val")
        ),
        "transition_cases": sorted({close.case for close, _ in run.roles}),
    }


def _matched(arms, reference):
    a, b = arms[DECON], arms[reference]
    if a.keys() != b.keys():
        raise ValueError(f"Unmatched seeds in {reference} contrast")
    return [(a[s], b[s]) for s in sorted(a)]


def _counts(pairs, first, name):
    return sum(row[first][name] for row in pairs)


def H3_drifting_unseen_families_estimand(pairs):
    n = _counts(pairs, 0, "n_du")
    if n != _counts(pairs, 1, "n_du"):
        raise ValueError("Matched policies must share the H3 arrival domain")
    a = ratio(_counts(pairs, 0, "cap_du"), n)
    b = ratio(_counts(pairs, 1, "cap_du"), n)
    return {"n_du": n, "MEC_DeCon": a, "MEC_FIFO": b, "gain": a - b if n else None}


def _packed_rates(pairs):
    return tuple(
        ratio(_counts(pairs, 0, f"esc_{s}"), _counts(pairs, 0, f"n_{s}"))
        for s in ("pb", "npb")
    )


def H3_joint_blind_success_criterion(key, pairs):
    result = H3_drifting_unseen_families_estimand(pairs)
    pb, npb = _packed_rates(pairs)
    gain = result["gain"]
    if gain is None:
        status = "no_drifting_unseen_family_arrivals"
        success = None
    elif key.dataset == "BODMAS":
        status = "unsupported_prevectorized_ember_v2_benign_schema"
        success = gain > 0
    elif pb is None or npb is None:
        status = "empty_packed_benign_stratum"
        success = None
    else:
        status = "evaluated"
        success = gain > 0 and pb <= 2 * npb
    return {
        **result,
        "packed_rate": pb,
        "nonpacked_rate": npb,
        "status": status,
        "passed": success,
    }


def _stop_rule1(seeds):
    qualifying = [
        r
        for r in seeds.values()
        if all(
            risk <= float(a - XI_SAFE)
            for risk, a in zip(r["R_cal"], (ALPHA_0, ALPHA_1))
        )
    ]
    flags = {
        seed: [value for w, value in sorted(r["applied_flags"].items()) if w <= 4]
        for seed, r in seeds.items()
    }

    def rates(runs):
        flags = [f for row in runs for w, f in row["applied_flags"].items() if w <= 4]
        return tuple(ratio(sum(f[i] for f in flags), len(flags)) for i in (0, 1, 2))

    risk, support, total = rates(qualifying)
    return {
        "status": "evaluated" if qualifying else "H1_PRECONDITION_UNMET",
        "trigger": (risk >= Fraction(1, 4) or total >= Fraction(1, 4))
        if qualifying
        else None,
        "risk_rate": risk,
        "support_rate": support,
        "combined_rate": total,
        "all_seed_rates": rates(seeds.values()),
        "applied_flags": flags,
        "qualifying_seeds": len(qualifying),
    }


def _stop_rule2(key, pairs):
    eligible = defaultdict(list)
    horizon = len(pairs[0][0]["weeks"])
    for a, b in pairs:
        if a["weeks"].keys() != b["weeks"].keys() or len(a["weeks"]) != horizon:
            raise ValueError("Matched Stop Rule 2 weeks disagree")
        for w, row in a["weeks"].items():
            p, q = row["FOR"], b["weeks"][w]["FOR"]
            if p is not None and q is not None:
                eligible[w].append((p, q))
    cutoff = 4 if key.dataset == "EMBER2024" else ceil(Fraction(horizon, 3))
    failures = 0
    weekly = dict.fromkeys(pairs[0][0]["weeks"])
    for w, values in eligible.items():
        p, q = (_mean(value) for value in zip(*values))
        failure = p > ALPHA_0 + Fraction(1, 100) and q <= ALPHA_0 + Fraction(1, 200)
        failures += int(failure)
        weekly[w] = {
            "DeCon_FOR": p,
            "Oracle_FOR": q,
            "failure": failure,
            "seeds": len(values),
        }
    return {
        "trigger": failures >= cutoff if eligible else None,
        "eligible_weeks": len(eligible),
        "failures": failures,
        "threshold": cutoff,
        "weekly": weekly,
    }


def _stress_rule2_diagnostic(key, pairs):
    result = _stop_rule2(key, pairs)
    result["meets_threshold"] = result.pop("trigger")
    return result


def _stop_rule3(pairs):
    pb, npb = _packed_rates(pairs)
    n = _counts(pairs, 0, "n_mal")
    change = ratio(_counts(pairs, 0, "cap_mal") - _counts(pairs, 1, "cap_mal"), n)
    return {
        "trigger": pb > 2 * npb and change <= 0
        if None not in (pb, npb, change)
        else None,
        "packed_rate": pb,
        "nonpacked_rate": npb,
        "change_mec": change,
    }


def stop_conditions(spec, runs):
    return {
        "rule1": {
            k: _stop_rule1(runs[k][DECON]) for k in spec.stop_rule1_keys if k in runs
        },
        "rule2": {
            k: _stop_rule2(k, _matched(runs[k], "ExAUL-Adapt-Oracle"))
            for k in spec.stop_rule2_keys
            if k in runs
        },
        "rule3": {
            k: _stop_rule3(_matched(runs[k], FIFO))
            for k in spec.stop_rule3_keys
            if k in runs
        },
        "rule2_stress_diagnostic": {
            k: _stress_rule2_diagnostic(k, _matched(runs[k], "ExAUL-Adapt-Oracle"))
            for k in spec.h3_keys
            if k.block == "E4" and k in runs
        },
    }


def score_study(spec, runs, *, primary_backend_verified=False):
    h2 = {}
    for k in (*spec.h2_holm_keys, *spec.resmlp_descriptive_keys):
        if k not in runs:
            continue
        rows = runs[k]
        metrics = {
            arm: {seed: row["weeks"] for seed, row in reports.items()}
            for arm, reports in rows.items()
            if arm == DECON or arm in spec.baselines
        }
        h2[k] = {
            "contract": (
                "resmlp_descriptive"
                if k.arch == "resmlp"
                else "lightgbm_holm"
                if primary_backend_verified
                else "synthetic_holm_diagnostic"
            ),
            "families": paired_comparisons(spec, k, metrics),
        }
    return {
        "h2": h2,
        "h3": {
            k: H3_joint_blind_success_criterion(k, _matched(runs[k], FIFO))
            for k in spec.h3_keys
            if k in runs
        },
        "stop_conditions": stop_conditions(spec, runs),
    }
