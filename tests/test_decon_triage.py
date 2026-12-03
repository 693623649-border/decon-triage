import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from itertools import product
from math import inf
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pytest
import run_experiment
from colab_run import verify_gpu
from run_experiment import cloud_root, parse_args

from decon_triage.allocator import (
    ESCALATE,
    Close,
    EventKey,
    candidate_actions,
    daily_quota,
    decide,
    dispatch_close,
    phase_slices,
    rank_hurdle,
    rng_for,
    srswor,
    water_fill,
)
from decon_triage.auditor import (
    anytime_upper,
    batch_dr,
    delayed_envelope,
    dr_variance,
    fixed_queue_certificate,
    mode_a_certificate,
    run_gate_a,
    run_gate_b,
)
from decon_triage.config import ABLATIONS, DECON, FIFO, PACKER, RETRAIN
from decon_triage.controller import (
    ControllerState,
    Ledger,
    Stress,
    Ticket,
    simulate_exec_run,
    tau_daci_update,
)
from decon_triage.models import (
    Support,
    Welford,
    _fit_calibrator,
    clipped_logit,
    ece10,
    fit_calibrator,
    lambda_cal_selection_rule,
    prepare_model,
    raw_prob,
    select_omega,
    type1,
    validation_handoff,
)
from decon_triage.splits import (
    EMBER_GROUPS,
    HEADER_OFFSETS,
    Fam_pre,
    Stream,
    brute_force_deduplicate,
    deduplicate,
    generate_synthetic_stream,
    is_packed_benign,
    norm_family,
    parse_tlsh,
    tlsh_distance,
)
from decon_triage.stats import (
    H3_joint_blind_success_criterion,
    coverage_gate,
    holm_bonferroni,
    paired_comparisons,
    sign_flip_test,
    stop_conditions,
    week_bootstrap_ci,
    weekly_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
START = datetime(2024, 1, 1, tzinfo=UTC)


def test_frozen_keys(spec):
    assert len(set(spec.exec_ids)) == 34
    assert len({k.environment for k in spec.exec_ids}) == len(spec.h2_holm_keys) == 28
    assert all(k.arch == "lightgbm" for k in spec.h2_holm_keys)
    counts = [
        len(getattr(spec, prop))
        for prop in (
            "h1_h4_keys",
            "h3_keys",
            "stop_rule3_keys",
            "stop_rule2_keys",
            "stop_rule1_keys",
        )
    ]
    assert counts == [30, 30, 24, 14, 3]
    assert not any(k.block == "E3" for k in spec.h3_keys)
    assert len(spec.resmlp_descriptive_keys) == 2
    assert len(spec.baselines) == 9 and spec.baselines[4] == RETRAIN
    for k in spec.resmlp_descriptive_keys:
        assert spec.arms(k) == (
            DECON,
            *(a for a in spec.baselines if a != RETRAIN),
            *spec.references,
            FIFO,
            PACKER,
        )
    assert len({k.stress_regime for k in spec.exec_ids if k.block == "E4"}) == 8
    assert all(k.delta_ctrl == 7.0 for k in spec.exec_ids if k.block == "E4")


def _digest(length=0, q1=0, q2=0, checksum=0, body=None):
    def swap(n):
        return (n >> 4) | ((n & 15) << 4)

    return (
        "T1"
        + bytes(map(swap, (checksum, length, q1 | (q2 << 4)))).hex()
        + (bytes(32) if body is None else body[::-1]).hex()
    ).upper()


def test_tlsh_distance_contract():
    assert len(HEADER_OFFSETS) == 129
    assert len({entry[:3] for entry in HEADER_OFFSETS}) == 129
    assert parse_tlsh(_digest(250, 2, 7, 129)).header == (250, 2, 7)
    assert parse_tlsh("  " + _digest()[2:].lower()).digest == _digest()
    assert parse_tlsh("TNULL") is None
    assert parse_tlsh(np.nan) is None
    assert parse_tlsh("T1" + "Z" * 70) is None
    assert tlsh_distance(_digest(), _digest(length=254), native=False) == 24
    assert tlsh_distance(_digest(), _digest(q1=13), native=False) == 24
    assert (
        tlsh_distance(
            _digest(), _digest(checksum=1, body=b"\x03" + bytes(31)), native=False
        )
        == 7
    )
    assert (
        tlsh_distance(
            _digest(), _digest(length=2, body=b"\x03" + bytes(31)), native=False
        )
        == 30
    )


def test_tlsh_lossless_causal_prefix():
    rng = np.random.default_rng(71)
    fingerprints = [
        _digest(255, q1=15),
        _digest(0, 0),
        _digest(2, 3),
        "TNULL",
        np.nan,
        None,
        "bad",
        _digest(0, 0),
    ]
    for _ in range(85):
        length, q1, q2 = map(int, rng.integers((0, 0, 0), (256, 16, 16)))
        body = rng.bytes(32)
        fingerprints.extend(
            [
                _digest(length, q1, q2, body=body),
                _digest((length + 2) % 256, q1, q2, body=body),
            ]
        )
    rows = [
        {"timestamp": START + timedelta(seconds=i), "sha256": str(i), "tlsh": h}
        for i, h in enumerate(fingerprints)
    ]
    rows[7]["sha256"] = "1"
    ordered_native = [
        r["sha256"] for r in deduplicate(reversed(rows), use_native_accel=True)[0]
    ]
    ordered_py = [
        r["sha256"] for r in deduplicate(reversed(rows), use_native_accel=False)[0]
    ]
    slow = [r["sha256"] for r in brute_force_deduplicate(rows)[0]]
    assert ordered_native == ordered_py == slow
    assert len(ordered_native) < len(rows) - 80
    _, info_native = deduplicate(rows, use_native_accel=True)
    _, info_py = deduplicate(rows, use_native_accel=False)
    for key in (
        "physical_rows",
        "retained_arrival_events",
        "exact_sha256_dups_dropped",
        "tlsh_dups_dropped",
        "tlsh_invalid_or_missing_kept",
    ):
        assert info_native[key] == info_py[key]
    assert info_native["exact_sha256_dups_dropped"] == 1
    assert info_native["tlsh_invalid_or_missing_kept"] == 4
    retained, info = deduplicate(rows, "BODMAS")
    assert len(retained) == len(rows) - 1 and info["tlsh_dups_dropped"] == 0


def test_packers_and_family():
    assert (
        is_packed_benign({"label": 0, "section": {}, "general": {"entropy": 9}})
        is False
    )
    assert is_packed_benign({"label": 0, "section": {"sections": []}}) is False
    for section in (
        {"name": " .UPX0"},
        {"entropy": 7.2},
        {"vsize": 10, "size": 0},
        {"props": ["MEM_WRITE", "MEM_EXECUTE"], "entropy": 7.0},
    ):
        assert is_packed_benign(
            {
                "label": 0,
                "section": {"sections": [section]},
                "general": {"entropy": 6.8},
            }
        )
    assert is_packed_benign({"label": 0}, "BODMAS") is None
    assert norm_family(np.float32("nan")) == norm_family(None) == ""
    assert norm_family("  UnitTest  ") == "unittest"
    assert Fam_pre(generate_synthetic_stream()) == {"seen"}


def test_welford_and_type1():
    tracker = Welford(5, tuple(slice(i, i + 1) for i in range(5)))
    rows = np.stack([np.ones(5) * i for i in (0, 2, 1, 3)])
    scores = [tracker.score_and_update(row) for row in rows]
    assert scores == pytest.approx([0, 10, 0, 2])
    np.testing.assert_allclose(tracker.mean, rows.mean(axis=0))
    np.testing.assert_allclose(tracker.var, rows.var(axis=0, ddof=1))
    assert tracker.var.dtype == np.float64
    assert np.max(tracker.standardize(rows * 990)) == 10
    assert type1([4, 1, 3, 2], 0.75) == 3
    coordinates = [np.arange(2568)[group] for group in EMBER_GROUPS]
    assert [len(group) for group in coordinates] == [244, 224, 1411, 177, 512]
    np.testing.assert_array_equal(np.sort(np.concatenate(coordinates)), np.arange(2568))


def test_calibration_uses_logit_and_degenerate_fallback():
    p = np.r_[np.full(20, 0.2), np.full(20, 0.8)]
    y = np.r_[np.zeros(20), np.ones(20)]
    cal = fit_calibrator(p, y)
    assert cal.kind == "platt"
    np.testing.assert_allclose(cal.predict(p), cal.predict_logit(clipped_logit(p)))
    assert cal.predict(np.array([0.2, 0.8]))[0] < 0.5
    assert _fit_calibrator(clipped_logit(p), y, "spline") is None
    assert ece10(np.array([0.1, 0.99, 1.0]), np.array([0, 0, 1])) == pytest.approx(
        1.09 / 3
    )


def test_spline_monotonicity_dispatch():
    p = np.linspace(0.001, 0.999, 1000)
    z = clipped_logit(p)
    y = np.arange(1000) % 2
    assert _fit_calibrator(z, y, "spline") is None
    rng = np.random.default_rng(2)
    for _ in range(20):
        target = (rng.random(len(p)) < p).astype(int)
        cal = _fit_calibrator(z, target, "spline")
        if cal is not None:
            assert cal.kind == "spline"
            return
    pytest.fail("Expected a monotone spline fixture")


def test_v2_exact_tiers_and_block_priority():
    p = np.array([0.05] * 124 + [0.1] + [0.8] * 50)
    y = np.array([0] * 124 + [1] + [1] * 50)
    assert lambda_cal_selection_rule(p, y, ((0.05, 0.8), (0.1, 0.8))) == (0.1, 0.8)
    assert candidate_actions(np.array([0.50]), (0.50, 0.50)).tolist() == [1]
    assert len(Support.from_scores(np.full(100, 0.01)).grid()) == 5
    assert len(Support.from_scores(np.linspace(0, 1, 100)).grid()) == 25
    assert Support((0.1, 0.7), (0.4, 0.9)).project((0.8, 0.2)) == (0.5, 0.5)


def test_v3_uses_all_arrival_archive():
    y = np.array([0, 1] + [1] * 61 + [0, 0, 1] + [0, 1])
    stamps = (
        (START - timedelta(days=1),) * 2
        + (START,) * 62
        + (START + timedelta(days=1),) * 2
        + (START + timedelta(days=2),) * 2
    )
    stream = Stream(
        "BODMAS",
        np.zeros((len(y), 1)),
        y,
        stamps,
        ("",) * len(y),
        np.full(len(y), None),
        (0, 2, 66, 67, 68),
        (slice(None),),
    )
    probs = np.array([0.50] * 61 + [0.48, 0.495, 0.492])
    drift = np.r_[np.zeros(63), 4.0]
    assert select_omega(stream, probs, drift, (0.49, 0.5), 7, (0.0, 0.25)) == 0.25


def test_v0_v4_dual_archives_and_train_standardizer(spec):
    stream = generate_synthetic_stream("BODMAS", rows_per_week=16, dim=5)
    frozen = prepare_model(stream, "resmlp", 42, smoke=True)
    assert frozen.predictor.backend == "resmlp"
    assert frozen.predictor.standardizer.n == stream.cuts[1]
    assert frozen.end_val_n == stream.cuts[2]
    p = raw_prob(frozen.predictor, stream.x[:20])
    assert p.dtype == np.float64 and np.all((0 <= p) & (p <= 1))
    val = validation_handoff(stream, frozen, 0.05, (2.0,))
    all_scores = lambda closed, opened: np.concatenate(
        [*closed.values(), *opened.values()]
    )
    weighted = all_scores(val.closed_archive, val.open_date_buffer)
    unc = all_scores(val.closed_archive_unc, val.open_date_buffer_unc)
    assert len(unc) == len(stream.ranks("val"))
    np.testing.assert_allclose(weighted - unc, 2 * frozen.drift[: len(unc)])


def test_hurdle_and_weekly_allocator():
    assert rank_hurdle(0, {}) == inf
    assert rank_hurdle(1, {}) == -inf
    assert rank_hurdle(1, {0: [], 1: []}) == -inf
    assert rank_hurdle(2, {0: [1, 2], 1: []}) == -inf
    assert rank_hurdle(1, {0: [9, 2], 1: [4, 3]}) == 3
    assert sum(daily_quota(75, i) for i in range(1, 8)) == 75
    assert daily_quota(75, 1) == 11
    assert water_fill((2, 6), (1.0, 0.0), 7) == (2, 5)
    assert water_fill((1, 1), (0.0, 0.0), 2) == (1, 1)
    assert water_fill((1, 2), (0.0, 0.0), 3) == (1, 2)
    assert water_fill((4, 7), (0.0, 0.0), 1) == (0, 1)
    assert water_fill((4, 4), (0.0, 0.0), 3) == (2, 1)
    for n0, n1, budget in product(range(7), range(7), range(15)):
        a, b = water_fill((n0, n1), (0.123, 0.456), budget)
        assert a <= n0 and b <= n1 and a + b == min(budget, n0 + n1)
    ranks = np.array([8, 4, 9, 5])
    expect = np.sort(ranks)[rng_for(42, 1, 0, 2, 1).permutation(4)[:2]]
    np.testing.assert_equal(srswor(ranks, 2, 42, 1, 0, 2, 1), expect)
    d = decide(0.4, ESCALATE, 0.5, 0, inf)
    assert (d.final, d.quota_overflow_flag, d.hurdle_rejected_flag) == (1, True, True)
    assert not decide(0.4, ESCALATE, 0.5, 0, inf, True).quota_overflow_flag


def test_phase_dispatch_and_same_date_cut():
    e = generate_synthetic_stream("EMBER2024", rows_per_week=16)
    b = generate_synthetic_stream("BODMAS", rows_per_week=20)
    ember, bodmas = [list(phase_slices(s, "val"))[-1].close for s in (e, b)]
    assert (ember.case, ember.key.sub_order) == ("T1", 0)
    assert (bodmas.case, bodmas.key.sub_order) == ("T2", 5)
    assert e.phase_days("blind")[1] - e.phase_days("blind")[0] == timedelta(days=83)
    for role in (
        "val_date_close",
        "val_to_cal",
        "cal_bin_close",
        "cal_to_blind",
        "blind_bin_close",
    ):
        trace = []
        callbacks = [
            lambda *_, trace=trace: trace.append("a"),
            lambda *_, trace=trace: trace.append("b"),
            lambda *_, trace=trace: trace.append("c"),
        ]
        dispatch_close(Close(EventKey(START, 0, 0), role, "T1"), *callbacks)
        assert trace == (["c"] if role.startswith("val") else ["a", "b", "c"])


def test_sampler_frozen_numbers():
    a, b = run_gate_a(), run_gate_b()
    assert a["passed"] and b["passed"]
    assert a["abs_mean_error"] == pytest.approx(0.0102453061)
    assert a["rel_var_error"] == pytest.approx(0.0806139311)
    assert a["serfling_95_coverage"] == 0.999
    assert b["chi2_df14"] == pytest.approx(25.816)
    assert b["observed_pairs"] == 15 and b["p_value"] == pytest.approx(0.0273160286)


def test_fixed_queue_unclipped_and_delayed():
    m = np.array([0.9, 0.0])
    assert batch_dr(m, [0], [0]) == pytest.approx(-0.45)
    assert delayed_envelope(m, [0], {}) == pytest.approx((-0.45, 0.55))
    assert dr_variance([0], 1) == 0 and dr_variance([0], 2) is None
    for branch in ("clean", "5a", "5b", "5c"):
        none = fixed_queue_certificate(m, [], {}, branch=branch, eta=0.05)
        assert (none.interval, none.upper, none.variance_unidentifiable) == (
            (0, 1),
            1,
            True,
        )
    pending = fixed_queue_certificate([0.3], [0], {})
    complete = fixed_queue_certificate([0.3], [0], {0: 1})
    assert pending.interval == (0, 1) and complete.interval == (1, 1)
    assert not complete.variance_unidentifiable
    assert anytime_upper([(1, 0.0, 0.0)], 1, 0.05) == 1


def test_noise_tracks_and_mode_a_positivity():
    p = np.array([0.8, 0.1, 0.3])
    executed, candidate = np.array([0, 1, 2]), np.array([0, 0, 0])
    draws = (np.array([0]), np.array([1]))
    observed = {0: 1, 1: 0, 2: 0}
    with_gap = mode_a_certificate(p, executed, candidate, draws, {0: 1, 1: 0}, 0)
    assert with_gap.B_zero == () and with_gap.contributors == {0, 1, 2}
    assert with_gap.point is None and with_gap.envelope == pytest.approx((1 / 3, 2 / 3))
    complete = mode_a_certificate(
        p, executed, candidate, draws, observed, 0, latent_labels=np.array([1, 0, 0])
    )
    assert complete.point == pytest.approx(1 / 3)
    assert complete.oracle_latent_complete_DR == pytest.approx(1 / 3)
    assert complete.kish_ess == 3
    untouched = mode_a_certificate(p, executed, candidate, (draws[0], []), observed, 0)
    assert untouched.B_zero == (1,) and untouched.point is None
    assert untouched.interval == pytest.approx((1 / 3, 2 / 3))
    for side in ("5a", "5b", "5c"):
        c = mode_a_certificate(
            p,
            executed,
            candidate,
            draws,
            observed,
            0,
            branch=side,
            eta=0.05,
            K=1,
            weeks=12,
            grid_size=25,
        )
        expected = (1 / 3 - 0.05) / 0.9
        if side == "5c":
            assert c.point == pytest.approx(expected)
        else:
            assert c.point is None
        if side == "5a":
            assert c.interval == pytest.approx((0, 2 / 3))


def test_nonlatching_controller_and_mixed_completion():
    support = Support((0.05, 0.45), (0.55, 0.95))
    state = ControllerState((0.3, 0.7))
    for _ in range(3):
        state = state.step(support, (50, 50), 100, (0.5, 0.5))
    assert state.ctrl_infeasible_flag and state.risk_streak == 3
    state = state.step(support, (0, 100), 100, (0.5, 0.0))
    assert (state.risk_streak, state.support_streak) == (0, 1)
    assert not state.ctrl_infeasible_flag
    assert state.step(support, (0, 0), 0, (1, 1)) is state
    result = tau_daci_update((0.3, 0.7), support, ([1], []), ([0], [1, 0]))
    assert result == pytest.approx((0.2505, 0.724))
    assert tau_daci_update((0.3, 0.7), support, ([], []), ([], [])) == (0.3, 0.7)


def test_ledger_ordinal_and_oracle_isolation():
    ledger = Ledger()
    t1 = START + timedelta(days=1)
    before, draw, after = (EventKey(START, 0, 0, j) for j in range(3))
    ledger.admit(0, Ticket(EventKey(START, 0, 0, 0), t1, False, 1, 0))
    ledger.admit(1, Ticket(draw, START, True, 0, 1))
    ledger.admit(2, Ticket(draw, t1, False, 0, 1), shadow=True)
    assert ledger.snapshot(before, range(3), oracle=True) == ({}, set(), {0})
    assert ledger.snapshot(draw, range(3), oracle=True) == ({}, set(), {0, 1, 2})
    assert ledger.pending_snapshot(before) == 0
    assert ledger.pending_snapshot(after) == 1
    assert ledger.settle(after) == ({}, {1})
    close = EventKey(t1, inf, inf, inf)
    assert ledger.snapshot(close, range(3))[0] == {0: 1}
    assert ledger.O_oracle(close, range(3)) == {0: 1, 2: 0}
    assert set(ledger.operational).isdisjoint(ledger.shadow)


def test_stress_primitives():
    deterministic = Stress("track1_det_5a_eta_0.02", 7, 42, 0)
    assert [i for i in range(1, 111) if deterministic.label(i, i, 0)] == [50, 100]
    bernoulli = Stress("track2_bernoulli_eta_0.05", 7, 42, 0)
    assert bernoulli.branches == ("5b", "5c")
    assert bernoulli.label(9, 9, 0) == (rng_for(42, 0, 77, 5, 500, 9).random() < 0.05)
    congestion = Stress("queue_congestion_delay", 7, 42, 0)
    assert congestion.terminal(0, 0, False, 2, 4) == (timedelta(days=8), False)


def test_policy_ablations_and_oracle(spec):
    stream = generate_synthetic_stream(
        "EMBER2024", rows_per_week=(14,) * 40 + (128,) * 12 + (24,) * 12, dim=5
    )
    key = next(
        k
        for k in spec.exec_ids
        if k.block == "E4"
        and k.beta == 0.05
        and k.stress_regime == "queue_congestion_delay"
    )
    frozen = prepare_model(stream, key.arch, 42, smoke=True)
    validation = validation_handoff(stream, frozen, key.beta, (0.0, 0.5))
    arms = (DECON, *ABLATIONS, "ExAUL-Adapt-Oracle", "tau-DACI-Full")
    runs = {
        a: simulate_exec_run(
            stream, key, 42, a, frozen=frozen, validation=validation, smoke=True
        )
        for a in arms
    }
    ref, no_audit = runs[DECON], runs[ABLATIONS[0]]
    assert all(w.budget[1] == 0 for w in no_audit.weeks)
    assert [w.budget[2] for w in no_audit.weeks] == [w.budget[2] for w in ref.weeks]
    for arm in ABLATIONS[1:3]:
        assert runs[arm].R_cal == ref.R_cal
        assert [w.budget for w in runs[arm].weeks] == [w.budget for w in ref.weeks]
    assert not runs[FIFO].hurdle_rejected.any()
    for arm in arms[-2:]:
        run = runs[arm]
        assert run.ledger.shadow and not any(len(d) for w in run.weeks for d in w.draws)
        for w in run.blind:
            for r in run.ledger.shadow.keys() & set(w.ranks):
                assert (
                    run.ledger.shadow[r].pending_at_admission
                    == w.batch_pending_snapshot
                )
    for w in ref.blind:
        np.testing.assert_array_equal(
            ref.replay(w, w.state.thresholds), ref.actions[w.start : w.stop]
        )


def test_exact_metrics_and_resampling():
    results = weekly_metrics([1, 0, 1, 0, 1, 0], [0, 1, 2, 2, 2, 2], {2: 0, 3: 1})
    assert results["FOR"] == results["FDR"] == 1
    assert results["MEC_w"] == Fraction(1, 3)
    assert results["BRW_w"] == Fraction(2, 3)
    assert results["FNR_init"] == Fraction(1, 3)
    assert results["FNR_post"] == results["FPR_post"] == (Fraction(2, 3), Fraction(1))
    assert weekly_metrics([0], [2], {})["FNR_post"] is None
    assert weekly_metrics([0], [2], {})["accepted_risk"] is None
    assert sign_flip_test([Fraction(1, 10)] * 12) == Fraction(1, 2048)
    differences = [Fraction(1, 10), Fraction(1, 5), Fraction(-3, 10), Fraction(1, 3)]
    observed = abs(sum(differences))
    extreme = sum(
        abs(sum(a * b for a, b in zip(differences, s))) >= observed
        for s in product((-1, 1), repeat=len(differences))
    )
    assert sign_flip_test(differences) == Fraction(extreme, 16)
    raw = {"a": Fraction(1, 50), "b": Fraction(1, 20), **dict.fromkeys("cdefghi")}
    assert holm_bonferroni(raw)["a"] == Fraction(1, 25)
    assert holm_bonferroni(raw)["b"] == Fraction(1, 20)
    assert week_bootstrap_ci([Fraction(1, 3)] * 12) == pytest.approx((1 / 3, 1 / 3))


def test_coverage_and_stop_rules_are_full_exec_id_keyed(spec):
    lgbm = next(
        k for k in spec.stop_rule1_keys if k.beta == 0.05 and k.arch == "lightgbm"
    )
    resmlp = next(k for k in spec.stop_rule1_keys if k.arch == "resmlp")
    e3 = next(
        k
        for k in spec.exec_ids
        if k.block == "E3" and k.environment == lgbm.environment
    )
    units = [(lgbm, 0, "clean", True)] * 19 + [(lgbm, 0, "clean", False)]
    units += [(lgbm, 1, "clean", False), (resmlp, 0, "clean", None)]
    gate = coverage_gate(units)
    assert gate[lgbm, 0, "clean"]["passed"] is True
    assert gate[lgbm, 1, "clean"]["passed"] is False
    assert gate[resmlp, 0, "clean"]["passed"] is None

    def reports(fail):
        return {
            "R_cal": (0, 0),
            "applied_flags": {
                w: (False, fail and w == 4, fail and w == 4) for w in range(1, 5)
            },
            "weeks": {
                w: {"FOR": Fraction(3, 100) if fail else Fraction(0)}
                for w in range(1, 13)
            },
            "n_pb": 10,
            "n_npb": 10,
            "esc_pb": 5 if fail else 0,
            "esc_npb": 1,
            "n_mal": 10,
            "cap_mal": 1,
            "n_du": 5,
            "cap_du": 1 if fail else 0,
        }

    def arms(fail):
        return {
            DECON: {42: reports(fail)},
            FIFO: {42: reports(False)},
            "ExAUL-Adapt-Oracle": {42: reports(False)},
        }

    scored = stop_conditions(
        spec, {lgbm: arms(True), resmlp: arms(False), e3: arms(True)}
    )
    for rule in ("rule1", "rule2", "rule3"):
        assert set(scored[rule]) == {lgbm, resmlp}
        assert scored[rule][lgbm]["trigger"]
        assert not scored[rule][resmlp]["trigger"]
    h3 = H3_joint_blind_success_criterion(lgbm, [(reports(True), reports(False))])
    assert h3["gain"] == Fraction(1, 5) and h3["passed"] is False


def test_formal_and_descriptive_holm_isolation(spec):
    metrics = ("FOR", "FDR", "accepted_risk", "accepted_risk_5_1", "MEC_w")
    for key in (spec.h2_holm_keys[0], spec.resmlp_descriptive_keys[0]):
        arms = [a for a in spec.arms(key) if a in spec.baselines or a == DECON]
        rows = {
            a: {
                42: {
                    w: dict.fromkeys(metrics, Fraction(int(a != DECON), 10))
                    for w in range(1, 13)
                }
            }
            for a in arms
        }
        for result in paired_comparisons(spec, key, rows).values():
            assert result["m_total"] == (9 if key.arch == "lightgbm" else 8)
            assert result["descriptive_only"]
            for contrast in result["contrasts"].values():
                assert contrast["p_raw"] == Fraction(1, 2048)
                assert ("p_holm" in contrast) == (key.arch == "lightgbm")


def test_cloud_path_and_gpu_checks(tmp_path, monkeypatch):
    assert cloud_root("gs://bucket/prefix/") == "gs://bucket/prefix"
    assert cloud_root("gdrive://datasets/bodmas/") == "gdrive://datasets/bodmas"
    assert cloud_root("/content/drive/MyDrive/data") == "/content/drive/MyDrive/data"
    for path in (
        "/tmp/local",
        "/content/drive/../local",
        "gs:///path",
        "gdrive://../escape",
        "s3://x",
    ):
        with pytest.raises(Exception, match="Expected gdrive://"):
            cloud_root(path)

    paper_drive = run_experiment._import_paper_drive()
    mock_files = {}
    monkeypatch.setattr(paper_drive, "gdrive_exists", lambda uri: uri in mock_files)

    class _MemWriter:
        def __init__(self, uri):
            self.uri = uri
            self.buf = bytearray()

        def write(self, data):
            self.buf.extend(data)
            return len(data)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            mock_files[self.uri] = bytes(self.buf)

    import io as _io

    monkeypatch.setattr(
        paper_drive,
        "gdrive_open",
        lambda uri, mode="rb": (
            _MemWriter(uri) if "w" in mode else _io.BytesIO(mock_files[uri])
        ),
    )
    with run_experiment.cloud_open("gdrive://datasets/bodmas", "probe.txt", "wb") as fh:
        fh.write(b"bodmas-drive-ok")
    assert run_experiment.cloud_exists("gdrive://datasets/bodmas", "probe.txt")
    with run_experiment.cloud_open("gdrive://datasets/bodmas", "probe.txt", "rb") as fh:
        assert fh.read() == b"bodmas-drive-ok"

    assert verify_gpu("NVIDIA A100-SXM4-80GB, 81920\n")[1] == 81920
    assert verify_gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition, 98304")[1] == 98304
    with pytest.raises(ValueError):
        verify_gpu("NVIDIA A100-SXM4-40GB, 40960")
    with pytest.raises(SystemExit):
        parse_args(["--mode", "full", "--out-dir", "/tmp/unused"])


def test_cloud_ingestion_contracts_with_local_fixtures(spec, monkeypatch):
    static = spec.split_lock["datasets"]["primary"]["causal_isolation"][
        "allowed_arrival_feature_groups"
    ]
    seen = []

    class Extractor:
        def process_raw_features(self, raw):
            assert list(raw) == static
            seen.append(raw["general"]["size"])
            return np.zeros(2568, dtype=np.float32)

    monkeypatch.setattr(run_experiment, "_pinned_extractor", Extractor)
    with TemporaryDirectory(prefix="paper3-data-contract-", dir="/tmp") as temp:
        root = Path(temp)
        data = []
        for i in range(64):
            row = {key: {} for key in static}
            row.update(
                sha256=f"{i:064x}",
                first_submission_date=(START + timedelta(weeks=i)).timestamp(),
                tlsh="TNULL",
                label=i % 2,
                family="family",
                caps=["ignore"],
                general={"size": i},
                section={"sections": []},
            )
            data.append(json.dumps(row))
        for name, members in (
            ("Win32_train.zip", {"z.jsonl": data[40:52], "a.jsonl": data[:40]}),
            ("Win32_test.zip", {"z.jsonl": data[52:]}),
        ):
            with ZipFile(root / name, "w") as archive:
                for member, rows in members.items():
                    archive.writestr(member, "\n".join(rows) + "\n")
        stream, audit = run_experiment.load_ember(temp, spec, root)
        assert stream.cuts == (0, 40, 46, 52, 64)
        assert audit["member_manifest"] == [
            "Win32_test.zip::z.jsonl",
            "Win32_train.zip::a.jsonl",
            "Win32_train.zip::z.jsonl",
        ]
        assert audit["tlsh_invalid_or_missing_kept"] == 64
        assert audit["cache_hit"] is False
        assert set(seen) == set(range(64)) and stream.x.shape == (64, 2568)

        seen.clear()
        stream_cached, audit_cached = run_experiment.load_ember(temp, spec, root)
        assert audit_cached["cache_hit"] is True
        assert seen == []
        assert stream_cached.cuts == stream.cuts
        assert np.array_equal(stream_cached.x, stream.x)

        count = 40
        features = np.tile(np.arange(count, dtype=np.float32)[:, None], (1, 2381))
        np.savez(root / "bodmas.npz", X=features, y=np.arange(count) % 2)
        lines = ["sha,timestamp,family"]
        for i in range(count):
            stamp = START + timedelta(hours=count - i)
            ident = f"VirusShare_{i:032x}" if i == count - 1 else f"{i:064x}"
            lines.append(f"{ident},{stamp.isoformat()},family")
        (root / "bodmas_metadata.csv").write_text("\n".join(lines))
        bodmas, audit = run_experiment.load_bodmas(temp)
        assert bodmas.cuts == (0, 24, 28, 32, 40)
        assert np.array_equal(bodmas.x[:, 0], np.arange(count)[::-1])
        assert audit["retained_arrival_events"] == count
        assert audit["header_sha_column"] == "sha"
        assert audit["non_64hex_sha_rows"] == 1
        assert audit["non_64hex_by_phase"] == {
            "train": 1,
            "val": 0,
            "cal": 0,
            "blind": 0,
        }
        assert all(value is None for value in bodmas.packed)

        (root / "bodmas_metadata.csv").write_text(
            "sha,timestamp,family\n,2024-01-01T00:00:00+00:00,family\n"
        )
        np.savez(root / "bodmas.npz", X=features[:1], y=np.array([0]))
        with pytest.raises(ValueError, match="Empty BODMAS SHA"):
            run_experiment.load_bodmas(temp)


def test_ember_archive_staging_and_parallel_ingest_equivalence(spec, monkeypatch):
    static = spec.split_lock["datasets"]["primary"]["causal_isolation"][
        "allowed_arrival_feature_groups"
    ]

    class _DetExtractor:
        def process_raw_features(self, raw):
            vec = np.zeros(2568, dtype=np.float32)
            vec[0] = float(raw["general"]["size"])
            vec[1] = float(raw["general"]["size"] * 2 + 1)
            return vec

    monkeypatch.setattr(run_experiment, "_pinned_extractor", _DetExtractor)
    with TemporaryDirectory(prefix="paper3-stage-par-", dir="/tmp") as temp:
        base = Path(temp)
        remote_dir = base / "remote"
        remote_dir.mkdir()
        rows_json = []
        for i in range(64):
            row = {key: {} for key in static}
            row.update(
                sha256=f"{i:064x}",
                first_submission_date=(START + timedelta(weeks=i)).timestamp(),
                tlsh="TNULL",
                label=i % 2,
                family="family",
                general={"size": i},
                section={"sections": []},
            )
            rows_json.append(json.dumps(row))
        for name, members in (
            (
                "Win32_train.zip",
                {
                    "m1.jsonl": rows_json[:20],
                    "m2.jsonl": rows_json[20:40],
                    "m3.jsonl": rows_json[40:52],
                },
            ),
            ("Win32_test.zip", {"m4.jsonl": rows_json[52:]}),
        ):
            with ZipFile(remote_dir / name, "w") as archive:
                for member, lines in members.items():
                    archive.writestr(member, "\n".join(lines) + "\n")

        monkeypatch.setenv("PAPER3_INGEST_WORKERS", "1")
        ref_cache = base / "cache_seq"
        seq_stream, seq_report = run_experiment.load_ember(remote_dir, spec, ref_cache)

        downloads = []

        class _FakeGCS:
            def info(self, uri):
                fname = uri.rsplit("/", 1)[-1]
                return {"size": (remote_dir / fname).stat().st_size}

        monkeypatch.setattr(run_experiment, "_gcs_fs", _FakeGCS)

        def _fake_cloud_open(root, name, mode="rb"):
            assert root == "gs://mock-bucket/ember2024"
            downloads.append(name)
            return (remote_dir / name).open(mode)

        monkeypatch.setattr(run_experiment, "cloud_open", _fake_cloud_open)

        stage_only_cache = base / "cache_stage_reuse"
        staged_paths, stage_dir = run_experiment._stage_ember_archives(
            "gs://mock-bucket/ember2024", stage_only_cache
        )
        assert len(downloads) == 2 and stage_dir is not None and stage_dir.is_dir()
        assert set(staged_paths) == {"Win32_train.zip", "Win32_test.zip"}
        run_experiment._stage_ember_archives(
            "gs://mock-bucket/ember2024", stage_only_cache
        )
        assert len(downloads) == 2

        downloads.clear()
        monkeypatch.setenv("PAPER3_INGEST_WORKERS", "2")
        par_cache = base / "cache_par"
        par_stream, par_report = run_experiment.load_ember(
            "gs://mock-bucket/ember2024", spec, par_cache
        )
        assert downloads == ["Win32_train.zip", "Win32_test.zip"]
        assert not (par_cache / "_archives").exists()
        assert par_stream.cuts == seq_stream.cuts
        assert par_stream.timestamps == seq_stream.timestamps
        assert par_report["member_manifest"] == seq_report["member_manifest"]
        np.testing.assert_array_equal(par_stream.x, seq_stream.x)
        np.testing.assert_array_equal(par_stream.y, seq_stream.y)

        worker_mm_path = base / "worker_test.f32"
        mm = np.memmap(worker_mm_path, mode="w+", dtype=np.float32, shape=(64, 2568))
        mm.flush()
        mm._mmap.close()
        specs = run_experiment._ember_member_specs(
            {name: remote_dir / name for name in run_experiment.ARCHIVES}
        )
        all_meta = []
        offset_map = {
            "Win32_test.zip::m4.jsonl": 52,
            "Win32_train.zip::m1.jsonl": 0,
            "Win32_train.zip::m2.jsonl": 20,
            "Win32_train.zip::m3.jsonl": 40,
        }
        for idx, key, zpath, member in specs:
            base_rank = offset_map[key]
            row_count = 12 if "m3" in key or "m4" in key else 20
            row_to_rank = {i: base_rank + i for i in range(row_count)}
            _, meta = run_experiment._extract_member_worker(
                (
                    idx,
                    zpath,
                    member,
                    row_to_rank,
                    tuple(static),
                    str(worker_mm_path),
                    64,
                )
            )
            all_meta.extend(meta)
        assert len(all_meta) == 64
        worker_mm = np.memmap(
            worker_mm_path, mode="r", dtype=np.float32, shape=(64, 2568)
        )
        np.testing.assert_array_equal(worker_mm, seq_stream.x)
        worker_mm._mmap.close()


def test_checkpoint_resume_matches_fresh_run(spec, monkeypatch):
    from types import SimpleNamespace

    datasets = {
        "EMBER2024": generate_synthetic_stream(
            "EMBER2024",
            rows_per_week=(24,) * 40 + (524,) * 12 + (80,) * 12,
        ),
        "BODMAS": generate_synthetic_stream("BODMAS", rows_per_week=128),
    }
    subset_keys = tuple(
        k for k in spec.exec_ids if k.block == "E5" and k.beta == 0.01 and k.Delta == 0
    )

    class _MiniSpec:
        def __init__(self, base, keys):
            self._base = base
            self.exec_ids = keys

        def __getattr__(self, name):
            return getattr(self._base, name)

    mini_spec = _MiniSpec(spec, subset_keys)
    real_prepare = run_experiment.prepare_model
    real_simulate = run_experiment.simulate_exec_run
    monkeypatch.setattr(
        run_experiment,
        "prepare_model",
        lambda stream, arch, seed, smoke=False, device="cpu": real_prepare(
            stream, arch, seed, smoke=True, device="cpu"
        ),
    )
    monkeypatch.setattr(
        run_experiment,
        "simulate_exec_run",
        lambda *a, **kw: real_simulate(*a, **{**kw, "smoke": True}),
    )
    with TemporaryDirectory(prefix="paper3-ckpt-", dir="/tmp") as ckpt_dir:
        fresh_args = SimpleNamespace(checkpoint_root=ckpt_dir, no_resume=True)
        fresh = run_experiment._simulate(
            fresh_args, mini_spec, datasets, (42,), smoke=False
        )
        assert fresh["resumed_checkpoints"] == 0
        ckpt_file = Path(ckpt_dir) / run_experiment._checkpoint_name(subset_keys[0], 42)
        assert ckpt_file.is_file()

        resume_args = SimpleNamespace(checkpoint_root=ckpt_dir, no_resume=False)
        resumed = run_experiment._simulate(
            resume_args, mini_spec, datasets, (42,), smoke=False
        )
        assert resumed["resumed_checkpoints"] == len(subset_keys)
        assert run_experiment._json(resumed["runs"]) == run_experiment._json(
            fresh["runs"]
        )
        assert run_experiment._json(resumed["coverage"]) == run_experiment._json(
            fresh["coverage"]
        )
        assert run_experiment._json(resumed["scoring"]) == run_experiment._json(
            fresh["scoring"]
        )


def test_parallel_simulate_matches_sequential(spec, monkeypatch):
    import multiprocessing
    import pickle
    from concurrent.futures import ProcessPoolExecutor

    datasets = {
        "EMBER2024": generate_synthetic_stream(
            "EMBER2024",
            rows_per_week=(24,) * 40 + (524,) * 12 + (80,) * 12,
        ),
        "BODMAS": generate_synthetic_stream("BODMAS", rows_per_week=128),
    }
    subset_keys = tuple(k for k in spec.exec_ids if k.block == "E3" and k.beta == 0.05)
    frozen = run_experiment.prepare_model(
        datasets["EMBER2024"], "lightgbm", 42, smoke=True, device="cpu"
    )
    omega = tuple(
        spec.split_lock["validation_and_controller_schedule"]["omega_drift_grid"]
    )
    val = run_experiment.validation_handoff(datasets["EMBER2024"], frozen, 0.05, omega)
    seq_out = {
        k: run_experiment._run_exec_key(
            datasets["EMBER2024"], spec, k, 42, frozen, val, smoke=True
        )[:2]
        for k in subset_keys
    }
    with TemporaryDirectory(prefix="paper3-par-sim-", dir="/tmp") as td:
        td_path = Path(td)
        mm_file = td_path / "ember.f32"
        stream = datasets["EMBER2024"]
        mm = np.memmap(mm_file, mode="w+", dtype=np.float32, shape=stream.x.shape)
        mm[:] = stream.x
        mm.flush()
        mm._mmap.close()
        ctx_path = td_path / "ctx.pkl"
        with ctx_path.open("wb") as fh:
            pickle.dump(
                {
                    "matrix_path": str(mm_file),
                    "matrix_shape": tuple(stream.x.shape),
                    "stream_meta": {
                        "dataset": stream.dataset,
                        "y": stream.y,
                        "timestamps": stream.timestamps,
                        "families": stream.families,
                        "packed": stream.packed,
                        "cuts": stream.cuts,
                        "groups": stream.groups,
                        "ember_start": stream.ember_start,
                    },
                    "frozen": frozen,
                    "val_by_beta": {0.05: val},
                    "spec": spec,
                },
                fh,
            )
        with ProcessPoolExecutor(
            max_workers=2,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=run_experiment._init_sim_worker,
            initargs=(str(ctx_path),),
        ) as pool:
            par_results = list(
                pool.map(
                    run_experiment._sim_key_worker,
                    [(k, 42, True) for k in subset_keys],
                )
            )
        par_out = {k: (arms, aud) for k, arms, aud, _ in par_results}
        assert run_experiment._json(par_out) == run_experiment._json(seq_out)
    monkeypatch.setenv("PAPER3_SIM_WORKERS", "4")
    assert run_experiment._sim_workers("EMBER2024", 10, smoke=False) == 4
    assert run_experiment._sim_workers("EMBER2024", 10, smoke=True) == 1


def test_pilot_train_val_never_touches_cal_or_blind(spec, monkeypatch):
    from types import SimpleNamespace

    ember = generate_synthetic_stream(
        "EMBER2024",
        rows_per_week=(24,) * 40 + (524,) * 12 + (80,) * 12,
    )
    bodmas = generate_synthetic_stream("BODMAS", rows_per_week=128)

    class _GuardedStream:
        def __init__(self, inner):
            self._inner = inner

        def ranks(self, phase):
            if phase in ("cal", "blind"):
                raise AssertionError(f"pilot_train_val must never read {phase} ranks")
            return self._inner.ranks(phase)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(
        run_experiment,
        "simulate_exec_run",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("pilot_train_val must never call simulate_exec_run")
        ),
    )
    with TemporaryDirectory(prefix="paper3-pilot-", dir="/tmp") as ckpt_dir:
        out = run_experiment._pilot_train_val(
            SimpleNamespace(checkpoint_root=ckpt_dir),
            spec,
            {"EMBER2024": _GuardedStream(ember), "BODMAS": _GuardedStream(bodmas)},
            (42,),
            smoke=True,
        )
        assert out["execution_rows"] == 0
        assert out["cal_evaluated"] is False
        assert out["blind_evaluated"] is False
        assert out["formal_seed_consumed"] is False
        assert (
            len(out["pilot_units"]) == 5
        )
        assert len(out["pilot_checkpoints_verified"]) == 5


def test_synthetic_cli_end_to_end():
    with TemporaryDirectory(prefix="paper3-test-", dir="/tmp") as directory:
        out = Path(directory)
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_experiment.py"),
                "--mode",
                "dry_run_synthetic",
                "--no-wandb",
                "--out-dir",
                str(out),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert result.returncode == 0, result.stderr
        summary = json.loads((out / "summary.json").read_text())
    assert summary["execution_rows"] == 34
    for key, size in (("rule1", 3), ("rule2", 14), ("rule3", 24)):
        assert len(summary["scoring"]["stop_conditions"][key]) == size
    assert len(summary["scoring"]["h3"]) == len(summary["scoring"]["h2"]) == 30
    assert {row["key"][2] for row in summary["runs"]} == {"EMBER2024", "BODMAS"}
    assert summary["gates"]["A"]["passed"] and summary["gates"]["B"]["passed"]
    for entry in summary["runs"]:
        key, arms = entry["key"], entry["value"]
        if key[0] == "E3":
            assert set(arms) == set(ABLATIONS[:-1])
            continue
        assert arms[DECON]["42"]["val_draws"] == 0
        assert arms["ExAUL-Adapt-Oracle"]["42"]["paid_draws"] == 0
        assert arms["tau-DACI-Full"]["42"]["paid_draws"] == 0
        if key[1] == "resmlp":
            assert RETRAIN not in arms and arms[DECON]["42"]["backends"] == ["resmlp"]
    matched = {row["key"][2] for row in summary["coverage"]["fixed"]}
    assert matched == {"clean", "5a", "5b", "5c"}
