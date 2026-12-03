import logging
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import ceil

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

from .allocator import (
    ESCALATE,
    candidate_actions,
    capacities,
    daily_quota,
    decide_slice,
    phase_slices,
    rank_hurdle,
)
from .config import ALPHA_0, ALPHA_1, XI_SAFE
from .splits import BODMAS_GROUPS, dates


class Welford:
    def __init__(self, dim, groups=None):
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.M2 = np.zeros(dim, dtype=np.float64)
        self.groups = (
            groups
            if groups is not None
            else (BODMAS_GROUPS if dim == 2381 else (slice(None),))
        )

    @property
    def var(self):
        return self.M2 / (self.n - 1) if self.n >= 2 else np.zeros_like(self.M2)

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.M2 += delta * (x - self.mean)

    def score_and_update(self, x):
        residual = (x - self.mean) ** 2 / np.maximum(self.var, 1e-6)
        score = (
            (
                sum(min(10.0, np.sqrt(np.mean(residual[g]))) for g in self.groups)
                / len(self.groups)
            )
            if self.n
            else 0.0
        )
        self.update(x)
        return float(score)

    def standardize(self, x):
        return np.clip(
            (x - self.mean) / np.sqrt(np.maximum(self.var, 1e-6)), -10, 10
        ).astype(np.float32)


@dataclass
class Predictor:
    model: object
    backend: str
    standardizer: Welford | None = None
    device: str = "cpu"


def fit_base_predictor(
    x, y, arch, seed, *, standardizer=None, smoke=False, device="cpu"
):
    if arch == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except (ImportError, OSError):
            if not smoke:
                raise
            model = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=50,
                l2_regularization=1.0,
                random_state=seed,
            )
            backend = "hgb_local_smoke_fallback"
        else:
            model = LGBMClassifier(
                objective="binary",
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.0,
                reg_lambda=1.0,
                n_jobs=1,
                random_state=seed,
                deterministic=True,
                force_col_wise=True,
                verbose=-1,
            )
            backend = "lightgbm"
        logging.getLogger(__name__).info("backend=%s seed=%d", backend, seed)
        with threadpool_limits(limits=1):
            model.fit(np.asarray(x, dtype=np.float32), y)
        return Predictor(model, backend)
    if arch != "resmlp":
        raise ValueError(f"Unknown predictor: {arch}")

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    class ResMLP(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.stem = nn.Sequential(nn.Linear(dim, 256), nn.LayerNorm(256), nn.GELU())
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(256, 256),
                        nn.LayerNorm(256),
                        nn.GELU(),
                        nn.Dropout(0.1),
                        nn.Linear(256, 256),
                    )
                    for _ in range(2)
                ]
            )
            self.output = nn.Linear(256, 1)

        def forward(self, batch):
            h = self.stem(batch)
            for block in self.blocks:
                h = h + block(h)
            return self.output(h)

    if standardizer is None:
        standardizer = Welford(x.shape[1])
        for row in x:
            standardizer.update(row)
    if device == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = ResMLP(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
    loss_fn = nn.BCEWithLogitsLoss()
    normalized = np.empty_like(x, dtype=np.float32)
    for start in range(0, len(x), 4096):
        part = slice(start, start + 4096)
        normalized[part] = standardizer.standardize(x[part])
    train = TensorDataset(
        torch.from_numpy(normalized), torch.from_numpy(np.asarray(y, dtype=np.float32))
    )
    for epoch in range(15):
        loader = DataLoader(
            train,
            batch_size=1024,
            shuffle=True,
            drop_last=False,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed * 1000 + epoch),
        )
        for batch, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch.to(device)).squeeze(-1), labels.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
    return Predictor(model.eval(), "resmlp", standardizer, device)


def raw_prob(predictor, x):
    if predictor.standardizer is None:
        with threadpool_limits(limits=1):
            return np.asarray(predictor.model.predict_proba(x)[:, 1], dtype=np.float64)
    import torch

    with torch.no_grad():
        batches = []
        for start in range(0, len(x), 4096):
            batch = predictor.standardizer.standardize(x[start : start + 4096])
            tensor = torch.from_numpy(batch).to(predictor.device)
            batches.append(
                predictor.model.eval()(tensor).sigmoid().squeeze(-1).cpu().numpy()
            )
        return np.concatenate(batches).astype(np.float64) if batches else np.empty(0)


def type1(values, q):
    values = np.sort(values)
    return float(
        values[max(0, min(len(values) - 1, ceil(Fraction(str(q)) * len(values)) - 1))]
    )


def clipped_logit(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)


@dataclass(frozen=True)
class Calibrator:
    logistic: LogisticRegression
    spline: SplineTransformer | None = None

    @property
    def kind(self):
        return "spline" if self.spline is not None else "platt"

    def predict_logit(self, z):
        data = self.spline.transform(z) if self.spline is not None else z
        return np.clip(self.logistic.predict_proba(data)[:, 1], 1e-6, 1 - 1e-6)

    def predict(self, probability):
        return self.predict_logit(clipped_logit(probability))


def _fit_calibrator(z, y, kind):
    spline = None
    design = z
    if kind == "spline":
        knots = np.array([type1(z[:, 0], q) for q in (0.1, 0.3, 0.5, 0.7, 0.9)])
        if len(set(knots)) != 5:
            return None
        spline = SplineTransformer(
            n_knots=5,
            degree=3,
            knots=knots[:, None],
            extrapolation="constant",
            include_bias=False,
        )
        design = spline.fit_transform(z)
    lr = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)
    with threadpool_limits(limits=1):
        lr.fit(design, y)
    fitted = Calibrator(lr, spline)
    if spline is not None:
        grid = np.linspace(knots[0], knots[-1], 200)[:, None]
        if not np.all(np.diff(fitted.predict_logit(grid)) >= -1e-12):
            return None
    return fitted


def fit_platt(p, y):
    return _fit_calibrator(clipped_logit(p), y, "platt")


def ece10(p, y):
    edges = np.array([b / 10 for b in range(1, 10)])
    idx = np.searchsorted(edges, p, side="right")
    error = np.bincount(idx, weights=y - p, minlength=10)
    return float(np.abs(error).sum() / len(p))


def fit_calibrator(p, y):
    z = clipped_logit(p)
    half = len(z) // 2
    if len(set(y[:half])) == 2:
        platt = _fit_calibrator(z[:half], y[:half], "platt")
        spline = _fit_calibrator(z[:half], y[:half], "spline")
        if spline is not None:
            platt_ece = ece10(platt.predict_logit(z[half:]), y[half:])
            spline_ece = ece10(spline.predict_logit(z[half:]), y[half:])
            if spline_ece < platt_ece:
                winner = _fit_calibrator(z, y, "spline")
                if winner is not None:
                    return winner
    return _fit_calibrator(z, y, "platt")


@dataclass(frozen=True)
class Support:
    low: tuple[float, float]
    high: tuple[float, float]

    @classmethod
    def from_scores(cls, p):
        lower = float(np.clip(type1(p, 0.05), 1e-4, 0.49))
        upper = float(np.clip(type1(p, 0.95), 0.51, 1 - 1e-4))
        mid = type1(p, 0.5)
        return cls(
            (lower, float(np.clip(mid, lower, 0.5))),
            (float(np.clip(mid, 0.5, upper)), upper),
        )

    def project(self, pair):
        u, v = (
            float(np.clip(x, *bound)) for x, bound in zip(pair, (self.low, self.high))
        )
        if u > v:
            joint = float(
                np.clip(
                    sum(pair) / 2,
                    max(self.low[0], self.high[0]),
                    min(self.low[1], self.high[1]),
                )
            )
            return joint, joint
        return u, v

    def grid(self):
        return tuple(
            sorted(
                {
                    (float(u), float(v))
                    for u, v in product(
                        np.linspace(*self.low, 5), np.linspace(*self.high, 5)
                    )
                    if u <= v
                }
            )
        )


def lambda_cal_selection_rule(p, y, grid):
    def score(pair):
        decisions = candidate_actions(p, pair)
        allow, block = decisions == 0, decisions == 1
        n0, n1 = int(allow.sum()), int(block.sum())
        fn, fp = int(y[allow].sum()), n1 - int(y[block].sum())
        risk0, risk1 = (
            Fraction(fn, n0) if n0 else None,
            Fraction(fp, n1) if n1 else None,
        )
        tier = 2
        if n0 and n1 and risk0 <= ALPHA_0 and risk1 <= ALPHA_1:
            tier = int(risk0 > ALPHA_0 - XI_SAFE or risk1 > ALPHA_1 - XI_SAFE)
        exc = sum(
            Fraction(1) if risk is None else max(Fraction(0), risk - alpha)
            for risk, alpha in zip((risk0, risk1), (ALPHA_0, ALPHA_1))
        )
        total = n0 + n1
        u, v = map(Fraction, pair)
        return (
            tier,
            exc,
            -Fraction(total, len(y)),
            Fraction(fn + fp, total) if total else Fraction(1),
            v - u,
            u,
            v,
        )

    return min(grid, key=score)


def uncertainty(p):
    return 1.0 - 2.0 * abs(p - 0.5)


def select_omega(stream, probs, drift, thresholds, triage, omega_grid):
    val = stream.ranks("val")
    y = stream.y[val.start : val.stop]
    packed = stream.packed[val.start : val.stop]
    n_pb = int(np.count_nonzero((y == 0) & (packed == True)))
    n_npb = int(np.count_nonzero(y == 0)) - n_pb
    acts = candidate_actions(probs, thresholds)
    candidates = []
    for omega in sorted(omega_grid):
        scores = uncertainty(probs) + omega * drift
        closed = {}
        escalated = np.zeros(len(y), dtype=bool)
        for sl in phase_slices(stream, "val"):
            quota = daily_quota(triage, sl.weekday)
            hurdle = rank_hurdle(quota, closed)
            start, stop = sl.ranks.start - val.start, sl.ranks.stop - val.start
            final, _, _ = decide_slice(
                probs[start:stop], acts[start:stop], scores[start:stop], quota, hurdle
            )
            escalated[start:stop] = final == ESCALATE
            closed[sl.day] = scores[start:stop]
        if n_pb and n_npb:
            esc_pb = int(np.count_nonzero(escalated & (y == 0) & (packed == True)))
            esc_npb = int(np.count_nonzero(escalated & (y == 0))) - esc_pb
            if Fraction(esc_pb, n_pb) > 2 * Fraction(esc_npb, n_npb):
                continue
        candidates.append((Fraction(int(y[escalated].sum()), int(y.sum())), -omega))
    return -max(candidates)[1] if candidates else 0.5


@dataclass(frozen=True)
class FrozenModel:
    predictor: Predictor
    calibrator: Calibrator
    support: Support
    grid: tuple
    thresholds: tuple
    val_probs: np.ndarray
    probs: np.ndarray
    drift: np.ndarray
    tau_drift_val: float
    end_val_mean: np.ndarray
    end_val_M2: np.ndarray
    end_val_n: int


def prepare_model(stream, arch, seed, *, smoke=False, device="cpu"):
    end_train, end_val = stream.cuts[1:3]
    tracker = Welford(stream.x.shape[1], stream.groups)
    for row in stream.x[:end_train]:
        tracker.update(row)
    predictor = fit_base_predictor(
        stream.x[:end_train],
        stream.y[:end_train],
        arch,
        seed,
        standardizer=tracker,
        smoke=smoke,
        device=device,
    )
    if predictor.standardizer is not None:
        standardizer = Welford(stream.x.shape[1], stream.groups)
        standardizer.n, standardizer.mean, standardizer.M2 = (
            tracker.n,
            tracker.mean.copy(),
            tracker.M2.copy(),
        )
        predictor.standardizer = standardizer
    raw = raw_prob(predictor, stream.x[end_train:])
    n_val = end_val - end_train
    val_y = stream.y[end_train:end_val]
    cal = fit_calibrator(raw[:n_val], val_y)
    probs = cal.predict(raw)
    val_probs = probs[:n_val]
    support = Support.from_scores(val_probs)
    grid = support.grid()
    thresholds = lambda_cal_selection_rule(val_probs, val_y, grid)
    val_drift = [tracker.score_and_update(row) for row in stream.x[end_train:end_val]]
    end_val_state = tracker.mean.copy(), tracker.M2.copy(), tracker.n
    drift = np.fromiter(
        (tracker.score_and_update(row) for row in stream.x[end_val:]),
        dtype=np.float64,
        count=len(stream.y) - end_val,
    )
    return FrozenModel(
        predictor,
        cal,
        support,
        grid,
        thresholds,
        val_probs,
        probs,
        np.concatenate((val_drift, drift)),
        type1(val_drift, 0.75),
        *end_val_state,
    )


@dataclass(frozen=True)
class Validation:
    omega_drift: float
    cal_budget: tuple[int, int, int]
    closed_archive: dict
    open_date_buffer: dict
    closed_archive_unc: dict
    open_date_buffer_unc: dict


def validation_handoff(stream, frozen, beta, omega_grid):
    val = stream.ranks("val")
    cal_start, _ = stream.phase_days("cal")
    first, _ = stream.phase_days("val")
    budget = capacities(beta, stream.weekly_rate("val"))
    drift = frozen.drift[: len(val)]
    omega = select_omega(
        stream, frozen.val_probs, drift, frozen.thresholds, budget[2], omega_grid
    )
    unc = uncertainty(frozen.val_probs)
    weighted = unc + omega * drift
    closed = {day: [] for day in dates(first, cal_start)}
    closed_unc = {day: [] for day in closed}
    opened, opened_unc = {cal_start: []}, {cal_start: []}
    for sl in phase_slices(stream, "val"):
        start, stop = sl.ranks.start - val.start, sl.ranks.stop - val.start
        drift_archive, unc_archive = (
            (opened, opened_unc) if sl.day == cal_start else (closed, closed_unc)
        )
        drift_archive[sl.day] = weighted[start:stop]
        unc_archive[sl.day] = unc[start:stop]
    return Validation(omega, budget, closed, opened, closed_unc, opened_unc)
