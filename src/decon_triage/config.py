import json
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import NamedTuple

ALPHA_0, ALPHA_1 = Fraction(1, 100), Fraction(1, 50)
XI_SAFE = Fraction(1, 500)
GAMMA_K, SIGMA_DRIFT, W_CTRL, K_INFEAS = 0.05, 0.10, 56, 3
WANDB_ENTITY, WANDB_PROJECT = "693623649-", "paper3-decon-triage"
CLEAN = "baseline_clean"
DECON = "DeCon-Triage"
FIFO = "FIFO-Queue-No-Drift"
PACKER = "Benign-Packer-OOD-Check"
RETRAIN = "Sliding-Retrain-LGBM (Weekly)"
ABLATIONS = (
    "No-Audit-Strata",
    "No-Inflight-Controller-2a",
    "No-Inflight-Controller-2b",
    FIFO,
)
STRESSES = (
    ("stress_pareto", "heavy_tailed_pareto_delay"),
    ("stress_class_2d_21d", "class_dependent_delay"),
    ("stress_congestion", "queue_congestion_delay"),
    (7, "informative_dropout_pi_comp_x_y"),
    (7, "track1_det_5a_eta_0.02"),
    (7, "track1_det_5a_eta_0.05"),
    (7, "track2_bernoulli_eta_0.02"),
    (7, "track2_bernoulli_eta_0.05"),
)


class ExecID(NamedTuple):
    block: str
    arch: str
    dataset: str
    beta: float
    Delta: int | str
    stress_regime: str

    @property
    def environment(self):
        return self[2:]

    @property
    def delta_ctrl(self):
        return float(self.Delta) if self.stress_regime == CLEAN else 7.0


def execution_keys():
    for block, dataset, delays in (
        ("E1", "EMBER2024", (0, 7, 30)),
        ("E3", "EMBER2024", (7, 30)),
        ("E5", "BODMAS", (0, 7, 30)),
    ):
        yield from (
            ExecID(block, "lightgbm", dataset, b, d, CLEAN)
            for b, d in product((0.01, 0.05), delays)
        )
    yield from (
        ExecID("E4", "lightgbm", "EMBER2024", b, d, regime)
        for b, (d, regime) in product((0.01, 0.05), STRESSES)
    )
    yield from (
        ExecID("E1_resmlp_robustness", "resmlp", "EMBER2024", 0.05, d, CLEAN)
        for d in (7, 30)
    )


def T_study(final_blind_close):
    return final_blind_close + timedelta(days=60)


@dataclass(frozen=True)
class StudySpec:
    prereg: dict
    split_lock: dict
    alpha_0 = ALPHA_0
    alpha_1 = ALPHA_1
    xi_safe = XI_SAFE
    gamma_k = GAMMA_K
    sigma_drift = SIGMA_DRIFT
    W_ctrl = W_CTRL
    K_infeas = K_INFEAS
    T_study = staticmethod(T_study)
    exec_ids = tuple(execution_keys())

    @property
    def wandb(self):
        return self.prereg["wandb_entity"], self.prereg["wandb_project"]

    @property
    def seeds(self):
        return tuple(self.prereg["random_seeds"])

    @property
    def baselines(self):
        return tuple(self.prereg["baselines_locked"])

    @property
    def references(self):
        return tuple(self.prereg["secondary_reference_variants_outside_holm"])

    @property
    def h2_holm_keys(self):
        return tuple(k for k in self.exec_ids if k.block in ("E1", "E4", "E5"))

    @property
    def resmlp_descriptive_keys(self):
        return tuple(k for k in self.exec_ids if k.arch == "resmlp")

    @property
    def h1_h4_keys(self):
        return tuple(k for k in self.exec_ids if k.block != "E3")

    @property
    def h3_keys(self):
        return self.h1_h4_keys

    @property
    def stop_rule3_keys(self):
        return tuple(k for k in self.h3_keys if k.dataset == "EMBER2024")

    @property
    def stop_rule2_keys(self):
        return tuple(k for k in self.h3_keys if k.stress_regime == CLEAN)

    @property
    def stop_rule1_keys(self):
        return tuple(
            k
            for k in self.stop_rule2_keys
            if k.dataset == "EMBER2024" and k.Delta == 30
        )

    def arms(self, key):
        if key.block == "E3":
            return ABLATIONS[:-1]
        baselines = tuple(
            a for a in self.baselines if key.arch != "resmlp" or a != RETRAIN
        )
        extra = (PACKER,) if key.dataset == "EMBER2024" else ABLATIONS[:-1]
        return (DECON, *baselines, *self.references, FIFO, *extra)


def load_spec(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    prereg = json.loads((root / "planning/PREREG.json").read_text())
    split_lock = json.loads((root / "configs/split_lock.json").read_text())
    spec = StudySpec(prereg, split_lock)
    if spec.wandb != (WANDB_ENTITY, WANDB_PROJECT) or spec.wandb != (
        split_lock["wandb_entity"],
        split_lock["wandb_project"],
    ):
        raise ValueError("W&B project does not match the frozen study")
    return spec
