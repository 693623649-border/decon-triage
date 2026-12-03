from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec, patches

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "manuscript" / "data" / "paper3_frozen_tables.json"
FIG_DIR = ROOT / "figures"

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_RED = "#D55E00"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "grid.color": "#D9DFE6",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str = "#F7FAFC",
    ec: str = "#2C3E50",
    lw: float = 1.0,
    fs: float = 7.4,
    bold: bool = False,
    tc: str = "#1A202C",
    pad: float = 0.008,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.022",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        linespacing=1.22,
        zorder=4,
    )


def _draw_arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "#37474F",
    lw: float = 1.15,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.45,head_width=0.26",
            "color": color,
            "lw": lw,
            "linestyle": ls,
            "connectionstyle": f"arc3,rad={rad}",
        },
        zorder=5,
    )


def make_fig0_framework_architecture() -> None:

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(10.8, 5.75),
        gridspec_kw={"width_ratios": [0.96, 1.18], "wspace": 0.14},
    )
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax1.set_title(
        "(a) Per-File Tri-Way Triage (Clock 1)",
        fontsize=10.4,
        fontweight="bold",
        pad=10,
    )
    _draw_box(
        ax1,
        0.02,
        0.84,
        0.96,
        0.115,
        "Arriving Windows PE Binary $x_t$ (Chronological)\n"
        "Static Features: 2,568-d EMBER / 2,381-d BODMAS",
        fc="#EEF4FA",
        ec=C_BLUE,
        bold=True,
        fs=8.0,
        pad=0.006,
    )
    _draw_box(
        ax1,
        0.02,
        0.65,
        0.96,
        0.115,
        "Frozen Classifier + Val-Only Calibration\n"
        "Risk $\\hat{p}_t \\in [0, 1]$  |  5-Group Drift $\\tilde{d}_{\\mathrm{grp}}(x_t)$",
        fc="#F7FAFC",
        ec="#4A5568",
        fs=8.0,
        pad=0.006,
    )
    _draw_box(
        ax1,
        0.03,
        0.46,
        0.94,
        0.115,
        "Dual-Threshold Risk Gate ($\\lambda_w^0, \\lambda_w^1$)\n"
        "Targets: Allow FOR $\\leq 1\\%$, Block FDR $\\leq 2\\%$",
        fc="#FFF8E6",
        ec="#B7791F",
        bold=True,
        fs=8.1,
        pad=0.006,
    )
    _draw_arrow(ax1, 0.50, 0.834, 0.50, 0.771)
    _draw_arrow(ax1, 0.50, 0.644, 0.50, 0.581)

    _draw_box(
        ax1,
        0.015,
        0.195,
        0.295,
        0.175,
        "Allow\n($\\hat{p}_t \\leq \\lambda_w^0$)\nStratum $\\mathcal{S}_{w,0}$\nCENSORED\nunless audited",
        fc="#E8F5E9",
        ec=C_TEAL,
        fs=7.9,
        pad=0.005,
    )
    _draw_box(
        ax1,
        0.33,
        0.195,
        0.34,
        0.175,
        "Escalate\n($\\lambda_w^0 < \\hat{p}_t < \\lambda_w^1$)\nDrift Queue $S_{\\mathrm{esc}}$\nQuota $B_{\\mathrm{tri}}$\n(overflow $\\to 1/6$)",
        fc="#EBF4FF",
        ec=C_BLUE,
        bold=True,
        fs=7.9,
        pad=0.005,
    )
    _draw_box(
        ax1,
        0.69,
        0.195,
        0.295,
        0.175,
        "Block\n($\\hat{p}_t \\geq \\lambda_w^1$)\nStratum $\\mathcal{S}_{w,1}$\nCENSORED\nunless audited",
        fc="#FDECE8",
        ec=C_RED,
        fs=7.9,
        pad=0.005,
    )
    _draw_arrow(ax1, 0.27, 0.454, 0.16, 0.376, color=C_TEAL)
    _draw_arrow(ax1, 0.50, 0.454, 0.50, 0.376, color=C_BLUE)
    _draw_arrow(ax1, 0.73, 0.454, 0.84, 0.376, color=C_RED)

    _draw_box(
        ax1,
        0.015,
        0.02,
        0.97,
        0.115,
        "Censoring: Only Escalated ($B_{\\mathrm{tri}}$) & Audited ($B_{\\mathrm{aud}}$)\n"
        "yield labels; un-audited Allow/Block stay hidden.",
        fc="#F8F9FA",
        ec="#718096",
        fs=7.9,
        pad=0.006,
    )
    _draw_arrow(ax1, 0.16, 0.189, 0.25, 0.141, color="#718096", ls="--")
    _draw_arrow(ax1, 0.50, 0.189, 0.50, 0.141, color=C_BLUE)
    _draw_arrow(ax1, 0.84, 0.189, 0.75, 0.141, color="#718096", ls="--")

    ax2.set_title(
        "(b) Weekly Split & Three-Clock Loop (EMBER 5%)",
        fontsize=10.4,
        fontweight="bold",
        pad=10,
    )
    bar_x, bar_y, bar_w, bar_h = 0.02, 0.855, 0.96, 0.092
    w_tri = bar_w * (684.0 / 911.0)
    w_aud = bar_w - w_tri
    ax2.add_patch(
        patches.Rectangle(
            (bar_x, bar_y),
            w_tri,
            bar_h,
            facecolor=C_BLUE,
            edgecolor="#1A365D",
            lw=0.9,
            zorder=3,
        )
    )
    ax2.add_patch(
        patches.Rectangle(
            (bar_x + w_tri, bar_y),
            w_aud,
            bar_h,
            facecolor=C_RED,
            edgecolor="#7B241C",
            lw=0.9,
            zorder=3,
        )
    )
    ax2.text(
        bar_x + w_tri / 2,
        bar_y + bar_h / 2,
        "Triage Quota $B_{\\mathrm{tri}} = 684$/wk (75.1%)",
        ha="center",
        va="center",
        color="white",
        fontsize=8.5,
        fontweight="bold",
        zorder=4,
    )
    ax2.text(
        bar_x + w_tri + w_aud / 2,
        bar_y + bar_h / 2,
        "$B_{\\mathrm{aud}}=227$\n(24.9%)",
        ha="center",
        va="center",
        color="white",
        fontsize=8.0,
        fontweight="bold",
        zorder=4,
    )
    ax2.text(
        0.50,
        0.960,
        "Fixed Weekly Budget: $B_{\\mathrm{cap}} = \\lfloor 0.05\\,\\widehat{N}_{\\mathrm{cal}}\\rfloor = 911$ tickets/wk",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#1A202C",
    )

    _draw_box(
        ax2,
        0.02,
        0.64,
        0.46,
        0.155,
        "Clock 1: Online Escalation\n"
        "684 triage tickets/wk\n"
        "Admitted at arrival ($t_{\\mathrm{arr}}$)\n"
        "Drives capture ($\\mathrm{MEC}_w$)",
        fc="#EBF4FF",
        ec=C_BLUE,
        fs=7.9,
        pad=0.005,
    )
    _draw_box(
        ax2,
        0.52,
        0.64,
        0.46,
        0.155,
        "Clock 2: SRSWOR Audit\n"
        "227 draws ($\\mathcal{S}_{w,0}, \\mathcal{S}_{w,1}$)\n"
        "Admitted at close ($t_{\\mathrm{close}}$)\n"
        "Floor $n_{w,a} \\geq \\min(2, N_{w,a})$",
        fc="#FDECE8",
        ec=C_RED,
        fs=7.9,
        pad=0.005,
    )
    _draw_arrow(ax2, bar_x + w_tri * 0.36, bar_y, 0.25, 0.802, color=C_BLUE)
    _draw_arrow(ax2, bar_x + w_tri + w_aud * 0.5, bar_y, 0.75, 0.802, color=C_RED)

    _draw_box(
        ax2,
        0.02,
        0.405,
        0.96,
        0.12,
        "Clock 3: Per-Ticket Maturation ($t_{\\mathrm{admit}} + \\Delta$, $\\Delta \\in \\{0, 7, 30\\}$ d + Dropout)\n"
        "Verdicts arrive $\\Delta$ d after admission; pending/failed stay unobserved.",
        fc="#FFF8E6",
        ec="#B7791F",
        fs=7.9,
        pad=0.005,
    )
    _draw_arrow(ax2, 0.25, 0.634, 0.25, 0.531, color=C_BLUE)
    _draw_arrow(ax2, 0.75, 0.634, 0.75, 0.531, color=C_RED)
    ax2.text(
        0.27,
        0.583,
        "$t_{\\mathrm{admit}} = t_{\\mathrm{arr}}$\n(arrival)",
        ha="left",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=C_BLUE,
        linespacing=1.1,
    )
    ax2.text(
        0.77,
        0.583,
        "$t_{\\mathrm{admit}} = t_{\\mathrm{close}}$\n(week close)",
        ha="left",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=C_RED,
        linespacing=1.1,
    )

    _draw_box(
        ax2,
        0.02,
        0.155,
        0.46,
        0.18,
        "Prudent Auditor (Monitoring)\n"
        "Batch-DR $\\hat{R}_{w,a}^{\\mathrm{DR}}$ + Pending Pad\n"
        "$\\Rightarrow$ 95% Serfling $U_{w,a}(t) + r_{w,a}$\n"
        "(30-d audit at $t_{\\mathrm{close}} + 30$ d)",
        fc="#F3EEF8",
        ec=C_PURPLE,
        fs=7.8,
        pad=0.005,
    )
    _draw_box(
        ax2,
        0.52,
        0.155,
        0.46,
        0.18,
        "Decoupled Controller\n"
        "Anchor $R_{\\mathrm{cal}}$ + maturity-\n"
        "damped audit feedback\n"
        "$\\Rightarrow$ Updates $\\lambda_{w+1} = (\\lambda_{w+1}^0, \\lambda_{w+1}^1)$",
        fc="#E8F5E9",
        ec=C_TEAL,
        bold=True,
        fs=7.8,
        pad=0.005,
    )
    _draw_arrow(ax2, 0.34, 0.399, 0.25, 0.341, color=C_PURPLE)
    _draw_arrow(ax2, 0.66, 0.399, 0.75, 0.341, color=C_TEAL)

    _draw_box(
        ax2,
        0.02,
        0.015,
        0.96,
        0.088,
        "Next-Week Deployment: $\\lambda_{w+1}$ gates Week $w{+}1$ Clock 1 arrivals\n"
        "(Audited $R_{\\mathrm{cal}} >$ targets triggers conservative contraction in E3)",
        fc="#EEF8F4",
        ec=C_TEAL,
        fs=7.9,
        pad=0.005,
    )
    _draw_arrow(ax2, 0.75, 0.149, 0.66, 0.109, color=C_TEAL)

    save_both(fig, "fig0_framework_architecture")


def make_figs1_feedback_timeline() -> None:

    fig, ax = plt.subplots(figsize=(10.6, 5.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.set_title(
        "Single-File Observability Timeline (Arrival Day 0, Close Day 7, $\\Delta=7$ d, Audit Checkpoint Day 37 = $t_{\\mathrm{close}}+30$ d)",
        fontsize=9.8,
        fontweight="bold",
        pad=10,
    )

    t_y = 0.84
    ax.plot([0.175, 0.96], [t_y, t_y], color="#2C3E50", lw=1.8, zorder=2)
    milestones = [
        (
            0.19,
            "Day 0: Arrival\n(Clock 1, $t_{\\mathrm{arr}}$)",
            "File $x_i$ scored $\\hat{p}_i$\nProxy $m_{i,a}$ frozen",
            C_BLUE,
        ),
        (
            0.39,
            "Day 7: Close\n(Clock 2, $t_{\\mathrm{close}}$)",
            "Stratum $\\mathcal{S}_{w,a}$ sealed\n$t_{\\mathrm{admit}} = t_{\\mathrm{close}}$",
            C_RED,
        ),
        (
            0.60,
            "Day 14: Maturation\n($t_{\\mathrm{admit}} + \\Delta = 7+7$ d)",
            "Simulated $\\Delta=7$ d verdict\n$Y_i$ returns (unless failed)",
            "#B7791F",
        ),
        (
            0.92,
            "Day 37: Checkpoint\n($t_{\\mathrm{close}} + 30$ d)",
            "30-day post-close audit\n$U_{w,a}(t_{\\mathrm{close}}{+}30\\,\\mathrm{d})$",
            C_TEAL,
        ),
    ]
    for mx, top_lbl, bot_lbl, col in milestones:
        ax.scatter([mx], [t_y], s=82, color=col, edgecolor="white", lw=1.2, zorder=5)
        ax.plot(
            [mx, mx], [0.055, t_y - 0.02], color="#CBD5E0", ls=":", lw=0.9, zorder=1
        )
        ax.text(
            mx,
            t_y + 0.030,
            top_lbl,
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color=col,
            linespacing=1.15,
        )
        ax.text(
            mx,
            t_y - 0.032,
            bot_lbl,
            ha="center",
            va="top",
            fontsize=7.6,
            color="#2D3748",
            linespacing=1.16,
        )

    tracks = [
        (
            0.50,
            "Track A: Drawn &\nMatured\n($i \\in O_t$)",
            C_TEAL,
            "#E8F5E9",
            [
                (
                    0.19,
                    0.39,
                    "Frozen proxy $m_{i,a}$\n(auto stratum)",
                    "#EDF2F7",
                    "#718096",
                ),
                (
                    0.39,
                    0.60,
                    "In-flight ($e_{i,a}$ hidden)\nPadded at $1 - m_{i,a}$",
                    "#FFF8E6",
                    "#B7791F",
                ),
                (
                    0.60,
                    0.985,
                    "Verdict $Y_i$ observed at Day 14 ($F_i=0$)\nExact residual $e_{i,a}-m_{i,a}$ tightens Day-37 bound",
                    "#E8F5E9",
                    C_TEAL,
                ),
            ],
        ),
        (
            0.28,
            "Track B: Drawn,\nFailed / Stress\n($i \\in \\mathcal{A}_{w,a}\\setminus O_t$)",
            C_RED,
            "#FDECE8",
            [
                (
                    0.19,
                    0.39,
                    "Frozen proxy $m_{i,a}$\n(auto stratum)",
                    "#EDF2F7",
                    "#718096",
                ),
                (
                    0.39,
                    0.60,
                    "In-flight ($e_{i,a}$ hidden)\nPadded at $1 - m_{i,a}$",
                    "#FFF8E6",
                    "#B7791F",
                ),
                (
                    0.60,
                    0.985,
                    "Dropout (perm_failed) — or separate E4 stress ($\\Delta>30$ d)\nStays padded at worst-case $1 - m_{i,a}$ at Day 37",
                    "#FDECE8",
                    C_RED,
                ),
            ],
        ),
        (
            0.06,
            "Track C: Not Drawn\n(Action-Censored)\n($i \\in \\mathcal{S}_{w,a}\\setminus \\mathcal{A}_{w,a}$)",
            "#4A5568",
            "#EDF2F7",
            [
                (
                    0.19,
                    0.39,
                    "Frozen proxy $m_{i,a}$\n(auto Allow/Block)",
                    "#EDF2F7",
                    "#718096",
                ),
                (
                    0.39,
                    0.985,
                    "Not selected by SRSWOR: true label $Y_i$ NEVER observed online\nContributes only proxy $m_{i,a}$ to $\\bar{m}_{w,a}$ (retrospective $Y_i$ offline only)",
                    "#F1F5F9",
                    "#4A5568",
                ),
            ],
        ),
    ]

    for y0, row_lbl, rc, rfc, segs in tracks:
        _draw_box(
            ax,
            0.01,
            y0,
            0.165,
            0.165,
            row_lbl,
            fc=rfc,
            ec=rc,
            bold=True,
            fs=7.8,
            tc="#1A202C",
            pad=0.005,
        )
        for x0, x1, txt, sfc, sec in segs:
            _draw_box(
                ax,
                x0 + 0.008,
                y0 + 0.008,
                (x1 - x0) - 0.016,
                0.148,
                txt,
                fc=sfc,
                ec=sec,
                fs=7.8,
                pad=0.005,
            )

    save_both(fig, "figs1_feedback_timeline")


def make_fig1_coverage_vs_upper_bound(data: dict) -> None:
    ub = data["day30_upper_bounds"]
    groups = [
        ("EMBER2024\n$\\beta=1\\%$ (E1)", ub["E1"]["by_config"]["EMBER2024_b0.01_d7"]),
        ("EMBER2024\n$\\beta=5\\%$ (E1)", ub["E1"]["by_config"]["EMBER2024_b0.05_d7"]),
        (
            "ResMLP\n$\\beta=5\\%$ (E1)",
            ub["E1_resmlp_robustness"]["by_config"]["EMBER2024_b0.05_d7"],
        ),
        ("BODMAS\n$\\beta=1\\%$ (E5)", ub["E5"]["by_config"]["BODMAS_b0.01_d7"]),
        ("BODMAS\n$\\beta=5\\%$ (E5)", ub["E5"]["by_config"]["BODMAS_b0.05_d7"]),
    ]
    labels = [g[0] for g in groups]
    allow_u = [g[1]["allow_upper_med"] for g in groups]
    allow_t = [g[1]["allow_true_med"] for g in groups]
    block_u = [g[1]["block_upper_med"] for g in groups]
    block_t = [g[1]["block_true_med"] for g in groups]

    x = np.arange(len(labels))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.75), gridspec_kw={"wspace": 0.25}
    )

    b1 = ax1.bar(
        x - w / 2,
        allow_u,
        width=w,
        color=C_RED,
        alpha=0.86,
        label="Day-30 Serfling Upper Bound",
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        allow_t,
        width=w,
        color=C_BLUE,
        label="Realized True Cohort FOR",
        zorder=3,
    )
    ax1.axhline(
        1.0,
        color="#1B7A3D",
        linestyle="--",
        linewidth=1.1,
        zorder=4,
        label=r"Operational Target ($\alpha_0 = 1.0$%)",
    )
    for bar, val in zip(b1, allow_u):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=C_RED,
        )
    for bar, val in zip(b2, allow_t):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=C_BLUE,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Auto-Allow Risk / Upper Bound (%)")
    ax1.set_title(
        "(a) Auto-Allow Stratum (FOR) at $\\Delta=7$ d\n[100% Coverage (68/68), Yet 20$\\times$–88$\\times$ Above Target]",
        pad=48,
    )
    ax1.grid(axis="y", zorder=0)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
    )

    b3 = ax2.bar(
        x - w / 2,
        block_u,
        width=w,
        color=C_AMBER,
        alpha=0.92,
        label="Day-30 Serfling Upper Bound",
        zorder=3,
    )
    b4 = ax2.bar(
        x + w / 2,
        block_t,
        width=w,
        color=C_TEAL,
        label="Realized True Cohort FDR",
        zorder=3,
    )
    ax2.axhline(
        2.0,
        color="#1B7A3D",
        linestyle="--",
        linewidth=1.1,
        zorder=4,
        label=r"Operational Target ($\alpha_1 = 2.0$%)",
    )
    for bar, val in zip(b3, block_u):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#9A6200",
        )
    for bar, val in zip(b4, block_t):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=C_TEAL,
        )

    ax2.text(
        1.05,
        79.0,
        f"Pooled E1 medians:\nAllow {ub['E1']['allow_upper_med']:.2f}% (true {ub['E1']['allow_true_med']:.2f}%)\n"
        f"Block {ub['E1']['block_upper_med']:.2f}% (true {ub['E1']['block_true_med']:.2f}%)\n"
        f"Coverage: 68/68 fixed, 68/68 replay",
        ha="center",
        va="center",
        fontsize=7.3,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#F4F9FD",
            "edgecolor": C_BLUE,
            "lw": 0.9,
        },
        zorder=5,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Auto-Block Risk / Upper Bound (%)")
    ax2.set_title(
        "(b) Auto-Block Stratum (FDR) at $\\Delta=7$ d\n[BODMAS $\\beta=1\\%$ Upper Bound Saturates at 100%]",
        pad=48,
    )
    ax2.grid(axis="y", zorder=0)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
    )

    save_both(fig, "fig1_coverage_vs_upper_bound")


def make_fig2_equal_budget_60pairs(data: dict) -> None:
    e1 = data["paired_vs_retrain"]["E1"]
    e5 = data["paired_vs_retrain"]["E5"]

    labels = [
        f"$\\beta$={int(r['key'][3] * 100)}%\n$\\Delta$={r['key'][4]}d" for r in e1
    ]
    x = np.arange(len(labels))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.45), gridspec_kw={"wspace": 0.28}
    )

    e1_ar = [r["ar_diff_mean"] for r in e1]
    e1_lo = [r["ar_diff_mean"] - r["ar_diff_min"] for r in e1]
    e1_hi = [r["ar_diff_max"] - r["ar_diff_mean"] for r in e1]

    e5_ar = [r["ar_diff_mean"] for r in e5]
    e5_lo = [r["ar_diff_mean"] - r["ar_diff_min"] for r in e5]
    e5_hi = [r["ar_diff_max"] - r["ar_diff_mean"] for r in e5]

    b1 = ax1.bar(
        x - w / 2,
        e1_ar,
        width=w,
        yerr=[e1_lo, e1_hi],
        capsize=2.5,
        color=C_RED,
        alpha=0.88,
        label="EMBER2024 E1 (30/30 pairs higher)",
        zorder=3,
        error_kw={"lw": 0.9},
    )
    b2 = ax1.bar(
        x + w / 2,
        e5_ar,
        width=w,
        yerr=[e5_lo, e5_hi],
        capsize=2.5,
        color=C_AMBER,
        alpha=0.92,
        label="BODMAS E5 (30/30 pairs higher)",
        zorder=3,
        error_kw={"lw": 0.9},
    )
    ax1.axhline(0.0, color="#222222", linewidth=0.9, zorder=4)
    for bar, val, hi in zip(b1, e1_ar, e1_hi):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + hi + 0.06,
            f"+{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=C_RED,
        )
    for bar, val, hi in zip(b2, e5_ar, e5_hi):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + hi + 0.05,
            f"+{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#8A5600",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(-0.05, 3.05)
    ax1.set_ylabel(r"$\Delta$ Auto-Disposition Error (pp, DeCon $-$ Retrain)")
    ax1.set_title(
        "(a) Equal-Budget Auto-Error Penalty\n(Higher = Worse; 60/60 Paired Runs Higher)"
    )
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96)

    e1_m = [r["mec_diff_mean"] for r in e1]
    e1_mlo = [r["mec_diff_mean"] - r["mec_diff_min"] for r in e1]
    e1_mhi = [r["mec_diff_max"] - r["mec_diff_mean"] for r in e1]

    e5_m = [r["mec_diff_mean"] for r in e5]
    e5_mlo = [r["mec_diff_mean"] - r["mec_diff_min"] for r in e5]
    e5_mhi = [r["mec_diff_max"] - r["mec_diff_mean"] for r in e5]

    b3 = ax2.bar(
        x - w / 2,
        e1_m,
        width=w,
        yerr=[e1_mlo, e1_mhi],
        capsize=2.5,
        color=C_BLUE,
        alpha=0.88,
        label="EMBER2024 E1 (30/30 pairs lower)",
        zorder=3,
        error_kw={"lw": 0.9},
    )
    b4 = ax2.bar(
        x + w / 2,
        e5_m,
        width=w,
        yerr=[e5_mlo, e5_mhi],
        capsize=2.5,
        color=C_TEAL,
        alpha=0.88,
        label="BODMAS E5 (29/30 pairs lower)",
        zorder=3,
        error_kw={"lw": 0.9},
    )
    ax2.axhline(0.0, color="#222222", linewidth=0.9, zorder=4)
    for bar, val, lo in zip(b3, e1_m, e1_mlo):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val - lo - 0.10,
            f"{val:.2f}",
            ha="center",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=C_BLUE,
        )
    for bar, val, lo in zip(b4, e5_m, e5_mlo):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val - lo - 0.08,
            f"{val:.2f}",
            ha="center",
            va="top",
            fontsize=7.0,
            color=C_TEAL,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(-4.65, 0.35)
    ax2.set_ylabel(r"$\Delta\,\mathrm{MEC}_w$ Capture Rate (pp, DeCon $-$ Retrain)")
    ax2.set_title(
        "(b) Equal-Budget Malicious Error Capture Gap\n(Lower = Worse; 59/60 Paired Runs Lower)"
    )
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.96)

    save_both(fig, "fig2_equal_budget_60pairs")


def make_fig3_coupled_design_e3(data: dict) -> None:
    e1_5_7 = data["all_baselines_means"]["E1|lightgbm|EMBER2024|0.05|7|baseline_clean"]
    e3_5_7 = data["e3_ablations"]["E3|lightgbm|EMBER2024|0.05|7|baseline_clean"]

    arms = [
        (
            "DeCon\nFull",
            e1_5_7["DeCon-Triage"]["auto_err"],
            e1_5_7["DeCon-Triage"]["MEC_w"],
            C_RED,
        ),
        (
            "No-Infl.\n(2b Pess.)",
            e3_5_7["No-Inflight-Controller-2b"]["auto_err"],
            e3_5_7["No-Inflight-Controller-2b"]["MEC_w"],
            C_PURPLE,
        ),
        (
            "No-Infl.\n(2a Unadj.)",
            e3_5_7["No-Inflight-Controller-2a"]["auto_err"],
            e3_5_7["No-Inflight-Controller-2a"]["MEC_w"],
            C_AMBER,
        ),
        (
            "No-Audit\n($B_{\\mathrm{tri}}$=684)",
            e3_5_7["No-Audit-Strata"]["auto_err"],
            e3_5_7["No-Audit-Strata"]["MEC_w"],
            C_TEAL,
        ),
        (
            "Weekly\nRetrain",
            e1_5_7["Sliding-Retrain-LGBM (Weekly)"]["auto_err"],
            e1_5_7["Sliding-Retrain-LGBM (Weekly)"]["MEC_w"],
            C_BLUE,
        ),
    ]
    names = [a[0] for a in arms]
    ars = [a[1] for a in arms]
    mecs = [a[2] for a in arms]
    cols = [a[3] for a in arms]
    x = np.arange(len(names))

    fig = plt.figure(figsize=(12.2, 5.1))
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.28,
        hspace=0.68,
    )
    ax1 = fig.add_subplot(gs[:, 0])
    ax2_top = fig.add_subplot(gs[0, 1])
    ax2_bot = fig.add_subplot(gs[1, 1])

    w = 0.36
    b1 = ax1.bar(
        x - w / 2,
        ars,
        width=w,
        color=cols,
        alpha=0.90,
        edgecolor="#222222",
        linewidth=0.5,
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        mecs,
        width=w,
        color=cols,
        alpha=0.45,
        hatch="//",
        edgecolor="#222222",
        linewidth=0.6,
        zorder=3,
    )
    for bar, v in zip(b1, ars):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.08,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )
    for bar, v in zip(b2, mecs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.08,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )

    ax1.annotate(
        "5.22$\\times$ $\\mathrm{MEC}_w$ jump\n(0.416% $\\to$ 2.172%)\nwith IDENTICAL $B_{\\mathrm{tri}}=684$",
        xy=(3 + w / 2, 2.38),
        xytext=(1.15, 4.55),
        fontsize=7.6,
        ha="center",
        bbox={
            "boxstyle": "round,pad=0.34",
            "facecolor": "#EEF8F4",
            "edgecolor": C_TEAL,
            "lw": 1.0,
        },
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.1},
        zorder=5,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0)
    ax1.set_ylim(0, 5.40)
    ax1.set_ylabel("5-Seed Mean Rate (%)")
    ax1.set_title(
        "(a) EMBER2024 E3 Ablation (5-Seed Means, $\\beta=5\\%, \\Delta=7$ d)\nSolid: Auto-Error (%) | Hatched: $\\mathrm{MEC}_w$ (%)"
    )
    ax1.grid(axis="y", zorder=0)

    y_t = np.arange(3)
    t_labs = ["DeCon Full", "No-Audit-Strata", "Weekly Retrain"]
    tri_vals = [684, 684, 911]
    aud_vals = [227, 0, 0]
    unused_vals = [0, 227, 0]
    ax2_top.barh(
        y_t, tri_vals, color=C_BLUE, height=0.54, label="Triage ($B_{\\mathrm{tri}}$)"
    )
    ax2_top.barh(
        y_t,
        aud_vals,
        left=tri_vals,
        color=C_RED,
        height=0.54,
        label="Audit ($B_{\\mathrm{aud}}$)",
    )
    ax2_top.barh(
        y_t,
        unused_vals,
        left=tri_vals,
        color="#D5DCE4",
        hatch="..",
        edgecolor="#666666",
        height=0.54,
        label="Unused (NOT reallocated)",
    )
    for yi, tv, av, uv in zip(y_t, tri_vals, aud_vals, unused_vals):
        ax2_top.text(
            tv / 2,
            yi,
            f"{tv}",
            ha="center",
            va="center",
            color="white",
            fontsize=7.8,
            fontweight="bold",
        )
        if av > 0:
            ax2_top.text(
                tv + av / 2,
                yi,
                f"{av}",
                ha="center",
                va="center",
                color="white",
                fontsize=7.8,
                fontweight="bold",
            )
        if uv > 0:
            ax2_top.text(
                tv + uv / 2,
                yi,
                "227 unused",
                ha="center",
                va="center",
                color="#222222",
                fontsize=7.0,
                fontweight="bold",
            )
    ax2_top.set_yticks(y_t)
    ax2_top.set_yticklabels(t_labs, fontsize=7.9)
    ax2_top.invert_yaxis()
    ax2_top.set_xlim(0, 960)
    ax2_top.set_xlabel(
        "Deterministic Weekly Quota Across All 5 Seeds ($B_{\\mathrm{cap}}=911$)",
        fontsize=7.8,
    )
    ax2_top.set_title(
        "(b1) Mechanism 1: Removed Audit Slots Are NOT Reallocated",
        fontsize=8.6,
        fontweight="bold",
        pad=22,
    )
    ax2_top.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=6.9,
        frameon=False,
    )

    r_full = e3_5_7["No-Inflight-Controller-2a"]["R_cal_s42"]
    r_noaud = e3_5_7["No-Audit-Strata"]["R_cal_s42"]
    xb = np.arange(2)
    wb = 0.34
    ax2_bot.bar(
        xb - wb / 2,
        [100 * r_full[0], 100 * r_full[1]],
        width=wb,
        color=C_RED,
        label="DeCon Full ($R_{\\mathrm{cal}}$ above targets)",
    )
    ax2_bot.bar(
        xb + wb / 2,
        [100 * r_noaud[0], 100 * r_noaud[1]],
        width=wb,
        color=C_TEAL,
        label="No-Audit-Strata ($R_{\\mathrm{cal}} \\approx 0$)",
    )
    for xi, vf, vn in zip(
        xb, [100 * r_full[0], 100 * r_full[1]], [100 * r_noaud[0], 100 * r_noaud[1]]
    ):
        ax2_bot.text(
            xi - wb / 2,
            vf + 0.16,
            f"{vf:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=C_RED,
        )
        ax2_bot.text(
            xi + wb / 2,
            vn + 0.16,
            f"{vn:.3f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=C_TEAL,
        )
    ax2_bot.set_xticks(xb)
    ax2_bot.set_xticklabels(
        [r"Allow Anchor $R_{\mathrm{cal,0}}$", r"Block Anchor $R_{\mathrm{cal,1}}$"],
        fontsize=8.2,
    )
    ax2_bot.set_ylim(0, 5.2)
    ax2_bot.set_ylabel("Seed-42 Anchor Risk (%)", fontsize=7.8)
    ax2_bot.set_title(
        "(b2) Mechanism 2: Seed-42 Illustrative $R_{\\mathrm{cal}}$ Shift",
        fontsize=8.6,
        fontweight="bold",
        pad=22,
    )
    ax2_bot.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=7.0,
        frameon=False,
    )

    save_both(fig, "fig3_coupled_design_e3")


def make_fig4_h3_drift_vs_packer(data: dict) -> None:
    h3 = data["h3_by_config"]
    ember = [r for r in h3 if r["key"][2] == "EMBER2024"]
    bodmas = [r for r in h3 if r["key"][2] == "BODMAS"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(11.8, 4.75),
        gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.28},
    )

    e_lgb_1 = [r for r in ember if r["key"][1] == "lightgbm" and r["key"][3] == 0.01]
    e_lgb_5 = [r for r in ember if r["key"][1] == "lightgbm" and r["key"][3] == 0.05]
    e_mlp = [r for r in ember if r["key"][1] == "resmlp"]

    ax1.scatter(
        [r["gain_pp"] for r in e_lgb_1],
        [r["packed_ratio"] for r in e_lgb_1],
        s=60,
        color=C_BLUE,
        marker="o",
        edgecolor="white",
        linewidth=0.6,
        label=r"EMBER LGBM $\beta=1\%$ (11 cfgs)",
        zorder=4,
    )
    ax1.scatter(
        [r["gain_pp"] for r in e_lgb_5],
        [r["packed_ratio"] for r in e_lgb_5],
        s=64,
        color=C_TEAL,
        marker="s",
        edgecolor="white",
        linewidth=0.6,
        label=r"EMBER LGBM $\beta=5\%$ (11 cfgs)",
        zorder=4,
    )
    ax1.scatter(
        [r["gain_pp"] for r in e_mlp],
        [r["packed_ratio"] for r in e_mlp],
        s=74,
        color=C_RED,
        marker="D",
        edgecolor="white",
        linewidth=0.6,
        label=r"EMBER ResMLP $\beta=5\%$ (2 cfgs)",
        zorder=4,
    )

    ax1.axvline(0.0, color="#555555", linestyle="--", linewidth=0.9, zorder=2)
    ax1.axhline(2.0, color="#B00020", linestyle="--", linewidth=1.2, zorder=3)
    ax1.axhspan(
        0.0, 2.0, xmin=1.1 / 4.45, xmax=1.0, color="#E8F5E9", alpha=0.60, zorder=1
    )
    ax1.text(
        1.68,
        1.50,
        "H3 Joint Pass Region\n(Gain $>0$ AND Packer Ratio $\\leq 2\\times$)\n0 / 24 configs (0 / 120 seed runs)",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#1B5E20",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#2E7D32",
            "alpha": 0.95,
        },
        zorder=5,
    )
    ax1.text(
        1.08,
        3.44,
        "Note: E4 stress variants coincide at shared (gain, ratio) coordinates",
        ha="center",
        va="center",
        fontsize=7.0,
        style="italic",
        color="#444444",
    )

    ax1.set_xlim(-1.1, 3.35)
    ax1.set_ylim(1.0, 3.65)
    ax1.set_xlabel(
        r"Drifting Unseen-Family Capture Gain vs. FIFO ($\Delta\,\mathrm{MEC}_{\mathrm{du}}$, pp)"
    )
    ax1.set_ylabel("Packed-Benign Escalation Ratio (vs. Non-Packed)")
    ax1.set_title(
        "(a) EMBER2024 H3 Trade-off (24 Configs; $n_{\\mathrm{du}}=860=5\\times 172$ cum. evals)\n"
        "(22/24 Gain vs. FIFO, 24/24 Breach 2$\\times$ Packer Cap)",
        pad=28,
    )
    ax1.grid(True, zorder=0)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=7.0,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
    )

    b_labs = [
        f"$\\beta$={int(r['key'][3] * 100)}%\n$\\Delta$={r['key'][4]}d" for r in bodmas
    ]
    xb = np.arange(len(b_labs))
    wb = 0.36
    b_dec = [r["MEC_DeCon_pct"] for r in bodmas]
    b_fif = [r["MEC_FIFO_pct"] for r in bodmas]
    ax2.bar(
        xb - wb / 2,
        b_dec,
        width=wb,
        color=C_BLUE,
        label="DeCon-Triage (Drift Priority)",
        zorder=3,
    )
    ax2.bar(
        xb + wb / 2,
        b_fif,
        width=wb,
        color=C_AMBER,
        label="FIFO-Queue-No-Drift",
        zorder=3,
    )
    for xi, vd, vf in zip(xb, b_dec, b_fif):
        if vd == 0.0 and vf == 0.0:
            ax2.text(
                xi,
                0.18,
                "0.00% / 0.00%",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color="#444444",
            )
        else:
            ax2.text(
                xi - wb / 2,
                vd + 0.16,
                f"{vd:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=C_BLUE,
            )
            ax2.text(
                xi + wb / 2,
                vf + 0.16,
                f"{vf:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#8A5600",
            )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_labs)
    ax2.set_ylim(0, 8.6)
    ax2.set_ylabel("Drifting Unseen-Family Capture (%)")
    ax2.set_title(
        "(b) BODMAS External Replay ($n_{\\mathrm{du}}=745=5\\times 149$ cum. evals)\n"
        "(Drift Priority Ties or Trails FIFO in 6/6 Settings)",
        pad=28,
    )
    ax2.grid(axis="y", zorder=0)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
    )

    save_both(fig, "fig4_h3_drift_vs_packer")


def main() -> None:
    configure_style()
    with DATA_PATH.open() as fh:
        data = json.load(fh)
    make_fig0_framework_architecture()
    make_figs1_feedback_timeline()
    make_fig1_coverage_vs_upper_bound(data)
    make_fig2_equal_budget_60pairs(data)
    make_fig3_coupled_design_e3(data)
    make_fig4_h3_drift_vs_packer(data)
    print("Regenerated 6 clean Paper 3 figures (fig0 + figs1 + fig1..fig4) in", FIG_DIR)


if __name__ == "__main__":
    main()
