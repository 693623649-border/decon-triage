#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "manuscript" / "data" / "paper3_frozen_tables.json"
OUT_DIR = ROOT / "manuscript" / "tables"


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = json.load(DATA_PATH.open())

    ub = d["day30_upper_bounds"]
    t1 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Validity versus precision under finite-budget SRSWOR auditing (5 seeds, 170 formal units). Empirical finite-population coverage is $100.0\%$ ($68/68$ fixed-cohort and $68/68$ replay slices; Gate A/B PASS), yet Day-30 Serfling one-sided risk upper confidence bounds ($U$) exceed the operational $1\%$ Allow / $2\%$ Block targets by $10\times$--$88\times$ (on \texttt{EMBER2024} \texttt{E1}, actual Day-30 two-sided interval width medians are $37.99$\,pp Allow and $39.63$\,pp Block) and are reported separately from realized true risks.}",
        r"\label{tab:coverage_precision}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"Track / Setting & Cohort-Weeks & Allow UB Med. (\%) & Allow True Med. (\%) & Block UB Med. (\%) & Block True Med. (\%) & Allow UB / 1\% & Block UB / 2\% \\",
        r"\midrule",
    ]
    rows_t1 = [
        (r"EMBER2024 E1 ($\beta=1\%, \Delta=0$\,d)", ub["E1"]["by_config"]["EMBER2024_b0.01_d0"]),
        (r"EMBER2024 E1 ($\beta=1\%, \Delta=7$\,d)", ub["E1"]["by_config"]["EMBER2024_b0.01_d7"]),
        (r"EMBER2024 E1 ($\beta=1\%, \Delta=30$\,d)", ub["E1"]["by_config"]["EMBER2024_b0.01_d30"]),
        (r"EMBER2024 E1 ($\beta=5\%, \Delta=0$\,d)", ub["E1"]["by_config"]["EMBER2024_b0.05_d0"]),
        (r"EMBER2024 E1 ($\beta=5\%, \Delta=7$\,d)", ub["E1"]["by_config"]["EMBER2024_b0.05_d7"]),
        (r"EMBER2024 E1 ($\beta=5\%, \Delta=30$\,d)", ub["E1"]["by_config"]["EMBER2024_b0.05_d30"]),
        (r"\textbf{EMBER2024 E1 Pooled}", ub["E1"]),
        (r"EMBER2024 ResMLP ($\beta=5\%, \Delta=7,30$\,d)", ub["E1_resmlp_robustness"]),
        (r"BODMAS E5 ($\beta=1\%, \Delta=7$\,d)", ub["E5"]["by_config"]["BODMAS_b0.01_d7"]),
        (r"BODMAS E5 ($\beta=5\%, \Delta=7$\,d)", ub["E5"]["by_config"]["BODMAS_b0.05_d7"]),
        (r"\textbf{BODMAS E5 Pooled}", ub["E5"]),
    ]
    for lbl, r in rows_t1:
        if "Pooled" in lbl:
            t1.append(r"\midrule")
        au, at = r["allow_upper_med"], r["allow_true_med"]
        bu, bt = r["block_upper_med"], r["block_true_med"]
        t1.append(
            f"{lbl} & {r['n_cohort_weeks']} & {au:.2f} & {at:.2f} & {bu:.2f} & {bt:.2f} & {au/1.0:.1f}$\\times$ & {bu/2.0:.1f}$\\times$ \\\\"
        )
    t1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT_DIR / "tab1_coverage_precision.tex").write_text("\n".join(t1) + "\n")

    t2 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Equal-budget weekly-paired comparison of \texttt{DeCon-Triage} against \texttt{Sliding-Retrain-LGBM (Weekly)} across all 12 primary settings $\times 5$ seeds ($60$ paired runs total). \texttt{DeCon-Triage} incurs higher automated disposition error in $60/60$ pairs ($30/30$ EMBER2024, $30/30$ BODMAS) and lower malicious error capture ($\mathrm{MEC}_w$) in $59/60$ pairs ($30/30$ EMBER2024, $29/30$ BODMAS). Ranges show min--max paired differences across seeds 42--46.}",
        r"\label{tab:paired_retrain}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}lcrrrrrrrc@{}}",
        r"\toprule",
        r"Dataset ($\beta, \Delta$) & $B_{\mathrm{cap}}$ & DeCon Err (\%) & Retrain Err (\%) & $\Delta$ Err (pp, [min, max]) & DeCon $\mathrm{MEC}_w$ & Retrain $\mathrm{MEC}_w$ & $\Delta\,\mathrm{MEC}_w$ (pp, [min, max]) & Higher / Lower \\",
        r"\midrule",
    ]
    for blk_name, ds_lbl in (("E1", "EMBER2024"), ("E5", "BODMAS")):
        for r in d["paired_vs_retrain"][blk_name]:
            k = r["key"]
            b_pct = int(round(k[3] * 100))
            dl = k[4]
            t2.append(
                f"{ds_lbl} ({b_pct}\\%, {dl}\\,d) & {r['blind_cap']} & "
                f"{r['decon_ar_mean']:.3f} & {r['retrain_ar_mean']:.3f} & "
                f"+{r['ar_diff_mean']:.3f} [{r['ar_diff_min']:.3f}, {r['ar_diff_max']:.3f}] & "
                f"{r['decon_mec_mean']:.3f} & {r['retrain_mec_mean']:.3f} & "
                f"{r['mec_diff_mean']:.3f} [{r['mec_diff_min']:.3f}, {r['mec_diff_max']:.3f}] & "
                f"{r['ar_higher_count']}/5 \\,|\\, {r['mec_lower_count']}/5 \\\\"
            )
        if blk_name == "E1":
            t2.append(r"\midrule")
    t2 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT_DIR / "tab2_paired_retrain.tex").write_text("\n".join(t2) + "\n")

    b_em = d["all_baselines_means"]["E1|lightgbm|EMBER2024|0.05|7|baseline_clean"]
    b_bo = d["all_baselines_means"]["E5|lightgbm|BODMAS|0.05|7|baseline_clean"]
    b_ml = d["all_baselines_means"]["E1_resmlp_robustness|resmlp|EMBER2024|0.05|7|baseline_clean"]
    methods = [
        "DeCon-Triage",
        "Sliding-Retrain-LGBM (Weekly)",
        "C-GUARD-Style",
        "OCPQ-Adapt",
        "Aurora-PE",
        "ExAUL-Adapt-Visible",
        "ExAUL-Adapt-Oracle",
        "MADCAT-Causal-PE",
        "Static-Cal-EMBER (2611.24474)",
        "CA-OCRC-StrongAdapt-DR",
        "CA-OCRC-StrongAdapt-HT/IPW",
        "tau-DACI-Adapt",
        "tau-DACI-Full",
        "FIFO-Queue-No-Drift",
    ]
    t3 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Complete equal-budget comparator matrix (5-seed means at $\beta=5\%, \Delta=7$\,d) across \texttt{EMBER2024} (LightGBM), \texttt{BODMAS} (LightGBM), and \texttt{EMBER2024} external \texttt{ResMLP} robustness track. Static and non-auditing triage baselines (\texttt{Sliding-Retrain}, \texttt{C-GUARD-Style}, \texttt{OCPQ-Adapt}, \texttt{Aurora-PE}) consistently achieve lower automated error and higher $\mathrm{MEC}_w$ than \texttt{DeCon-Triage} because they avoid reserving audit strata and online risk-controller conservatism.}",
        r"\label{tab:all_baselines}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{EMBER2024 LightGBM (5\%, 7\,d)} & \multicolumn{3}{c}{BODMAS LightGBM (5\%, 7\,d)} & \multicolumn{3}{c}{EMBER2024 ResMLP (5\%, 7\,d)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"Method & Err (\%) & FOR (\%) & FDR (\%) & $\mathrm{MEC}_w$ (\%) & Err (\%) & FOR (\%) & $\mathrm{MEC}_w$ (\%) & Err (\%) & FOR (\%) & $\mathrm{MEC}_w$ (\%) \\",
        r"\midrule",
    ]
    display_map = {
        "Static-Cal-EMBER (2611.24474)": "Static-Cal-EMBER",
        "tau-DACI-Adapt": r"$\tau$-DACI-Adapt",
        "tau-DACI-Full": r"$\tau$-DACI-Full",
    }
    for m in methods:
        e = b_em[m]
        bo = b_bo[m]
        ml = b_ml.get(m)
        if ml is None:
            ml_str = "--- & --- & ---"
        else:
            ml_str = f"{ml['auto_err']:.3f} & {ml['FOR']:.3f} & {ml['MEC_w']:.3f}"
        m_disp = display_map.get(m, esc(m))
        t3.append(
            f"{m_disp} & {e['auto_err']:.3f} & {e['FOR']:.3f} & {e['FDR']:.3f} & {e['MEC_w']:.3f} & "
            f"{bo['auto_err']:.3f} & {bo['FOR']:.3f} & {bo['MEC_w']:.3f} & {ml_str} \\\\"
        )
    t3 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT_DIR / "tab3_all_baselines.tex").write_text("\n".join(t3) + "\n")

    e3_rows = [
        (r"$\beta=1\%, \Delta=7$\,d", "E1|lightgbm|EMBER2024|0.01|7|baseline_clean", "E3|lightgbm|EMBER2024|0.01|7|baseline_clean", 182, 137, 45),
        (r"$\beta=1\%, \Delta=30$\,d", "E1|lightgbm|EMBER2024|0.01|30|baseline_clean", "E3|lightgbm|EMBER2024|0.01|30|baseline_clean", 182, 137, 45),
        (r"$\beta=5\%, \Delta=7$\,d", "E1|lightgbm|EMBER2024|0.05|7|baseline_clean", "E3|lightgbm|EMBER2024|0.05|7|baseline_clean", 911, 684, 227),
        (r"$\beta=5\%, \Delta=30$\,d", "E1|lightgbm|EMBER2024|0.05|30|baseline_clean", "E3|lightgbm|EMBER2024|0.05|30|baseline_clean", 911, 684, 227),
    ]
    t4 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{E3 controlled ablation on \texttt{EMBER2024} isolating the coupled cost of the audit + controller design (5-seed means). Critically, \texttt{DeCon Full} and \texttt{No-Audit-Strata} share the \emph{exact same} weekly blind triage quota $B_{\mathrm{tri}}$ ($137$ at $1\%$, $684$ at $5\%$): removed audit tickets ($45$ or $227$) are \emph{not} reallocated to triage, while \texttt{No-Audit-Strata} simultaneously lowers initial controller risk anchors $R_{\mathrm{cal}}$ to $[0.0000, 0.00044]$ and removes stratum feedback. Hence the $5.22\times$ $\mathrm{MEC}_w$ jump ($0.416\% \to 2.172\%$) reflects the coupled audit-and-controller design cost, not isolated mechanical budget crowding-out.}",
        r"\label{tab:e3_coupled}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrrrrrrl@{}}",
        r"\toprule",
        r"Setting & Variant & $B_{\mathrm{tri}}$/wk & Paid Draws (18w) & Ops Tkt (18w) & Err (\%) & $\mathrm{MEC}_w$ (\%) & $\mathrm{BRW}_w$ (\%) & Seed-42 $R_{\mathrm{cal}}$ [Allow, Block] \\",
        r"\midrule",
    ]
    paired_lookup = {tuple(r["key"]): r for r in d["paired_vs_retrain"]["E1"]}
    for s_lbl, e1k, e3k, bcap, btri, baud in e3_rows:
        parts = e1k.split("|")
        pkey = ("E1", "lightgbm", "EMBER2024", float(parts[3]), int(parts[4]), "baseline_clean")
        pr = paired_lookup[pkey]
        full = d["all_baselines_means"][e1k]["DeCon-Triage"]
        ab = d["e3_ablations"][e3k]
        rc_full = pr["R_cal_s42"]
        t4.append(
            f"{s_lbl} & DeCon-Triage (Full) & {btri} & {pr['paid_draws_s42']:,} & {pr['operational_tickets_s42']:,} & "
            f"{full['auto_err']:.3f} & {full['MEC_w']:.3f} & {full['BRW_w']:.3f} & [{rc_full[0]:.5f}, {rc_full[1]:.5f}] \\\\"
        )
        for vname, short in (("No-Audit-Strata", "No-Audit-Strata"), ("No-Inflight-Controller-2a", "No-Inflight-2a (Unadj.)"), ("No-Inflight-Controller-2b", "No-Inflight-2b (Pess.)")):
            v = ab[vname]
            rc = v["R_cal_s42"]
            t4.append(
                f" & {short} & {btri} & {v['paid_draws_s42']:,} & {v['operational_tickets_s42']:,} & "
                f"{v['auto_err']:.3f} & {v['MEC_w']:.3f} & {v['BRW_w']:.3f} & [{rc[0]:.5f}, {rc[1]:.5f}] \\\\"
            )
        if s_lbl != e3_rows[-1][0]:
            t4.append(r"\midrule")
    t4 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT_DIR / "tab4_e3_coupled.tex").write_text("\n".join(t4) + "\n")

    ts1 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Complete 30-configuration H3 evaluation (24 \texttt{EMBER2024} prediction configurations + 6 \texttt{BODMAS} replay configurations, 5 seeds each). On \texttt{EMBER2024}, $22/24$ configurations improve drifting unseen-family capture over \texttt{FIFO-Queue-No-Drift}, yet $24/24$ exceed the $2\times$ packed-benign deferral limit (config-pooled $2.52\times$--$3.23\times$; per-seed $2.03\times$--$3.39\times$, median $3.13\times$), resulting in $0/120$ joint per-seed passes.}",
        r"\label{tab:supp_h3_full}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}lllrrrrrr@{}}",
        r"\toprule",
        r"Track & Dataset ($\beta, \Delta$) & Regime & $n_{\mathrm{du}}$ & DeCon $\mathrm{MEC}_{\mathrm{du}}$ & FIFO $\mathrm{MEC}_{\mathrm{du}}$ & Gain (pp) & Packer Ratio & Joint Pass \\",
        r"\midrule",
    ]
    for h in d["h3_by_config"]:
        k = h["key"]
        ds_b = f"{k[2]} ({int(round(k[3]*100))}\\%, {esc(str(k[4]))})"
        pr_str = f"{h['packed_ratio']:.2f}$\\times$" if h["packed_ratio"] is not None else "N/A"
        ts1.append(
            f"{esc(k[0])} ({k[1]}) & {ds_b} & {esc(k[5])} & {h['n_du']} & "
            f"{h['MEC_DeCon_pct']:.2f}\\% & {h['MEC_FIFO_pct']:.2f}\\% & {h['gain_pp']:+.2f} & {pr_str} & FAIL \\\\"
        )
    ts1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT_DIR / "tabs1_h3_full.tex").write_text("\n".join(ts1) + "\n")

    print("Exported all Paper 3 LaTeX tables cleanly to", OUT_DIR)


if __name__ == "__main__":
    main()
