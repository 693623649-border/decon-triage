from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "manuscript" / "DECON_PAPER.tex"
SUPP = ROOT / "manuscript" / "DECON_SUPPLEMENT.tex"
BIB = ROOT / "manuscript" / "references.bib"
DATA = ROOT / "manuscript" / "data" / "paper3_frozen_tables.json"
HIGHLIGHTS = ROOT / "manuscript" / "highlights.txt"


def main() -> None:
    tex = TEX.read_text()
    supp = SUPP.read_text()
    bib = BIB.read_text()
    d = json.load(DATA.open())

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_keys = set()
    for match in re.findall(r"\\cite\{([^}]+)\}", tex + "\n" + supp):
        for k in match.split(","):
            cited_keys.add(k.strip())
    missing = cited_keys - bib_keys
    unused = bib_keys - cited_keys
    print(
        f"BibTeX keys={len(bib_keys)}, cited={len(cited_keys)}, missing={missing}, unused={unused}"
    )
    assert not missing, f"Missing BibTeX keys: {missing}"
    assert not unused, f"Unused BibTeX keys: {unused}"

    hl_lines = [
        ln.lstrip("- ").strip()
        for ln in HIGHLIGHTS.read_text().splitlines()
        if ln.strip()
    ]
    for ln in hl_lines:
        print(f"Highlight ({len(ln):2d} chars): {ln}")
        assert len(ln) <= 85, f"Highlight exceeds 85 chars: {ln}"

    ub = d["day30_upper_bounds"]
    assert abs(ub["E1"]["allow_upper_med"] - 33.04) < 0.01 and "33.04\\%" in tex
    assert abs(ub["E1"]["block_upper_med"] - 34.00) < 0.01 and "34.00\\%" in tex
    assert abs(ub["E5"]["allow_upper_med"] - 69.61) < 0.01 and "69.61\\%" in tex
    assert abs(ub["E5"]["block_upper_med"] - 71.96) < 0.01 and "71.96\\%" in tex
    assert (
        abs(ub["E1_resmlp_robustness"]["allow_upper_med"] - 20.44) < 0.01
        and "20.44\\%" in tex
    )
    assert (
        abs(ub["E1_resmlp_robustness"]["block_upper_med"] - 24.44) < 0.01
        and "24.44\\%" in tex
    )

    e1_higher = sum(r["ar_higher_count"] for r in d["paired_vs_retrain"]["E1"])
    e5_higher = sum(r["ar_higher_count"] for r in d["paired_vs_retrain"]["E5"])
    e1_lower = sum(r["mec_lower_count"] for r in d["paired_vs_retrain"]["E1"])
    e5_lower = sum(r["mec_lower_count"] for r in d["paired_vs_retrain"]["E5"])
    assert (e1_higher, e5_higher, e1_lower, e5_lower) == (30, 30, 30, 29)
    assert "60/60" in tex and "59/60" in tex

    assert "684" in tex and "227" in tex and "5.22\\times" in tex
    assert "3.630\\%" in tex and "3.054\\%" in tex
    assert "0.416\\%" in tex and "2.172\\%" in tex
    assert "0.00044" in tex

    h3s = d["h3_per_seed_summary"]
    assert (
        h3s["config_gain_pos"] == 22
        and h3s["config_total_ember"] == 24
        and h3s["joint_pass"] == 0
    )
    assert "22/24" in tex and "24/24" in tex and "0/120" in tex
    assert "68/68" in tex
    assert (
        "1/3" in tex
        and "2/3" in tex
        and "0/14" in tex
        and "0/16" in tex
        and "4/24" in tex
    )

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    assert m_abs is not None, "Missing abstract environment"
    abs_raw = m_abs.group(1)
    abs_no_math = re.sub(r"\$[^$]+\$", " ", abs_raw)
    abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", abs_no_math)
    abs_clean = re.sub(r"\\[a-zA-Z]+", " ", abs_clean)
    abs_words_alpha = len(re.findall(r"[A-Za-z]+", abs_clean))
    abs_words_ws = len(abs_raw.split())
    print(
        f"Abstract words: stripped_alpha={abs_words_alpha}, raw_ws={abs_words_ws} (target 180-220)"
    )
    assert 180 <= abs_words_alpha <= 220 and 180 <= abs_words_ws <= 220, (
        f"Paper 3 abstract outside 180-220 word target: alpha={abs_words_alpha}, ws={abs_words_ws}"
    )
    assert "fig0_framework_architecture.pdf" in tex, (
        "Missing new Fig 1 framework diagram"
    )
    assert "figs1_feedback_timeline.pdf" in supp, (
        "Missing new Fig S1 feedback timeline diagram"
    )
    assert "5 \\times 172" in tex and "5 \\times 149" in tex, (
        "Missing cumulative H3 denominators"
    )
    assert "Seed-42 illustrative" in tex and "5-seed mean rates" in tex, (
        "Missing E3 figure mean vs seed-42 distinction"
    )
    tab1_tex = (
        ROOT / "manuscript" / "tables" / "tab1_coverage_precision.tex"
    ).read_text()
    assert "wider than" not in tex.lower(), (
        "Do not conflate U/target multiples with interval width"
    )
    assert "wider than" not in tab1_tex.lower(), (
        "Do not conflate U/target multiples with interval width in Table 1"
    )
    assert "upper-bound width" not in tex.lower(), (
        "Distinguish upper confidence bound U from two-sided interval width"
    )
    assert "requires both" not in tex.lower(), (
        "Frame E3 remaining gap as a testable hypothesis"
    )
    assert "37.99" in tex and "39.63" in tex
    assert "Statements and Declarations" in tex
    assert "16$ stress regimes" not in tex, (
        "Distinguish 8 mechanisms x 2 budgets = 16 stress configurations"
    )
    assert "t_{\\mathrm{admit}} + \\Delta" in tex, (
        "Clarify per-ticket t_admit + Delta delay origin in main paper"
    )
    assert "Day~37" in supp and "t_{\\mathrm{close}} + 30" in supp, (
        "Align Supplement Fig S1 checkpoint to Day 37 (t_close + 30 d)"
    )
    assert "github.com/693623649-border/paper3-decon-triage" in tex, (
        "Record actual private repository and access policy"
    )

    print(
        "PAPER 3 AUDIT PASSED (0 missing/unused citations, 0 numeric discrepancies, all Review v3+v4+v5+v6 checks verified)."
    )


if __name__ == "__main__":
    main()
