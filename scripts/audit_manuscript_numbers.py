#!/usr/bin/env python3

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
    print(f"BibTeX keys={len(bib_keys)}, cited={len(cited_keys)}, missing={missing}, unused={unused}")
    assert not missing, f"Missing BibTeX keys: {missing}"
    assert not unused, f"Unused BibTeX keys: {unused}"

    hl_lines = [ln.lstrip("- ").strip() for ln in HIGHLIGHTS.read_text().splitlines() if ln.strip()]
    for ln in hl_lines:
        print(f"Highlight ({len(ln):2d} chars): {ln}")
        assert len(ln) <= 85, f"Highlight exceeds 85 chars: {ln}"

    ub = d["day30_upper_bounds"]
    assert abs(ub["E1"]["allow_upper_med"] - 33.04) < 0.01 and "33.04\\%" in tex
    assert abs(ub["E1"]["block_upper_med"] - 34.00) < 0.01 and "34.00\\%" in tex
    assert abs(ub["E5"]["allow_upper_med"] - 69.61) < 0.01 and "69.61\\%" in tex
    assert abs(ub["E5"]["block_upper_med"] - 71.96) < 0.01 and "71.96\\%" in tex
    assert abs(ub["E1_resmlp_robustness"]["allow_upper_med"] - 20.44) < 0.01 and "20.44\\%" in tex
    assert abs(ub["E1_resmlp_robustness"]["block_upper_med"] - 24.44) < 0.01 and "24.44\\%" in tex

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
    assert h3s["config_gain_pos"] == 22 and h3s["config_total_ember"] == 24 and h3s["joint_pass"] == 0
    assert "22/24" in tex and "24/24" in tex and "0/120" in tex
    assert "68/68" in tex
    assert "1/3" in tex and "2/3" in tex and "0/14" in tex and "0/16" in tex and "4/24" in tex

    tab1_tex = (ROOT / "manuscript" / "tables" / "tab1_coverage_precision.tex").read_text()
    assert "wider than" not in tex.lower(), "Do not conflate U/target multiples with interval width"
    assert "wider than" not in tab1_tex.lower(), "Do not conflate U/target multiples with interval width in Table 1"
    assert "upper-bound width" not in tex.lower(), "Distinguish upper confidence bound U from two-sided interval width"
    assert "requires both" not in tex.lower(), "Frame E3 remaining gap as a testable hypothesis"
    assert "37.99" in tex and "39.63" in tex
    assert "Statements and Declarations" in tex

    print("PAPER 3 AUDIT PASSED (0 missing/unused citations, 0 numeric discrepancies, all Review v3+v4 errata verified).")


if __name__ == "__main__":
    main()
