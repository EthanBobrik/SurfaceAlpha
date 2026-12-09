"""
V7: the final verdict of each of the six hypotheses.

Each probe gives its hypothesis a verdict with the Bonferroni-corrected p-value,
which is what the gates needed while tests were still to come. Once every test is
in, the pre-registered correction is Holm over the six, a hypothesis that was not
run counting as p = 1. This script reads the saved reports, applies it and writes
runs/v7/verdicts.json.

The two gates (runs/v7/preregistration.json):
    H5, the network at 5 days, runs unless H2 is NO GAIN
    H6, the ranking model, runs only if H4 is KEPT with the Bonferroni value

Usage:
    python scripts/v7_verdicts.py
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.evaluation.verdict import KEPT, NO_GAIN, final_verdicts
from volregime.utils import ledger

SOURCES = {"H1": "probe_horizons_h5", "H2": "probe_horizons_h5", "H3": "probe_flow", "H4": "probe_flow"}
ORDER = ["H1", "H2", "H3", "H4", "H5", "H6"]


def family(tested: dict[str, dict]) -> tuple[dict[str, dict | None], dict[str, str]]:
    """
    The six assessments in order, None for a hypothesis its gate kept from running.

    Args:
        tested: hypothesis -> assessment with its Bonferroni `verdict`; H1 to H4 always, H5 and H6 when run

    Returns:
        (hypothesis -> assessment or None, closed gate -> the reason it is closed)
    """
    missing = [name for name in SOURCES if name not in tested]
    if missing:
        raise ValueError(f"No result for {', '.join(missing)}: run its probe first.")
    closed = {}
    if tested["H2"]["verdict"] == NO_GAIN:
        closed["H5"] = "H2 is NO GAIN: the shape of the surface adds nothing at 5 days, so the network was not retrained."
    if tested["H4"]["verdict"] != KEPT:
        closed["H6"] = f"H4 is {tested['H4']['verdict']}, not KEPT: with no new information the ranking model was not run."
    out = {}
    for name in ORDER:
        if name in closed:
            out[name] = None
        elif name not in tested:
            raise ValueError(f"The gate of {name} is open but there is no result for it.")
        else:
            out[name] = tested[name]
    return out, closed


def main():
    parser = argparse.ArgumentParser(description="V7: final verdicts, Holm-corrected over the six hypotheses")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs" / "v7"))
    parser.add_argument("--check", action="store_true", help="Nothing is written to the ledger")
    args = parser.parse_args()
    runs = Path(args.runs_dir)

    tested, questions = {}, {}
    for name, folder in SOURCES.items():
        with open(runs / folder / "report.json") as f:
            result = json.load(f)["hypotheses"][name]
        tested[name] = result["primary"]
        questions[name] = {"question": result["question"], "horizon": result["horizon"], "rows": result["rows"],
                           "candidate": result["candidate"], "reference": result["reference"]}

    assessments, closed = family(tested)
    final = final_verdicts(assessments)
    out = {"correction": "Holm over the six hypotheses; one that was not run counts as p = 1.",
           "hypotheses": {name: {**questions.get(name, {}), **final[name], **({"not_run_because": closed[name]} if name in closed else {})}
                          for name in ORDER}}
    with open(runs / "verdicts.json", "w") as f:
        json.dump(out, f, indent=2)

    for name in ORDER:
        row = final[name]
        if name in closed:
            print(f"{name}: NOT RUN. {closed[name]}")
        else:
            print(f"{name}: gain {row['gain']:+.4f} (se {row['se']:.4f}), floor {row['floor']:.4f}, p {row['p']:.4f}, Holm {row['p_holm']:.4f} -> {row['verdict']}")
    if not args.check:
        ledger.record(runs / "ledger.json", {
            "name": "final verdicts", "hypothesis": "all",
            "what": "Holm correction over the six hypotheses once every test was in; H5 and H6 were not run and count as p = 1.",
            "numbers": {name: {"p_holm": final[name]["p_holm"], "verdict": final[name]["verdict"]} for name in ORDER},
            "verdict": ", ".join(f"{name} {final[name]['verdict']}" for name in ORDER)})
    print(f"Saved: {runs}/verdicts.json")


if __name__ == "__main__":
    main()
