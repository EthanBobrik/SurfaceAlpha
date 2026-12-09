"""
V7: check every number in reports/V7_Research_Report.md against the saved results.

Each fact below is (where it comes from, the value, how the report prints it). The
script formats the value and looks for that exact text in the report. A number that
was typed by hand and has drifted from its JSON file fails here.

Usage:
    python scripts/check_v7_report.py
"""

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "V7_Research_Report.md"
V7 = ROOT / "runs" / "v7"
HOLDOUT = ROOT / "runs" / "liquid_core_v7_holdout"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _minus(text: str) -> str:
    """The report writes negative numbers with a real minus sign."""
    return text.replace("-", "−")


def facts() -> list[tuple[str, str]]:
    """(source, text the report must contain) for every number the report takes from a result file."""
    out = []

    def add(source: str, value, fmt: str, template: str = "{}", line: str | None = None):
        out.append((source, template.format(_minus(format(value, fmt))), line))

    verdicts = _load(V7 / "verdicts.json")["hypotheses"]
    for name in ("H1", "H2", "H3", "H4"):
        row = verdicts[name]
        label = f"| {name} |"
        add(f"verdicts {name} rows", row["rows"], ",d", "| {} |", line=label)
        add(f"verdicts {name} gain (se)", row["gain"], ".4f", "{} (" + format(row["se"], ".4f") + ")", line=label)
        bound, floor = (_minus(format(row[key], ".4f")) for key in ("upper_bound", "floor"))
        out.append((f"verdicts {name} row end", f"| {bound} | {floor} | {row['folds_better']} | {row['verdict']} |", label))
        out.append((f"verdicts {name} verdict in every {name} row", row["verdict"], label, True))
    add("verdicts H1 p and holm", verdicts["H1"]["p"], ".3f", "| {} | " + format(verdicts["H1"]["p_holm"], ".3f") + " |", line="| H1 |")
    add("conclusions H1 Holm p", verdicts["H1"]["p_holm"], ".3f", "(Holm p {})")
    add("verdicts H1 ex covid", verdicts["H1"]["ex_covid"], ".4f")
    add("verdicts H1 halves", verdicts["H1"]["first_half"], ".4f", "{} and " + format(verdicts["H1"]["second_half"], ".4f"))
    add("verdicts H4 halves", verdicts["H4"]["first_half"], ".4f")
    add("verdicts H4 second half", verdicts["H4"]["second_half"], ".4f")
    add("verdicts H4 p", verdicts["H4"]["p"], ".2f", "p = {}")

    horizons = _load(V7 / "probe_horizons_h5" / "report.json")["hypotheses"]
    h1 = horizons["H1"]
    add("H1 implied vol over HAR at 5 days", h1["implied_vol_gain_over_har"], ".3f")
    single = h1["level_choice"]["single_constant"]
    add("H1 single constant p", single["p"], ".4f", "p = {}")
    add("H1 single constant corrected", single["p_bonferroni"], ".3f", "the correction ({})")
    add("conclusions H1 single constant corrected", single["p_bonferroni"], ".3f", "KEPT ({})")
    price_only = dict(h1["descriptive"])["har_earn+static vs har+static"] if isinstance(h1["descriptive"], list) else h1["descriptive"]["har_earn+static vs har+static"]
    add("H1 flags on a price-only model", price_only["gain"], ".3f")
    skewfly = dict(horizons["H2"]["descriptive"])["har_iv_skewfly+static vs har_iv+static"] if isinstance(horizons["H2"]["descriptive"], list) \
        else horizons["H2"]["descriptive"]["har_iv_skewfly+static vs har_iv+static"]
    add("H2 skew and butterfly only", skewfly["gain"], ".4f")

    flow = _load(V7 / "probe_flow" / "report.json")
    h3 = flow["hypotheses"]["H3"]
    for model in ("har+static", "har_iv+static", "har_iv_earn+static", "har_iv_iv7+static", "har_iv_iv7_earn+static"):
        add(f"H3 table {model}", h3["table"][model]["qlike"], ".4f")
    iv7 = h3["descriptive"]["har_iv_iv7+static vs har_iv+static"]
    add("H3 7-day implied vol gain", iv7["gain"], ".4f", "{} (s.e. " + format(iv7["se"], ".4f"))
    add("H3 7-day implied vol ex covid", iv7["ex_covid"], ".4f")
    add("H3 7-day implied vol halves", iv7["first_half"], ".4f", "{} and " + format(iv7["second_half"], ".4f"))
    out.append(("H3 7-day implied vol folds", f"better in {iv7['folds_better'].replace('/', ' of ')} folds"))
    add("summary 7-day implied vol gain", iv7["gain"], ".3f", "improves the forecast by {} in QLIKE")
    out.append(("summary 7-day implied vol folds", f"({iv7['folds_better'].replace('/', ' of ')} folds, "))
    add("share of rows with a 7-day implied vol", 100 * flow["share_of_development_rows_with_feature"]["log_iv7"], ".1f", "{}%")
    choice = flow["hypotheses"]["H4"]["horizon_choice"]["gain_on_earlier_windows"]
    add("H4 earlier windows at 5 days", choice["5"], ".4f")
    add("H4 earlier windows at 21 days", choice["21"], ".4f")

    split = _load(V7 / "probe_flow" / "iv7_gain_split.json")
    ahead, none = split["earnings in the next 5 days"], split["no earnings in the next 5 days"]
    add("split share of rows", 100 * ahead["share_of_rows"], ".1f", "{}%")
    add("split share of gain", 100 * ahead["share_of_iv7_gain"], ".0f", "{}%")
    add("split iv7 on earnings rows", ahead["mean_gain_iv7_per_row"], ".3f")
    add("split flags on earnings rows", ahead["mean_gain_flags_per_row"], ".3f")
    add("split iv7 on other rows", none["mean_gain_iv7_per_row"], ".3f")
    add("split flags on other rows", none["mean_gain_flags_per_row"], ".3f")

    power = _load(V7 / "power.json")
    for label in ("implied vol over HAR", "level constant", "earnings flags, price-only model"):
        row = power["detection_21d"][label]
        add(f"power {label}", row["gain"], ".3f", "| {} | " + format(row["detectable"], ".3f") + " | " + format(row["detectable_corrected"], ".3f") + " |")
    row = power["detection_21d"]["earnings flags on top of implied vol"]
    add("power flags on top of implied vol", row["gain"], ".3f", "| {} | " + format(row["detectable"], ".4f") + " | " + format(row["detectable_corrected"], ".4f") + " |")
    for label, name in (("G1 anchor vs level-adjusted HAR-RV", "G1 anchor vs level-adjusted HAR-RV"), ("G1 anchor vs level-adjusted HAR-RV (mean difference removed)", "G1 with no effect"),
                        ("G2 level constant on HAR + implied vol", "G2 level constant on HAR + implied vol"), ("G2 level constant on HAR + implied vol (mean difference removed)", "G2 with no effect"),
                        ("known null: network vs its anchor", "Known null: network vs its anchor")):
        rule = power["three_fold_rule"][label]
        out.append((f"three-fold rule {label}", f"| {name} | {rule['CONFIRMED']:.0%} | {rule['CONSISTENT']:.0%} | {rule['NOT CONFIRMED']:.0%} |"))

    band = _load(V7 / "breakeven.json")
    add("break-even trades", band["trades"], ",d")
    for level, row in (("medium", "| **Medium"), ("high", "| High")):
        values = sorted((band["break_even"]["blend"][level], band["break_even"]["noise"][level]))
        assert format(values[0], ".2f") == format(values[1], ".2f"), f"the two break-even estimates at {level} cost no longer round to one number"
        add(f"break-even {level}", values[0], ".2f", line=row)
    values = sorted((band["break_even"]["blend"]["low"], band["break_even"]["noise"]["low"]))
    out.append(("break-even low", f"{values[0]:.2f} to {values[1]:.2f}"))
    # break_even returns the lowest point tried when that point already pays: then there is no break-even, only "below".
    lowest = [min(band[way].values(), key=lambda point: point["rank_ic"]) for way in ("blend", "noise")]
    assert all(point["none"] >= 0 for point in lowest), "at no cost the lowest forecast tried no longer covers costs"
    add("break-even none", math.ceil(100 * min(point["rank_ic"] for point in lowest)) / 100, ".2f", "below {} (every forecast tried covers it)")
    add("anchor rank IC", band["forecasts"]["v6_anchor"]["rank_ic"], ".3f", "rank IC is {}")
    add("HAR-RV rank IC", band["forecasts"]["har_rv"]["rank_ic"], ".3f", "HAR-RV's {}")
    add("model rank IC", band["forecasts"]["v6_model"]["rank_ic"], ".3f", "the V6 model's {}")

    tail = _load(V7 / "tail_head.json")
    add("tail event rate", 100 * tail["tail_event_rate"], ".1f", "{}%")
    for column in ("rv_pred", "tail_prob", "rv_anchor"):
        add(f"tail AUC {column}", tail["auc"][column]["pooled"], ".3f", "{} " + ("pooled " if column == "rv_pred" else "") + "and " + format(tail["auc"][column]["mean_per_fold"], ".3f"))

    bridge = _load(V7 / "bridge.json")
    add("bridge symbol-days", bridge["second_minus_first"]["symbol_days"], "d")
    add("bridge mean difference", bridge["second_minus_first"]["mean_difference"], ".4f")
    add("bridge mean absolute difference", bridge["second_minus_first"]["mean_absolute_difference"], ".4f")
    add("bridge share within tolerance", 100 * bridge["second_minus_first"]["share_within_tolerance"], ".0f", "{}%")
    add("bridge thinning effect", bridge["first_thinned_minus_first_whole"]["mean_absolute_difference"], ".4f")
    add("bridge share of second-source expiries kept", 100 * bridge["share_of_second_source_expiries_kept_by_the_rule"], ".1f", "{}%")

    if (HOLDOUT / "freeze.json").exists():
        frozen = _load(HOLDOUT / "freeze.json")
        for name, claim in frozen["claims"].items():
            dev = claim["development"]
            add(f"freeze {name} development gain", dev["gain"], ".4f", "{} (s.e. " + format(dev["se"], ".4f"), line=f"| {name} |")
            out.append((f"freeze {name} folds", dev["folds_better"].replace("/", " of "), f"| {name} |"))
            if name == "G2":
                add(f"freeze {name} development p", dev["p"], ".4f")
            for kind in ("as_is", "if_no_effect"):
                rule = claim["three_fold_rule_on_development"][kind]
                out.append((f"freeze {name} rule {kind}", f"{rule['CONFIRMED']:.0%} | {rule['CONSISTENT']:.0%} | {rule['NOT CONFIRMED']:.0%} |",
                            f"| {name} as it is |" if kind == "as_is" else f"| {name} with no effect |"))
        for fold, start, end in frozen["calendar"]["folds"]:
            out.append((f"freeze fold {fold}", f"| {fold} | {start} to {end} |"))
        out.append(("freeze prices to", frozen["calendar"]["prices_to"]))
        on_disk = frozen["coverage_rule"]["measured_on_the_second_source_days_on_disk"]
        out.append(("freeze missing symbol-days on disk", f"{on_disk['missing']} of {on_disk['symbol_days']} symbol-days"))
        add("freeze share missing on disk", 100 * on_disk["share_missing"], ".1f", "({}%)")
        add("freeze most missing allowed", 100 * frozen["coverage_rule"]["most_symbol_days_missing"], ".0f", "more than {}%")
        add("freeze price tolerance", frozen["price_tolerance"], "g", "more than {} in log return")
        out.append(("freeze deviations", f"\n{frozen['deviations']}. **"))
        out.append(("freeze date", f"Frozen on {frozen['frozen_at'][:10]}"))
    if (HOLDOUT / "result.json").exists():
        result = _load(HOLDOUT / "result.json")
        for name, row in result["claims"].items():
            add(f"result {name} QLIKE", row["qlike_candidate"], ".4f", "{} | " + _minus(format(row["qlike_reference"], ".4f")), line=f"| {name} |")
            add(f"result {name} gain", row["gain"], "+.4f", line=f"| {name} |")
            dm, critical = _minus(format(row["dm_stat"], ".2f")), format(row["critical_value"], ".2f")
            out.append((f"result {name} row end", f"| {dm} | {critical} | {row['folds_better']} | {row['outcome']} |", f"| {name} |"))
            out.append((f"result {name} reading", f"**{name} is {row['outcome'].lower()}"))
        for fold, start, end in result["folds"]:
            out.append((f"result fold {fold}", f"{start} to {end}"))
        cover = result["coverage"]
        out.append(("result symbol-days scored", f"{cover['scored']:,} of {cover['symbol_days']:,} fold symbol-days"))
        add("result share missing", 100 * cover["share_missing"], ".1f", "({}% missing)")
        out.append(("result single missing symbol-days", f"{len(cover['missing']) - 12 * len(cover['days_without_any_row'])} single symbol-days"))
        out.append(("result days scored", f"{result['claims']['G1']['days']} of 189 fold days"))
        out.append(("result price overlap", f"{result['prices']['overlap_days']} shared symbol-days"))
        out.append(("result attempt", f"on attempt {result['attempt']}"))
        gaps = cover["days_without_any_row"]
        out.append(("result gap days", f"{gaps[0]}, " + ", ".join(day[5:] for day in gaps[1:-1]) + f" and {gaps[-1][5:]}"))

    entries = _load(V7 / "ledger.json")
    out.append(("ledger entries", f"{len(entries)} entries"))
    return out


def found(text: str, report: str) -> bool:
    """`text` is in `report` as whole numbers: 0.012 is not found inside 0.0120, −0.012 or 1,012."""
    pattern = re.escape(text)
    if text[0].isdigit():
        pattern = r"(?<![\d.,−])" + pattern
    if text[-1].isdigit():
        pattern += r"(?!\.?\d)"
    return re.search(pattern, report) is not None


def holds(fact: tuple, report: str) -> bool:
    """
    (source, text): text is somewhere in the report. (source, text, line): in a row that starts with `line`
    (None: anywhere). (source, text, line, True): in every row that starts with `line`.
    """
    _, text, *where = fact
    line, every = (where + [None, False])[:2]
    if line is None:
        return found(text, report)
    rows = [row for row in report.splitlines() if row.startswith(line)]
    return bool(rows) and (all if every else any)(found(text, row) for row in rows)


def main() -> int:
    report = REPORT.read_text()
    every = facts()
    missing = [fact[:2] for fact in every if not holds(fact, report)]
    for source, text in missing:
        print(f"NOT IN THE REPORT  {source}: {text!r}")
    print(f"{len(every) - len(missing)} of {len(every)} numbers found in {REPORT.name}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
