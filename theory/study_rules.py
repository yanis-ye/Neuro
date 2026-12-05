"""Study-level rules for the 36-release session, written 2026-12-04 before any formal
release. They read what `analyze_batch.py report` writes and add three checks that the
per-pair verdicts do not cover:

1. Bend residual. Observed G against G predicted from the strip's own free radius
   (R +- bound) and measured exit tangent (+- yaw bound). G cancels the exit offset and
   any straight-line tilt, so this tests the released curvature without relying on the
   tangent estimate.
2. Repeated misfit. A strip counts as misfit when at least 4 of its releases have a
   resolved residual (endpoint or bend) of the same sign. The model is judged to deviate
   when 2 or more of the 6 strips are misfit, or when the model's own endpoint verdict
   and the observed one are both resolved and disagree in both reloads of a pair.
3. Exit tilt (direction 1). Measured exit tangent minus the planned setting, mean of T
   minus mean of M over the aligned releases of each pair, +- 2 (yaw bound + setting
   bound), against the clearance-model interval from the frozen contact plan.

mc_power.py scores simulated sessions with these same functions.

    python -B study_rules.py --analysis ../release_10x/analysis \\
        --specimens ../release_10x/specimens.csv --bounds ../release_10x/bounds.json \\
        --contact-plan ../release_10x/session_01/contact_plan

Without --contact-plan the exit-tilt rule is skipped. Output: study_verdict.json in
the analysis folder.

Before recording, use --tilt-preflight with --bounds and --contact-plan to print the
predicted angle resolution for the frozen pairs. Both modes use the same calibrated
yaw_bound_deg and optional setting_bound_deg in bounds.json.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "release_10x"))
import analyze_batch as AB  # noqa: E402
from exit_geometry import three_point_bend  # noqa: E402

D = 10.0
MIN_SAME_SIGN = 4        # resolved residuals of one sign that make a strip misfit
MIN_MISFIT_STRIPS = 2    # misfit strips that make the model deviate
MIN_PAIRS = 2            # of 3 pre-assigned pairs
SETTING_BOUND_DEG = 0.05  # turntable repeatability entered in the exit-tilt interval


def blocks(pairs):
    """Combine the two reloads of each pair, as analyze_batch's report does."""
    out = []
    for pair_id in sorted({p["pair_id"] for p in pairs}):
        two = [p for p in pairs if p["pair_id"] == pair_id]
        block = dict(pair_id=pair_id)
        for k in ("endpoint_verdict", "bend_verdict", "model_endpoint_verdict",
                  "joint_observation"):
            states = [p[k] for p in two]
            block[k] = ("incomplete" if len(states) < 2 or "incomplete" in states else
                        states[0] if states[0] == states[1] else "mixed")
        conflicts = [p["model_endpoint_verdict"] != p["endpoint_verdict"] and all(
            v in ("reversal", "contrary")
            for v in (p["model_endpoint_verdict"], p["endpoint_verdict"])) for p in two]
        block["model_conflict"] = len(two) == 2 and all(conflicts)
        out.append(block)
    return out


def bend_residuals(measured, strips, bounds):
    """Add predicted G range, G residual and whether it is resolved to each valid row."""
    gb, ab = bounds["g_bound_mm"], bounds["yaw_bound_deg"]
    for m in measured:
        if m["status"] != "ok":
            continue
        _, radius, rb = strips[m["strip_id"]]
        a = m["yaw_deg"]
        corners = [three_point_bend(D, 1 / rr, math.radians(aa)) for rr in
                   (radius - rb, radius + rb) for aa in (a - ab, a + ab)]
        m["pred_g_low_mm"], m["pred_g_high_mm"] = min(corners), max(corners)
        m["g_residual_mm"] = m["g_mm"] - three_point_bend(D, 1 / radius, math.radians(a))
        m["g_residual_resolved"] = (m["g_mm"] - gb > max(corners)
                                    or m["g_mm"] + gb < min(corners))


def misfit_strips(measured, resolved="residual_resolved", residual="residual_mm"):
    """Strips with >= MIN_SAME_SIGN resolved residuals of one sign: {strip: sign}."""
    by_strip = {}
    for m in measured:
        if m["status"] == "ok" and m.get(resolved):
            by_strip.setdefault(m["strip_id"], []).append(np.sign(m[residual]))
    out = {}
    for sid, signs in by_strip.items():
        for sgn in (-1, 1):
            if sum(1 for v in signs if v == sgn) >= MIN_SAME_SIGN:
                out[sid] = int(sgn)
    return out


def arc_vs_straight(measured):
    """Per strip: does the arc beat the straight line y = e + d tan(alpha) in all but at
    most one of its valid releases (at least 4 valid)?"""
    by_strip = {}
    for m in measured:
        if m["status"] == "ok":
            by_strip.setdefault(m["strip_id"], []).append(
                abs(m["straight_residual_mm"]) > abs(m["residual_mm"]))
    return {sid: dict(valid=len(v), arc_better=sum(v),
                      favours_arc=len(v) >= 4 and sum(v) >= len(v) - 1)
            for sid, v in by_strip.items()}


def tilt_observation_half_width(yaw_bound, setting_bound):
    return 2 * (yaw_bound + setting_bound)


def tilt_preflight(predicted, yaw_bound, setting_bound=SETTING_BOUND_DEG):
    """Check angle resolution assuming the true tilt lies inside the model interval."""
    w = tilt_observation_half_width(yaw_bound, setting_bound)
    pairs = []
    for pair_id, (lo, hi) in sorted(predicted.items()):
        # One allowance moves the actual readout low. The formal rule subtracts
        # the same allowance from that readout before testing its sign.
        worst_lower = lo - 2 * w
        pairs.append(dict(pair_id=pair_id, predicted_low_deg=lo, predicted_high_deg=hi,
                          possible_readout_low_deg=lo - w, possible_readout_high_deg=hi + w,
                          worst_case_observed_lower_deg=worst_lower,
                          yaw_bound_limit_deg=lo / 4 - setting_bound,
                          guaranteed_positive=worst_lower > 0))
    return dict(setting_bound_deg=setting_bound, yaw_bound_deg=yaw_bound,
                observation_half_width_deg=w, required_supported_pairs=MIN_PAIRS,
                guaranteed_positive_pairs=sum(pair["guaranteed_positive"] for pair in pairs), pairs=pairs)


def exit_tilt(measured, planned, predicted, yaw_bound, setting_bound=SETTING_BOUND_DEG):
    """Direction-1 check per pair on the aligned releases.

    planned: run_id -> planned setting (deg). predicted: pair_id -> (low, high) of the
    T minus M clearance tilt (deg) from the frozen contact plan, or None.
    """
    rows = []
    w = tilt_observation_half_width(yaw_bound, setting_bound)
    for pair in sorted({m["pair_id"] for m in measured}):
        tilt = {}
        for grp in ("T", "M"):
            sel = [m for m in measured if m["pair_id"] == pair and m["group"] == grp
                   and m["nominal_yaw_deg"] == 0 and m["status"] == "ok"]
            tilt[grp] = [m["yaw_deg"] - planned[m["run_id"]] for m in sel]
        row = dict(pair_id=pair, verdict="incomplete")
        if tilt["T"] and tilt["M"]:
            obs = float(np.mean(tilt["T"]) - np.mean(tilt["M"]))
            row.update(observed_T_minus_M_deg=obs, observed_low_deg=obs - w,
                       observed_high_deg=obs + w, resolved_positive=obs - w > 0)
            if predicted and pair in predicted:
                lo, hi = predicted[pair]
                row.update(predicted_low_deg=lo, predicted_high_deg=hi)
                overlap = obs - w <= hi and obs + w >= lo
                row["verdict"] = ("conflict" if not overlap else
                                  "supported" if obs - w > 0 else "unresolved")
            else:
                row["verdict"] = "no_prediction"
        rows.append(row)
    return rows


def summarize(measured, pairs, strips, bounds, planned=None, predicted=None,
              setting_bound=SETTING_BOUND_DEG):
    """Apply all study-level rules. Mutates measured rows (adds bend residuals)."""
    bend_residuals(measured, strips, bounds)
    bl = blocks(pairs)
    joint = sum(b["joint_observation"] == "reversal_and_bend_retained" for b in bl)
    contrary = sum("contrary" in (b["endpoint_verdict"], b["bend_verdict"]) for b in bl)
    phenomenon = ("supported" if joint >= MIN_PAIRS and contrary == 0 else
                  "not_supported" if contrary >= MIN_PAIRS else "undecided")
    end_misfit = misfit_strips(measured)
    bend_misfit = misfit_strips(measured, "g_residual_resolved", "g_residual_mm")
    conflicts = [b["pair_id"] for b in bl if b["model_conflict"]]
    deviates = (len(end_misfit) >= MIN_MISFIT_STRIPS or len(bend_misfit) >= MIN_MISFIT_STRIPS
                or bool(conflicts))
    arc = arc_vs_straight(measured)
    out = dict(
        phenomenon=phenomenon, pairs_reversal_and_bend_retained=joint,
        pairs_contrary=contrary,
        pairs_model_predicts_reversal=sum(b["model_endpoint_verdict"] == "reversal"
                                          for b in bl),
        model=("deviation_detected" if deviates else "no_deviation_detected"),
        endpoint_misfit_strips=end_misfit, bend_misfit_strips=bend_misfit,
        model_conflict_pairs=conflicts,
        strips_favouring_arc=sum(v["favours_arc"] for v in arc.values()),
        arc_over_straight=("arc" if sum(v["favours_arc"] for v in arc.values()) >= 5
                           else "undecided"),
        blocks=bl, arc_by_strip=arc)
    if planned is not None:
        tilt = exit_tilt(measured, planned, predicted, bounds["yaw_bound_deg"], setting_bound)
        states = [t["verdict"] for t in tilt]
        out["exit_tilt_pairs"] = tilt
        out["exit_tilt"] = ("contradicted" if states.count("conflict") >= MIN_PAIRS else
                            "supported" if states.count("supported") >= MIN_PAIRS
                            and "conflict" not in states else "undecided")
    return out


def _parse(rows):
    out = []
    for r in rows:
        row = {}
        for k, v in r.items():
            if v in ("True", "False"):
                row[k] = v == "True"
            elif k in ("run_id", "strip_id", "pair_id", "group", "status") or k.endswith(
                    "_verdict") or k == "joint_observation":
                row[k] = v
            else:
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = v
        if "reload" in row:
            row["reload"] = int(row["reload"])
        out.append(row)
    return out


def contact_plan(folder):
    planned = {r["run_id"]: float(r["setting_deg"])
               for r in AB.read_csv(folder / "contact_plan_runs.csv")}
    predicted = {}
    for r in AB.read_csv(folder / "contact_plan_pairs.csv"):
        pair = r["pair_id"]
        lo = AB.number(r["aligned_pred_tilt_T_minus_M_low_deg"], f"{pair}: tilt lower bound")
        hi = AB.number(r["aligned_pred_tilt_T_minus_M_high_deg"], f"{pair}: tilt upper bound")
        if lo > hi:
            raise ValueError(f"{pair}: tilt lower bound exceeds upper bound")
        prev_lo, prev_hi = predicted.get(pair, (lo, hi))
        predicted[pair] = min(lo, prev_lo), max(hi, prev_hi)
    if not predicted:
        raise ValueError("Contact plan has no aligned pair predictions")
    return planned, predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tilt-preflight", action="store_true", help="print angle resolution before recording")
    parser.add_argument("--analysis", type=Path,
                        help="folder with measurements.csv and pairs.csv")
    parser.add_argument("--specimens", type=Path)
    parser.add_argument("--bounds", type=Path, required=True)
    parser.add_argument("--contact-plan", type=Path,
                        help="folder written by predict_exit_plan.py before the session")
    args = parser.parse_args()
    if args.tilt_preflight and not args.contact_plan:
        parser.error("--tilt-preflight requires --contact-plan")
    if not args.tilt_preflight and (args.analysis is None or args.specimens is None):
        parser.error("--analysis and --specimens are required for the study report")

    config = json.loads(args.bounds.read_text(encoding="utf-8-sig"))
    planned = predicted = None
    setting_bound = SETTING_BOUND_DEG
    setting_bound_source = "bounds" if "setting_bound_deg" in config else "planned_default"
    if args.contact_plan:
        planned, predicted = contact_plan(args.contact_plan)
        yaw_bound = AB.number(config.get("yaw_bound_deg"), "yaw_bound_deg")
        setting_bound = AB.number(config.get("setting_bound_deg", SETTING_BOUND_DEG), "setting_bound_deg")
        if yaw_bound <= 0 or setting_bound < 0:
            raise ValueError("Require a positive yaw error bound and a nonnegative setting error bound")
    if args.tilt_preflight:
        result = tilt_preflight(predicted, yaw_bound, setting_bound)
        result["setting_bound_source"] = setting_bound_source
        print(json.dumps(result, indent=2))
        return

    measured = _parse(AB.read_csv(args.analysis / "measurements.csv"))
    pairs = _parse(AB.read_csv(args.analysis / "pairs.csv"))
    strips = AB.specimens(args.specimens)
    bounds = {k: AB.number(config.get(k), k) for k in
              ("y_bound_mm", "g_bound_mm", "yaw_bound_deg", "offset_bound_mm")}
    result = summarize(measured, pairs, strips, bounds, planned, predicted, setting_bound)
    if args.contact_plan:
        result["setting_bound_deg"] = setting_bound
        result["setting_bound_source"] = setting_bound_source
    result["bend_residuals"] = [
        {k: m.get(k) for k in ("run_id", "strip_id", "g_mm", "pred_g_low_mm",
                               "pred_g_high_mm", "g_residual_mm", "g_residual_resolved")}
        for m in measured if m["status"] == "ok"]
    (args.analysis / "study_verdict.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    keys = ("phenomenon", "model", "arc_over_straight", "exit_tilt")
    print(json.dumps({k: result.get(k, "not_run") for k in keys}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"study_rules: {exc}")
