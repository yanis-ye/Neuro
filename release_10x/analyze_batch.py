"""Preregister nominal predictions, track videos, and compare paired releases."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from exit_geometry import lateral_position, three_point_bend

# Opposed setting magnitude (deg). Changed from 1.5 to 2.5 on 2026-12-04, before any
# formal release: the guide-slot clearance tilts T about 0.6 deg more than M, which
# would leave +-1.5 deg near the reversal threshold (theory/README.md).
OPPOSED_DEG = 2.5


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def number(value, label):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Missing or invalid {label}: {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"Non-finite {label}")
    return v


def frame_index(value, label):
    v = number(value, label)
    if v < 0 or not v.is_integer():
        raise ValueError(f"{label} must be an integer >= 0")
    return int(v)


def manifest(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError("runs.csv is empty")
    seen, paths, assignments = set(), set(), {}
    for r in rows:
        rid = r["run_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", rid) or rid in seen:
            raise ValueError(f"Invalid or duplicate run_id: {rid!r}")
        seen.add(rid)
        if not r["video"].strip() or not r["calibration"].strip():
            raise ValueError(f"{rid}: supply video and calibration paths")
        source = (path.parent / r["video"]).resolve()
        if source in paths:
            raise ValueError(f"{rid}: a video is assigned to multiple releases")
        paths.add(source)
        pair = r["pair_id"].strip()
        if not pair or not r["strip_id"].strip() or assignments.setdefault(r["strip_id"], pair) != pair:
            raise ValueError(f"{rid}: invalid specimen pairing")
        r["nominal_yaw_deg"] = number(r["nominal_yaw_deg"], "nominal_yaw_deg")
        r["reload"] = frame_index(r["reload"], "reload")
        if r["nominal_yaw_deg"] not in (-OPPOSED_DEG, 0, OPPOSED_DEG) or r["reload"] not in (1, 2):
            raise ValueError(f"{rid}: angle or reload is outside the planned design")
        if r["review"] not in ("pending", "ok", "invalid"):
            raise ValueError(f"{rid}: unknown review {r['review']!r}")
        for k in ("hold_from_frame", "invalid_from_frame"):
            value = r.get(k, "")
            r[k] = frame_index(value, k) if str(value).strip() else None
    return rows


def specimens(path):
    result = {}
    for row in read_csv(path):
        sid = row["strip_id"]
        if sid in result or row["group"] not in ("T", "M"):
            raise ValueError(f"Invalid specimen {sid}")
        r = number(row["radius_mm"], f"{sid}: radius_mm")
        b = number(row["radius_bound_mm"], f"{sid}: radius_bound_mm")
        if not 0 < b < r or r - b <= 10:
            raise ValueError(f"{sid}: check measured radius and positive absolute bound in mm")
        result[sid] = (row["group"], r, b)
    return result


def check_cells(rows, strips):
    cells, groups = set(), {}
    for r in rows:
        sid = r["strip_id"]
        group = strips[sid][0]
        key = (r["pair_id"], group)
        if groups.setdefault(key, sid) != sid:
            raise ValueError(f"{key}: multiple strips in one paired group")
        cell = (*key, r["reload"], r["nominal_yaw_deg"])
        if cell in cells:
            raise ValueError(f"Duplicate design cell {cell}; retain extra attempts outside primary manifest")
        cells.add(cell)


def prediction(radius, yaw_deg, e=0):
    return lateral_position(10, 1 / radius, math.radians(yaw_deg), e)


def nominal_rows(rows, strips):
    predicted = []
    for r in rows:
        group, radius, rb = strips[r["strip_id"]]
        yaw = r["nominal_yaw_deg"]
        predicted.append(dict(run_id=r["run_id"], strip_id=r["strip_id"], group=group,
                              pair_id=r["pair_id"], reload=r["reload"], radius_mm=radius,
                              radius_bound_mm=rb, nominal_yaw_deg=yaw, e_mm=0,
                              pred_y10_mm=prediction(radius, yaw),
                              pred_g_mm=three_point_bend(10, 1/radius, math.radians(yaw))))
    return predicted


def inputs_for(args, r):
    return [(args.runs.parent / r[key]).resolve() for key in ("video", "calibration")]


def stamp(files):
    return [{"path": str(p), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            for p in files]


def content_hashes(video, calibration):
    """Portable provenance for distributed recordings, independent of checkout times."""
    with video.open("rb") as stream:
        video_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    # Git may translate a JSON file between LF and CRLF on checkout.
    calibration_text = calibration.read_text(encoding="utf-8-sig")
    return [video_hash, hashlib.sha256(calibration_text.encode("utf-8")).hexdigest()]


def track(args, rows):
    if args.run_id:
        wanted = set(args.run_id)
        if wanted.difference(r["run_id"] for r in rows):
            raise ValueError("Unknown --run-id")
        rows = [r for r in rows if r["run_id"] in wanted]
    errors = []
    processed = 0
    for r in rows:
        rid = r["run_id"]
        files = inputs_for(args, r)
        if not all(p.is_file() for p in files):
            print(rid, "missing video or calibration")
            if args.run_id:
                errors.append(rid)
            continue
        processed += 1
        dest = args.out / "tracks" / rid
        dest.mkdir(parents=True, exist_ok=True)
        metadata = dest / "tracking_input.json"
        provenance = dict(state="started", files=stamp(files), hold_from_frame=r["hold_from_frame"])
        metadata.write_text(json.dumps(provenance), encoding="utf-8")
        cmd = [sys.executable, "-B", str(HERE / "track_release.py"), "--video", str(files[0]),
               "--calibration", str(files[1]), "--out", str(dest)]
        if args.threshold is not None:
            cmd.extend(["--threshold", str(args.threshold)])
        if r["hold_from_frame"] is not None:
            cmd.extend(["--hold-from-frame", str(r["hold_from_frame"])])
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        provenance["state"] = "failed" if p.returncode else "done"
        provenance["error"] = p.stderr.strip()
        metadata.write_text(json.dumps(provenance, ensure_ascii=False), encoding="utf-8")
        if p.returncode:
            errors.append(rid)
            message = p.stderr.strip()
        else:
            trial = json.loads((dest / "trial.json").read_text(encoding="utf-8"))
            message = f"{trial['status']} {trial.get('reason', '')}".strip()
        print(rid, message)
    if errors:
        raise ValueError("Could not process requested recordings: " + ", ".join(errors))
    if not processed:
        raise ValueError("No matching video and calibration files were found")


def observe(args, r):
    dest = args.out / "tracks" / r["run_id"]
    raw, cal = inputs_for(args, r)
    if r["review"] != "ok":
        return None, f"review_{r['review']}"
    if not raw.is_file() or not cal.is_file() or not (dest / "trial.json").is_file():
        return None, "missing_input_or_track"
    if (dest / "tracking_input.json").exists():
        prov = json.loads((dest / "tracking_input.json").read_text(encoding="utf-8"))
        if prov["state"] != "done":
            return None, "stale_or_failed_tracking"
        if "sha256" in prov:
            inputs_match = content_hashes(raw, cal) == prov["sha256"]
        else:
            inputs_match = stamp([raw, cal]) == prov["files"]
        if not inputs_match:
            return None, "stale_or_failed_tracking"
        if prov["hold_from_frame"] != r["hold_from_frame"]:
            return None, "stop_annotation_changed_rerun_tracking"
    t = json.loads((dest / "trial.json").read_text(encoding="utf-8"))
    if t["status"] != "ok":
        return None, t.get("reason", t["status"])
    base = args.runs.parent
    if (base / t["video"]).resolve() != raw or (base / t["calibration"]).resolve() != cal:
        return None, "tracking_source_mismatch"
    stop = r["hold_from_frame"]
    if stop is None or t.get("hold_from_frame") != stop or t["window_start_frame"] < stop:
        return None, "missing_or_pre_stop_window"
    if r["invalid_from_frame"] is not None and r["invalid_from_frame"] <= t["window_end_frame"]:
        return None, "invalid_before_end_of_window"
    return t, "ok"


def measured_row(args, r, strips, bounds):
    group, radius, rb = strips[r["strip_id"]]
    row = {k: r[k] for k in ("run_id", "strip_id", "pair_id", "nominal_yaw_deg", "reload")}
    row.update(group=group, radius_mm=radius)
    t, reason = observe(args, r)
    row["status"] = reason
    if t is None:
        return row
    for k in ("frame", "y0_mm", "y5_mm", "y10_mm", "g_mm", "e_mm", "yaw_deg", "tip_x_mm"):
        row[k] = number(t[k], k)
    a, e = row["yaw_deg"], row["e_mm"]
    ab, eb = bounds["yaw_bound_deg"], bounds["offset_bound_mm"]
    extreme = [prediction(rr, aa, ee) for rr, aa, ee in itertools.product(
        (radius-rb, radius+rb), (a-ab, a+ab), (e-eb, e+eb))]
    pred = prediction(radius, a, e)
    straight = e + 10 * math.tan(math.radians(a))
    y = row["y10_mm"]
    yb = bounds["y_bound_mm"]
    row.update(pred_y10_mm=pred, pred_low_mm=min(extreme), pred_high_mm=max(extreme),
               residual_mm=y-pred, straight_residual_mm=y-straight,
               residual_resolved=(y-yb > max(extreme) or y+yb < min(extreme)),
               pred_g_mm=three_point_bend(10, 1/radius, math.radians(a)))
    return row


def signs(lo, hi):
    return 1 if lo > 0 else -1 if hi < 0 else 0


def reversal(a, b):
    if a == 1 and b == -1:
        return "reversal"
    return "contrary" if a == -1 or b == 1 else "unresolved"


def compare(rows, bounds):
    cells = {(r["pair_id"], r["reload"], r["group"], r["nominal_yaw_deg"]): r
             for r in rows if r["status"] == "ok"}
    pairs = []
    for pair in sorted({r["pair_id"] for r in rows}):
        for rep in sorted({r["reload"] for r in rows if r["pair_id"] == pair}):
            res = dict(pair_id=pair, reload=rep, endpoint_verdict="incomplete",
                       bend_verdict="incomplete", model_endpoint_verdict="incomplete")
            endpoint, expected = [], []
            for name, a, b in [("aligned", 0, 0), ("opposed", -OPPOSED_DEG, OPPOSED_DEG)]:
                t, m = cells.get((pair,rep,"T",a)), cells.get((pair,rep,"M",b))
                if t is None or m is None:
                    continue
                delta = t["y10_mm"] - m["y10_mm"]
                err = 2 * bounds["y_bound_mm"]
                res.update({f"{name}_delta_mm": delta, f"{name}_lo_mm": delta-err,
                            f"{name}_hi_mm": delta+err,
                            f"{name}_pred_delta_mm": t["pred_y10_mm"]-m["pred_y10_mm"],
                            f"{name}_pred_low_mm": t["pred_low_mm"]-m["pred_high_mm"],
                            f"{name}_pred_high_mm": t["pred_high_mm"]-m["pred_low_mm"]})
                endpoint.append(signs(delta-err, delta+err))
                expected.append(signs(res[f"{name}_pred_low_mm"], res[f"{name}_pred_high_mm"]))
                if name == "opposed":
                    dg = t["g_mm"] - m["g_mm"]
                    ge = 2 * bounds["g_bound_mm"]
                    res.update(opposed_delta_g_mm=dg, opposed_g_low_mm=dg-ge, opposed_g_high_mm=dg+ge)
                    res["bend_verdict"] = {1:"retained", -1:"contrary", 0:"unresolved"}[signs(dg-ge,dg+ge)]
            if len(endpoint) == 2:
                res["endpoint_verdict"] = reversal(*endpoint)
                res["model_endpoint_verdict"] = reversal(*expected)
            if "incomplete" in (res["endpoint_verdict"], res["bend_verdict"]):
                res["joint_observation"] = "incomplete"
            elif "contrary" in (res["endpoint_verdict"], res["bend_verdict"]):
                res["joint_observation"] = "contrary"
            elif res["endpoint_verdict"] == "reversal" and res["bend_verdict"] == "retained":
                res["joint_observation"] = "reversal_and_bend_retained"
            else:
                res["joint_observation"] = "unresolved"
            pairs.append(res)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan","track","report"])
    parser.add_argument("--runs", type=Path, default=Path("runs.csv"))
    parser.add_argument("--specimens", type=Path, default=Path("specimens.csv"))
    parser.add_argument("--bounds", type=Path, default=Path("bounds.json"))
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    parser.add_argument("--run-id", action="append", help="track only specified run (can repeat)")
    parser.add_argument("--threshold", type=int, help="fixed tracking threshold, dark pixels below cutoff")
    args = parser.parse_args()
    rows = manifest(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "track":
        track(args, rows)
        return
    strips = specimens(args.specimens)
    check_cells(rows, strips)
    dest = args.out / "nominal_plan.csv"
    predicted = nominal_rows(rows, strips)
    if args.action == "plan":
        if dest.exists():
            raise ValueError("Frozen nominal_plan.csv exists. Use a new output folder for a revision.")
        write_csv(dest, predicted)
        return
    if dest.exists() and read_csv(dest) != [{k:str(v) for k,v in p.items()} for p in predicted]:
        raise ValueError("Design or specimen data differ from frozen nominal_plan.csv. Check inputs.")
    config = json.loads(args.bounds.read_text(encoding="utf-8-sig"))
    bounds = {k: number(config.get(k), k) for k in
              ("y_bound_mm", "g_bound_mm", "yaw_bound_deg", "offset_bound_mm")}
    if min(bounds.values()) <= 0:
        raise ValueError("Enter positive empirical absolute bounds from calibration controls")
    observations = [measured_row(args, r, strips, bounds) for r in rows]
    paired = compare(observations, bounds)
    write_csv(args.out / "measurements.csv", observations)
    write_csv(args.out / "pairs.csv", paired)
    blocks = []
    for pair_id in sorted({p["pair_id"] for p in paired}):
        two = [p for p in paired if p["pair_id"] == pair_id]
        block = dict(pair_id=pair_id)
        for k in ("endpoint_verdict", "bend_verdict", "model_endpoint_verdict", "joint_observation"):
            states = [p[k] for p in two]
            block[k] = ("incomplete" if len(states) < 2 or "incomplete" in states else
                        states[0] if states[0] == states[1] else "mixed")
        blocks.append(block)
    write_csv(args.out / "specimen_blocks.csv", blocks)
    summary = dict(recorded_rows=len(rows), strip_count=len({r["strip_id"] for r in rows}),
                   run_status=Counter(r["status"] for r in observations),
                   nominal_plan_checked=dest.exists(), by_independent_pair=blocks, bounds=bounds)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"analyze_batch: {exc}")
