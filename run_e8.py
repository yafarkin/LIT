"""Run the E8 survey, follow-up and optional recorded demonstration."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from e7_analysis import group_speed
from e8_analysis import (boundary_cases, choose_demo, make_outcome_table, single_metrics,
                         summarize, values)
from experiment_e8 import MODE, cases, controls, evolve, grid_for
from experiments import write_json
from lab_capture import CAPTURE_SOURCES, capture_arguments, prepare_capture, record_capture, validate_capture
from localization import profile
from run_lab import SOURCE, verify_kernel

ROOT = Path(__file__).resolve().parent
SOURCES = SOURCE + CAPTURE_SOURCES + ("LICENSE", "config_E8.json", "experiment_e6.py",
    "experiment_e7.py", "e7_analysis.py", "experiment_e8.py", "e8_analysis.py", "e8_presentation.py", "run_e8.py")

DEMO_TITLES = {
    "approach to one maximum": "Approach to one peak",
    "approach to an unresolved structure": "Approach and overlap",
    "approach and separation": "Approach and separation",
    "resolved oscillations": "Two resolved oscillating cores",
    "resolved drifting pair": "Two drifting cores",
    "unresolved": "Unresolved structure",
    "intermittently resolved": "Intermittently resolved",
    "separation": "Separation",
    "weak": "Weak interaction",
    "approach": "Approach",
}


def publish(out):
    temp = out.parent / "results_E8.zip"
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name in SOURCES:
            archive.write(ROOT / name, name)
        for file in sorted(out.iterdir()):
            archive.write(file, file.name)
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("E8 archive checksum failed")
    dest = ROOT / "results_E8"
    dest.mkdir(exist_ok=True)
    for file in out.iterdir():
        shutil.copy2(file, dest / file.name)
    os.replace(temp, ROOT / "results_E8.zip")
    print(f"Results: {dest}\nArchive: {ROOT / 'results_E8.zip'}")


def followup(scans, specs, cfg):
    shortlist = [item for item in scans.values() if item["outcome"] == "resolved oscillations"
                 and item["resolved_fraction"] >= .95 and item["cycles"] >= 1]
    if shortlist:
        candidate = max(shortlist, key=lambda item: (item["cycles"], item["longest_resolved_turns"]))
        selected = specs[candidate["case"]["name"]]
        end = cfg["extended_end"]
        variants = [(replace(selected, name="pair_extended"), "large", end),
                    (replace(selected, name="pair_half_dt"), "half", cfg["end"]),
                    (replace(selected, name="pair_fine"), "fine", cfg["end"])]
        variants.extend((replace(selected, name=name, distance=selected.distance*scale), "large", end)
                        for name, scale in (("pair_closer", .925), ("pair_farther", 1.075)))
        return variants, selected.name
    name = choose_demo(scans)
    selected = specs[name]
    return [(replace(selected, name="check_half_dt"), "half", cfg["end"]),
            (replace(selected, name="check_fine"), "fine", cfg["end"]),
            (replace(selected, name="check_larger_torus"), "large", cfg["end"]),
            (replace(selected, name="check_extended"), "large", cfg["extended_end"])], None


def confirmation(candidate, checks):
    if candidate is None:
        return False
    late = checks["pair_extended"]
    closer, farther = checks["pair_closer"], checks["pair_farther"]
    good = [late, closer, farther, checks["pair_half_dt"], checks["pair_fine"]]
    if any(item["resolved_fraction"] < .95 or item["cycles"] < 1 for item in good):
        return False
    return bool(late["cycles"] >= 2 and closer["early_delta"] is not None
                and farther["early_delta"] is not None
                and closer["early_delta"] > closer["measured_motion_threshold"]
                and farther["early_delta"] < -farther["measured_motion_threshold"]
                and max(closer["distance_min"], farther["distance_min"], late["distance_min"])
                < min(closer["distance_max"], farther["distance_max"], late["distance_max"]))


def run(args):
    start = perf_counter()
    base_cfg = json.loads((ROOT / "config.json").read_text())
    base, e5 = base_cfg["base"], base_cfg["e5"]
    cfg = json.loads((ROOT / "config_E8.json").read_text())
    if cfg["mode"] != MODE:
        raise ValueError("E8 uses the unchanged nonlinear field of E5")
    grids = {level: grid_for(cfg, base, level) for level in ("base", "half", "fine", "large")}
    grid = grids["base"]
    camera = cfg["demo"]["camera"] | {"series": {"name": "distance", "label": "Core separation d(t)"}}
    plan = prepare_capture(args, "E8 demonstration", grid, cfg["end"], ("pair",), camera, MODE)
    verify_kernel(base)
    with TemporaryDirectory(prefix=".field-lab-e8-", dir=ROOT) as folder:
        out = Path(folder) / "data"
        out.mkdir()
        solution, diagnostics = profile(e5, grid.c0, out)
        if not diagnostics["accepted"]:
            raise RuntimeError(f"E5 radial profile rejected: {diagnostics}")
        single = single_metrics(controls(out, cfg, grid, e5, solution, cfg["end"]))
        speeds = {level: group_speed(this_grid) for level, this_grid in grids.items()}
        series = {}

        def measure(case, level, end):
            selected_grid = grids[level]
            rows, _ = evolve(out, cfg, selected_grid, e5, solution, case, end)
            series[case.name] = rows
            return summarize(rows, case, cfg, selected_grid, single, e5["profile_boundary"], speeds[level])

        initial = list(cases(cfg))
        specs = {case.name: case for case in initial}
        main = {case.name: measure(case, "base", cfg["end"]) for case in initial}
        has_candidate = any(item["outcome"] == "resolved oscillations" and item["resolved_fraction"] >= .95
                            for item in main.values())
        transition = [] if has_candidate else boundary_cases(main, initial)
        for case in transition:
            specs[case.name] = case
        boundary = {case.name: measure(case, "base", cfg["end"]) for case in transition}
        scan = main | boundary
        variants, candidate = followup(scan, specs, cfg)
        checks = {case.name: measure(case, level, end) for case, level, end in variants}
        bound = confirmation(candidate, checks)
        demo = candidate if bound else choose_demo(scan)
        case = specs[demo]
        cause = scan[demo]
        end = cfg["end"]
        event = cause["first_sustained_unresolved"]
        early, encounter = (max(8., event*.65), min(end*.8, event+8)) if event is not None else (end/3, end*2/3)
        shots = [0., early, encounter, end]
        track_camera = camera | {"initial_centers": [[-case.distance/2, 0], [case.distance/2, 0]]}
        title = f"E8 / {DEMO_TITLES[cause['outcome']]}"
        with record_capture(args, plan, experiment=title, camera=track_camera) as recorder:
            replay_case = replace(case, name="demo_replay")
            replay, snapshots = evolve(out, cfg, grid, e5, solution, replay_case, end, recorder, shots)
            # Names do not enter the field equations or CSV columns.
            if (out / f"{demo}.csv").read_bytes() != (out / "demo_replay.csv").read_bytes():
                raise RuntimeError("The E8 demonstration did not reproduce the survey measurements")
            if recorder:
                recorder.add_series("distance", values(replay, "time"), values(replay, "distance"))

        all_runs = scan | checks
        make_outcome_table(out, all_runs)
        summary = dict(config=cfg, profile=diagnostics, singles=single, survey=main, boundary=boundary,
                       followup=checks, bound_pair_found=bound, tentative_case=candidate,
                       demo=dict(case=demo, outcome=cause["outcome"], replay_csv_identical=True,
                                 overview_times=sorted(snapshots[1])),
                       elapsed_seconds=perf_counter()-start)
        write_json(out / "summary.json", summary)
        from e8_presentation import plot, report
        plot(out, cfg, series, main, boundary, checks, demo, snapshots, track_camera)
        (out / "REPORT.md").write_text(report(summary), encoding="utf-8")
        publish(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    capture_arguments(parser)
    args = parser.parse_args()
    validate_capture(parser, args)
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
