"""Run the free-clock experiment and compare with the saved E6 trajectories."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
import scipy

from e7_analysis import E6_CASES, analyze_e6, clock_ratios, clock_table, read_rows
from experiment_e7 import ClockCase, MODE, evolve, make_grid, verify_boost
from experiments import write_json
from lab_capture import CAPTURE_SOURCES, capture_arguments, experiment_capture, validate_capture
from localization import profile
from run_lab import SOURCE, verify_kernel

ROOT = Path(__file__).resolve().parent
SOURCES = SOURCE + ("experiment_e6.py", "config_E7.json", "experiment_e7.py",
                    "e7_analysis.py", "e7_presentation.py", "run_e7.py") + CAPTURE_SOURCES


def import_e6(out):
    dest = out / "reference_E6"
    dest.mkdir()
    names = ["summary.json", *(f"{name}_core.csv" for name in E6_CASES.values())]
    for source in (ROOT / "results_E6", ROOT / "reference_E6"):
        if all((source / name).is_file() for name in names):
            for name in names:
                shutil.copyfile(source / name, dest / name)
            break
    else:
        with ZipFile(ROOT / "results_E6.zip") as bundle:
            for name in names:
                (dest / name).write_bytes(bundle.read(name))
    hashes = {name: sha256((dest / name).read_bytes()).hexdigest() for name in names}
    summary = json.loads((dest / "summary.json").read_text())
    trajectories = {level: read_rows(dest / f"{name}_core.csv") for level, name in E6_CASES.items()}
    return summary, trajectories, hashes


def clock_cases(cfg):
    for level in E6_CASES:
        for speed in cfg["speed_fractions"]:
            yield ClockCase(f"{level}_v{speed:g}", level, speed)
    e6_speed = cfg["speed_fractions"][2]
    yield ClockCase("base_mirror", "base", -e6_speed)
    yield ClockCase("base_angle30", "base", e6_speed, cfg["angle_check_deg"])


def publish(out):
    path = out.parent / "results_E7.zip"
    artifacts = sorted(p for p in out.rglob("*") if p.is_file())
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for name in SOURCES:
            bundle.write(ROOT / name, name)
        for file in artifacts:
            bundle.write(file, file.relative_to(out))
    with ZipFile(path) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("The E7 ZIP failed its checksum test")
    dest = ROOT / "results_E7"
    for file in artifacts:
        target = dest / file.relative_to(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
    os.replace(path, ROOT / "results_E7.zip")


def record_demo(args, cfg, base, e5):
    available = {case.name: case for case in clock_cases(cfg)}
    names = cfg["demo"]["cases"]
    cases = [available[name] for name in names]
    grid = make_grid(cfg, base, cases[0].resolution)
    if any(make_grid(cfg, base, case.resolution) != grid for case in cases):
        raise ValueError("E7 demo clocks must share a grid and time step")
    with experiment_capture(args, "E7 / Free clocks", grid, cfg["end"], names,
                            cfg["demo"]["camera"], MODE) as recorder:
        with TemporaryDirectory(prefix="e7-demo-") as folder:
            out = Path(folder)
            solution, diagnostics = profile(e5, base["c0"], out)
            if not diagnostics["accepted"]:
                raise RuntimeError(f"E5 profile rejected: {diagnostics}")
            for i, case in enumerate(cases, 1):
                evolve(out, cfg, base, e5, solution, case, recorder=recorder,
                       progress_label=f"E7 case {i}/{len(cases)}: {case.name}")


def run(args):
    start = perf_counter()
    original = json.loads((ROOT / "config.json").read_text())
    cfg = json.loads((ROOT / "config_E7.json").read_text())
    base, e5 = original["base"], original["e5"]
    if args.record or args.video:
        record_demo(args, cfg, base, e5)
        return
    verify_kernel(base)
    with TemporaryDirectory(prefix=".field-lab-e7-", dir=ROOT) as folder:
        out = Path(folder) / "data"
        out.mkdir()
        e6, trajectories, hashes = import_e6(out)
        for level, case_name in E6_CASES.items():
            grid = make_grid(cfg, base, level)
            settings = e6["cases"][case_name]["settings"]
            if (list(grid.shape) != settings["shape"]
                    or (grid.a, grid.dt, grid.c0) != (settings["a"], settings["dt"], e6["base"]["c0"])):
                raise ValueError(f"E7 must use the same grid as E6 case {case_name}")
            for time in (cfg["end"], cfg["late_start"], cfg["sample_interval"]):
                if not np.isclose(round(time / grid.dt), time / grid.dt):
                    raise ValueError(f"Sample time {time} is not on the {level} time grid")
        solution, diagnostics = profile(e5, base["c0"], out)
        if not diagnostics["accepted"]:
            raise RuntimeError(f"E5 profile rejected: {diagnostics}")
        derivative_error = verify_boost(solution, e5, base["c0"])
        cases = list(clock_cases(cfg))
        results = [evolve(out, cfg, base, e5, solution, case,
                          progress_label=f"E7 case {i}/{len(cases)}: {case.name}")
                   for i, case in enumerate(cases, 1)]
        clocks = clock_ratios(results, cfg, e5)
        comparison = analyze_e6(out, e6, trajectories, cfg, clocks)
        clock_table(out, clocks)
        summary = dict(config=cfg, profile=diagnostics, initial_derivative_error=derivative_error,
                       E5_reference=e6["reference_E5"], clocks=clocks, E6=comparison,
                       E6_SHA256=hashes, elapsed_seconds=perf_counter()-start,
                       environment=dict(python=platform.python_version(), numpy=np.__version__,
                                        scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                                        system=platform.platform(), command="python3 run_e7.py"))
        write_json(out / "summary.json", summary)
        from e7_presentation import render, report

        render(out, summary)
        (out / "REPORT.md").write_text(report(summary), encoding="utf-8")
        publish(out)
    print(f"Archive: {ROOT / 'results_E7.zip'}")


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
