"""Reproduce E6 independently of the E1–E5 archive."""

import argparse
from dataclasses import asdict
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

from e6_analysis import flux_plot, histories, overview, periodic_bounds, summarize, timing
from experiment_e6 import Case, MODE, RUNS, run_case
from field import Grid
from lab_capture import CAPTURE_SOURCES, capture_arguments, experiment_capture, validate_capture
from experiments import write_json
from localization import profile
from run_lab import SOURCE, verify_kernel

ROOT = Path(__file__).resolve().parent
SOURCES = SOURCE + ("config_E6.json", "run_e6.py", "experiment_e6.py", "e6_analysis.py", "e6_report.py") + CAPTURE_SOURCES


def reference_e5(solution_stats, out):
    original = ROOT / "results" / "summary.json"
    if original.exists():
        e5 = json.loads(original.read_text(encoding="utf-8"))["E5"]
        qball = next(run for run in e5["runs"] if run["name"] == "qball")
        reference = dict(profile={key: e5["profile"][key] for key in
                                  ("omega", "center", "boundary_radius")},
                         final_fraction=qball["last"]["fraction_in_radius"],
                         turns=qball["measured_turns"])
    else:
        saved = ROOT / "E5_reference.json"
        reference = json.loads(saved.read_text()) if saved.exists() else None
    if reference:
        for key, expected in reference["profile"].items():
            np.testing.assert_allclose(solution_stats[key], expected, rtol=1e-8)
        write_json(out / "E5_reference.json", reference)
    return reference


def publish(out):
    temporary_bundle = out.parent / "results_E6.zip"
    with ZipFile(temporary_bundle, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for source in SOURCES:
            bundle.write(ROOT / source, source)
        for path in sorted(out.iterdir()):
            bundle.write(path, path.name)
    with ZipFile(temporary_bundle) as bundle:
        bad_file = bundle.testzip()
        if bad_file is not None:
            raise RuntimeError(f"Invalid checksum in {bad_file}")
    dest = ROOT / "results_E6"
    dest.mkdir(exist_ok=True)
    for path in out.iterdir():
        shutil.copy2(path, dest / path.name)
    os.replace(temporary_bundle, ROOT / "results_E6.zip")


def record_demo(args, cfg, base, e5):
    cases = {f"A{amp:g}": Case(f"A{amp:g}", amp) for amp in cfg["amplitudes"]}
    name = args.record_case or cfg["demo"]["case"]
    if name not in cases:
        raise ValueError(f"Unknown --record-case {name}. Choose from {', '.join(cases)}")
    grid = Grid(tuple(cfg["shape"]), **base)
    with experiment_capture(args, f"E6 / {name}", grid, cfg["end"], RUNS,
                            cfg["demo"]["camera"], MODE) as recorder:
        with TemporaryDirectory(prefix="e6-demo-") as folder:
            out = Path(folder)
            solution, diagnostics = profile(e5, base["c0"], out)
            if not diagnostics["accepted"]:
                raise RuntimeError(f"E5 profile rejected: {diagnostics}")
            run_case(out, cfg, base, e5, solution, cases[name], recorder=recorder,
                     progress_label=f"E6 case 1/1: {name}")


def run(args):
    begin = perf_counter()
    config = json.loads((ROOT / "config.json").read_text())
    cfg = json.loads((ROOT / "config_E6.json").read_text())
    if cfg["mode"] != MODE:
        raise ValueError("All E6 runs must use the E5 nonlinear law.")
    base, e5 = config["base"], config["e5"]
    if args.record or args.video:
        record_demo(args, cfg, base, e5)
        return
    verify_kernel(base)
    for dt in (base["dt"], base["dt"] / 2):
        for time in (cfg["end"], cfg["sample_interval"], *cfg["frame_times"]):
            if not np.isclose(time / dt, round(time / dt)):
                raise ValueError("E6 sampling times must lie on both time grids.")
    with TemporaryDirectory(prefix=".field-lab-e6-", dir=ROOT) as folder:
        out = Path(folder) / "data"
        out.mkdir()
        solution, profile_stats = profile(e5, base["c0"], out)
        if not profile_stats["accepted"]:
            raise RuntimeError(f"E5 profile rejected: {profile_stats}")
        reference = reference_e5(profile_stats, out)
        total_cases = len(cfg["amplitudes"]) + 4
        cases = [run_case(out, cfg, base, e5, solution, Case(f"A{amp:g}", amp), capture=True,
                          progress_label=f"E6 case {i}/{total_cases}: A{amp:g}")
                 for i, amp in enumerate(cfg["amplitudes"], 1)]
        # Use the largest late position change to select the signal for verification.
        signal = max(cases, key=lambda run: abs(run["rows"][-1]["delta_x"] or 0))
        primary = signal["case"]
        checks = (Case("phase_pi_2", primary.amplitude, phase=cfg["phase_check"]),
                  Case("dt_half", primary.amplitude, half_dt=True),
                  Case("fine", primary.amplitude, fine=True, half_dt=True),
                  Case("mirror", primary.amplitude, direction=-1))
        cases.extend(run_case(out, cfg, base, e5, solution, case,
                              progress_label=f"E6 case {i}/{total_cases}: {case.name}")
                     for i, case in enumerate(checks, len(cases) + 1))
        cleared = [timing(run, cfg)["cleared"] for run in cases]
        late_start = max(cleared) if all(t is not None for t in cleared) else None
        stats = {}
        for run in cases:
            grid, case = run["grid"], run["case"]
            stats[case.name] = summarize(run, cfg, late_start)
            stats[case.name].update(settings=asdict(case) | dict(shape=grid.shape, a=grid.a, dt=grid.dt),
                                     periodic=periodic_bounds(run, cfg, e5["profile_boundary"]))
        overview(out, signal, cfg)
        histories(out, cases, stats, primary.name)
        flux_plot(out, signal, stats[primary.name])
        summary = dict(mode=MODE, config=cfg, base=base, primary=primary.name, cases=stats,
                       profile=profile_stats, reference_E5=reference,
                       environment=dict(python=platform.python_version(), numpy=np.__version__,
                                        scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                                        system=platform.platform(), command="python3 run_e6.py"),
                       elapsed_seconds=perf_counter() - begin)
        write_json(out / "summary.json", summary)
        from e6_report import report
        (out / "REPORT.md").write_text(report(summary), encoding="utf-8")
        publish(out)
    print(f"Archive: {ROOT / 'results_E6.zip'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    capture_arguments(parser)
    parser.add_argument("--record-case", help="E6 demo amplitude case (A0.08 or A0.2; default from config_E6.json)")
    args = parser.parse_args()
    validate_capture(parser, args)
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
