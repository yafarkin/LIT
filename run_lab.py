"""Run the quick checks or reproduce the full field laboratory archive."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import scipy
import matplotlib

from experiments import collision, e1, e3, e4, plot_free, table, write_json
from field import Grid, NEIGHBORS
from localization import e5
from report import report


ROOT = Path(__file__).resolve().parent
SOURCE = ("README.md", "AGENTS.md", "MODEL.md", "EXPERIMENTS.md",
          "requirements.txt", "config.json", "run_lab.py",
          "field.py", "experiments.py", "localization.py", "report.py",
          "docs/images/e6-collision.png", "docs/images/e7-clocks.png")


def verify_kernel(base):
    grid = Grid((16, 19), **base)
    rng = np.random.default_rng(716)
    z = .2 * (rng.standard_normal(grid.shape) + 1j * rng.standard_normal(grid.shape))
    v = .2 * (rng.standard_normal(grid.shape) + 1j * rng.standard_normal(grid.shape))
    spatial_reference = grid.edge_weight * sum(
        np.roll(z, shift, axis=(0, 1)) - z for shift in NEIGHBORS)
    np.testing.assert_allclose(grid.spatial_force(z), spatial_reference, atol=1e-15)
    for mode in ("free", "massive", "nonlinear"):
        previous, current = grid.start(z, v, mode)
        assert current.dtype == previous.dtype == np.complex128
        following = grid.step(previous, current, mode)
        np.testing.assert_allclose((following - previous) / (2 * grid.dt), v, atol=1e-14)
        np.testing.assert_allclose(grid.charge(previous, current), grid.charge(current, following), atol=1e-13)
        assert grid.energy_density(previous, current, following, mode).min() >= 0
    # Check the physical distance to the image of (0,0) across the q seam.
    x, y = np.array([15.]), np.array([0.])
    dx, dy = grid.images(x * grid.a, y, (0, 0))
    np.testing.assert_allclose((dx, dy), ([-grid.a], [0.]))


def run_free(out, config, base, quick=False):
    f = config["free"]
    grid = Grid(tuple(config["shape"]) if not quick else (104, 104), **base)
    if quick:
        config = config | {"offset": 16, "sigma_long": 3.5, "sigma_transverse": 6}
    rows, frames = collision(grid, config, "free", f["amplitude"], f["end"] if not quick else 31,
                             f["frames"] if not quick else [8, 17, 24])
    peak = max(r["D_inf_over_A"] for r in rows)
    meeting = max(rows, key=lambda r: r["center_abs_L"])
    assert peak < 1e-10 and meeting["center_abs_L"] > .5 * f["amplitude"]
    assert meeting["center_abs_sum"] < 1e-10 * f["amplitude"]
    if not quick:
        table(out / "E2_superposition.csv", rows)
        plot_free(out, grid, rows, frames)
    return dict(max_error=peak, meeting=meeting)


def full(out, config):
    base = config["base"]
    environment = dict(python=platform.python_version(), numpy=np.__version__,
                       scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                       system=platform.platform(), machine=platform.machine(),
                       command="python3 run_lab.py full",
                       openblas_num_threads=os.environ.get("OPENBLAS_NUM_THREADS"))
    write_json(out / "environment.json", environment)
    stats, times = {}, {}
    start = perf_counter()
    tasks = [
        ("E1", e1, "e1"), ("E2", run_free, "collision"), ("E3", e3, "e3"),
        ("E4", e4, "collision"), ("E5", e5, "e5"),
    ]
    for name, task, key in tasks:
        begin = perf_counter()
        stats[name] = task(out, config[key], base)
        times[name] = perf_counter() - begin
        print(f"{name} finished in {times[name]:.2f} s", flush=True)
    stats["seconds"] = perf_counter() - start
    stats["seconds_by_experiment"] = times
    write_json(out / "summary.json", stats)
    (out / "REPORT.md").write_text(report(config, stats, environment), encoding="utf-8")


def archive(out):
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    bundle = ROOT / "results_bundle.zip"
    temporary_bundle = out.parent / bundle.name
    with ZipFile(temporary_bundle, "w", compression=ZIP_DEFLATED, compresslevel=7) as file:
        for name in SOURCE:
            file.write(ROOT / name, arcname=name)
        for path in sorted(out.iterdir()):
            file.write(path, arcname=path.name)
            shutil.copy2(path, results / path.name)
    with ZipFile(temporary_bundle) as file:
        if file.testzip() is not None:
            raise RuntimeError("Verification of the ZIP checksum failed.")
    os.replace(temporary_bundle, bundle)
    print(f"Archive: {bundle}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("quick", "full"))
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    verify_kernel(config["base"])
    start = perf_counter()
    with TemporaryDirectory(prefix=".field-lab-", dir=ROOT) as folder:
        out = Path(folder) / "data"
        out.mkdir()
        if args.run == "quick":
            e1(out, config["e1"], config["base"])
            run_free(out, config["collision"], config["base"], quick=True)
            stats = e5(out, config["e5"], config["base"], quick=True)
            assert stats["profile"]["accepted"], stats["profile"]
            qball = next(r for r in stats["runs"] if r["name"] == "qball")
            assert qball["min_core_fraction"] > .95
            assert qball["max_abs_charge_drift"] < 1e-10
            print(f"Quick checks passed in {perf_counter() - start:.2f} s")
        else:
            full(out, config)
            archive(out)


if __name__ == "__main__":
    main()
