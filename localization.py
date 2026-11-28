"""Radial boundary value problem and free evolution on the periodic grid."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_bvp

from experiments import save, table, write_json
from field import Grid, norm2


def profile(config, c0, out):
    w2 = config["omega_squared"]
    if not 0.5 < w2 < 1:
        raise ValueError("omega squared must be strictly between 0.5 and 1.")
    boundary = config["profile_boundary"]
    r = np.linspace(0, boundary, 401)
    width = config["guess_width"]
    guess = config["guess_amplitude"] * np.exp(-(r / width) ** 2)

    def rhs(_, y):
        f, derivative = y
        return np.array([derivative, ((1 - w2 - 2 * f ** 2 + 1.5 * f ** 4) * f) / c0 ** 2])

    def bc(left, right):
        return np.array([left[1], right[0]])

    solution = solve_bvp(rhs, bc, r, np.array([guess, -2 * r * guess / width ** 2]),
                         S=np.diag([0., -1.]), tol=config["tolerance"], max_nodes=8000)
    r = np.linspace(0, boundary, 4001)
    f, df = solution.sol(r)
    rhs_value = rhs(r, np.array([f, df]))[1]
    radial_part = np.divide(df, r, out=np.zeros_like(r), where=r != 0)
    radial_part[0] = solution.sol(0, 1)[1]
    residual = c0 ** 2 * (solution.sol(r, 1)[1] + radial_part - rhs_value)
    diagnostics = dict(solver_success=bool(solution.success), solver_status=int(solution.status),
                       message=solution.message, solver_nodes=solution.x.size,
                       omega_squared=w2, omega=np.sqrt(w2), center=f[0], peak=f.max(),
                       minimum=f.min(), boundary_radius=boundary, boundary_value=f[-1],
                       tail_at_boundary_minus_five=abs(solution.sol(boundary - 5)[0]),
                       boundary_derivative=df[-1], center_derivative=df[0],
                       max_collocation_rms_residual=solution.rms_residuals.max(),
                       max_absolute_sampled_residual=np.abs(residual).max())
    diagnostics["accepted"] = bool(solution.success and f[0] > .1 and f.min() > -1e-10
                                   and abs(f[-1]) < 1e-8 and abs(df[0]) < 1e-8
                                   and abs(df[-1]) < 1e-6
                                   and diagnostics["tail_at_boundary_minus_five"] < 1e-6
                                   and diagnostics["max_absolute_sampled_residual"] < 1e-6)
    write_json(out / "E5_profile.json", diagnostics)
    table(out / "E5_radial_profile.csv", [dict(radius=x, F=y, derivative=dy, ode_residual=res)
                                        for x, y, dy, res in zip(r, f, df, residual)])
    return solution, diagnostics


def evolve(grid, mode, initial, velocity, radius, config, name, out, omega, end):
    start = perf_counter()
    rho = np.hypot(*grid.images(*grid.xy(), (0, 0)))
    ix = np.argsort(rho.ravel())
    radii = rho.ravel()[ix]
    inner = rho <= radius
    period = min(grid.shape) * grid.a  # The shortest period of these rhombic tori.
    far = rho >= period * .4
    mid = grid.shape[0] // 2, grid.shape[1] // 2
    previous, current = grid.start(initial, velocity, mode)
    steps = round(end / grid.dt)
    stride = max(1, round(config["sample_interval"] / grid.dt))
    series = []
    for step in range(steps + 1):
        following = grid.step(previous, current, mode)
        if step % stride == 0 or step == steps:
            density = grid.energy_density(previous, current, following, mode)
            total = density.sum()
            cumulative = np.cumsum(density.ravel()[ix])
            r_half = radii[np.searchsorted(cumulative, total / 2)]
            series.append(dict(step=step, time=step * grid.dt, energy=total,
                               fraction_in_radius=density[inner].sum() / total,
                               half_energy_radius=r_half, center_amplitude=abs(current[mid]),
                               center_real=current[mid].real, center_imag=current[mid].imag,
                               center_phase=np.angle(current[mid]), charge=grid.charge(current, following),
                               charge_time=(step + 0.5) * grid.dt, far_energy_fraction=density[far].sum() / total))
        previous, current = current, following
    time = np.array([row["time"] for row in series])
    phase = np.unwrap([row["center_phase"] for row in series])
    freq = np.gradient(phase, time)
    energy0, charge0 = series[0]["energy"], series[0]["charge"]
    for row, angle, w in zip(series, phase, freq):
        row["unwrapped_center_phase"] = angle
        row["center_phase_frequency"] = w
        row["energy_drift_relative"] = row["energy"] / energy0 - 1
        row["charge_drift_relative"] = row["charge"] / charge0 - 1 if charge0 else ""
    table(out / f"E5_{name}.csv", series)
    second_half = time >= time[-1] / 2
    omega_measured = np.polyfit(time[second_half], phase[second_half], 1)[0] if charge0 else None
    stats = dict(name=name, mode=mode, shape=grid.shape, a=grid.a, dt=grid.dt, radius=radius,
                 steps=steps, seconds=perf_counter() - start, shortest_period=period,
                 strict_return_steps=int(np.ceil((period - config["profile_boundary"] - radius) / grid.a)),
                 first=series[0], last=series[-1],
                 expected_turns=time[-1] * omega / (2 * np.pi) if charge0 else None,
                 measured_turns=(phase[-1] - phase[0]) / (2 * np.pi) if charge0 else None,
                 omega_fit_second_half=omega_measured,
                 peak_far_fraction=max(row["far_energy_fraction"] for row in series),
                 min_core_fraction=min(row["fraction_in_radius"] for row in series),
                 max_abs_energy_drift=max(abs(row["energy_drift_relative"]) for row in series),
                 max_abs_charge_drift=max(abs(row["charge_drift_relative"]) for row in series) if charge0 else None)
    return stats, series


def e5(out, config, base, quick=False):
    omega = np.sqrt(config["omega_squared"])
    radius = config["radius"]
    runs, waveforms = [], {}

    def run_grid(settings):
        n = 64 if quick else settings["n"]
        return Grid((n, n), settings["a"], base["c0"], settings["dt"])

    def record(name, grid, initial, velocity, end):
        stats, points = evolve(grid, config["runs"][name]["mode"], initial, velocity, radius,
                               config, name, out, omega, end)
        runs.append(stats)
        waveforms[name] = points
        print(f"E5 {name}: {grid.shape[0]} x {grid.shape[1]}, {stats['steps']} steps, {stats['seconds']:.2f} s",
              flush=True)

    settings = config["runs"]["linear_bump"]
    grid = run_grid(settings)
    rho = np.hypot(*grid.images(*grid.xy(), (0, 0)))
    bump = np.exp(-0.5 * (rho / config["bump_sigma"]) ** 2).astype(np.complex128)
    record("linear_bump", grid, bump, np.zeros_like(bump), 4 if quick else config["bump_end"])

    profile_start = perf_counter()
    try:
        solution, profile_stats = profile(config, base["c0"], out)
    except (RuntimeError, ValueError, FloatingPointError) as error:
        profile_stats = dict(accepted=False, stage="radial_bvp", message=str(error))
        write_json(out / "E5_profile.json", profile_stats)
    profile_stats["seconds"] = perf_counter() - profile_start
    if profile_stats["accepted"]:
        base_dt = base["dt"]
        target_steps = round(config["turns"] * 2 * np.pi / (omega * base_dt))
        duration = 8 if quick else target_steps * base_dt
        for name, settings in config["runs"].items():
            if name == "linear_bump" or (quick and name not in ("linear_profile", "qball")):
                continue
            grid = run_grid(settings)
            rho = np.hypot(*grid.images(*grid.xy(), (0, 0)))
            field = solution.sol(np.minimum(rho, config["profile_boundary"]))[0].astype(np.complex128)
            field[rho >= config["profile_boundary"]] = 0
            record(name, grid, field, 1j * omega * field, duration)
            if name != "linear_profile":
                residual = grid.acceleration(field, "nonlinear") + config["omega_squared"] * field
                runs[-1]["initial_grid_residual_max"] = np.abs(residual).max()

    if not quick:
        labels = dict(linear_bump="Linear, Gaussian", linear_profile="Linear, same profile",
                      qball="Nonlinear", qball_dt="Nonlinear, dt = 0.1",
                      qball_fine="Nonlinear, a = 0.75", qball_larger="Nonlinear, larger torus")
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained", sharex=True)
        keys = (("fraction_in_radius", f"Energy fraction within r = {radius:g}"),
                ("half_energy_radius", "Half-energy radius"),
                ("center_amplitude", "Center amplitude"),
                ("energy_drift_relative", "Relative energy change"))
        for ax, (key, label) in zip(axes.flat, keys):
            for name, data in waveforms.items():
                if name == "qball_larger":
                    continue  # Its curve overlaps the baseline, and the CSV retains both.
                ax.plot([row["time"] for row in data], [row[key] for row in data], label=labels[name])
            ax.set(ylabel=label, xlabel="Model time")
        axes[0, 0].legend(loc="best", fontsize=8)
        save(fig, out / "E5_localization.png")
    return dict(profile=profile_stats, runs=runs)
