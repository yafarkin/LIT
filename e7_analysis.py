"""Estimate clock rates and transfer the free-motion calibration to E6."""

import csv
from itertools import product

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from experiments import table

METHODS = ("center", "template")
WINDOWS = ("full", "first", "second", "quarter1", "quarter2", "quarter3", "quarter4")
E6_CASES = {"base": "A0.2", "half": "dt_half", "fine": "fine"}


def array(rows, key):
    return np.array([row[key] for row in rows], dtype=float)


def read_rows(path):
    def parse(value):
        if value in ("True", "False", ""):
            return {"True": True, "False": False, "": None}[value]
        return float(value)

    with path.open(newline="") as file:
        return [{key: parse(value) for key, value in row.items()} for row in csv.DictReader(file)]


def slope(t, y):
    time = t - t.mean()
    return np.dot(time, y - y.mean(axis=0)) / np.dot(time, time)


def windows(start, stop):
    cuts = np.linspace(start, stop, 5)
    return dict(zip(WINDOWS, [(start, stop), (start, cuts[2]), (cuts[2], stop),
                              *zip(cuts[:-1], cuts[1:])]))


def grid_periodic_error(time, positions, phase):
    centered_time = time - time.mean()
    x = np.column_stack((np.ones(len(time)), centered_time))
    trend = x @ np.linalg.lstsq(x, phase, rcond=None)[0]
    residual = phase - trend
    if np.linalg.norm(np.ptp(positions, axis=0)) < 1:
        return dict(phase_residual_rms=np.std(residual), lattice_peak_to_peak=None,
                    lattice_slope_change=None)
    # Short reciprocal vectors of the triangular lattice. SVD drops coincident
    # harmonics when a trajectory follows a symmetry axis.
    angles = 2 * np.pi * np.column_stack((positions, positions.sum(axis=1)))
    waveforms = np.column_stack((np.sin(angles), np.cos(angles)))
    waveforms -= x @ np.linalg.lstsq(x, waveforms, rcond=None)[0]
    u, singular, vh = np.linalg.svd(waveforms, full_matrices=False)
    basis = u[:, singular > singular[0] * 1e-3]
    periodic = basis @ (basis.T @ residual)
    # For the slope sensitivity, use the same independent modes in the original,
    # undetrended design. That retains any correlation with the overall trend.
    original = np.column_stack((np.sin(angles), np.cos(angles)))
    design = np.column_stack((x, original @ vh[:basis.shape[1]].T))
    fitted_slope = np.linalg.lstsq(design, phase, rcond=None)[0][1]
    return dict(phase_residual_rms=np.std(residual), lattice_peak_to_peak=np.ptp(periodic),
                lattice_slope_change=fitted_slope - slope(time, phase))


def group_speed(grid):
    k = np.linspace(-np.pi, np.pi, 501)
    q, r = np.meshgrid(k, k, indexing="ij")
    w2 = 1 + 2 * grid.edge_weight * (3 - np.cos(q) - np.cos(r) - np.cos(q-r))
    dq = np.sin(q) + np.sin(q-r)
    dr = np.sin(r) - np.sin(q-r)
    factor = grid.a * grid.edge_weight / np.sqrt(w2 * (1 - grid.dt**2 * w2 / 4))
    return np.max(factor * np.hypot(dq + dr / 2, np.sqrt(3) * dr / 2))


def analyze_clock(run, cfg, e5, max_group_speed):
    rows, case, grid = (run[key] for key in ("rows", "case", "grid"))
    t = array(rows, "time")
    xy = np.column_stack((array(rows, "x"), array(rows, "y")))
    qr = np.column_stack((array(rows, "q"), array(rows, "r")))
    phases = {method: array(rows, f"{method}_phase_unwrapped") for method in METHODS}
    fit_windows = {}
    for name, (start, stop) in windows(cfg["late_start"], cfg["end"]).items():
        take = (t >= start - 1e-9) & (t <= stop + 1e-9)
        if not np.isfinite(xy[take]).all():
            fit_windows[name] = None
            continue
        speed = np.array([slope(t[take], position[take]) for position in xy.T])
        norm = np.linalg.norm(speed)
        fit_windows[name] = dict(interval=[t[take][0], t[take][-1]],
                                 vx=speed[0], vy=speed[1], speed=norm,
                                 beta=norm / grid.c0, theory_ratio=np.sqrt(1 - (norm / grid.c0)**2),
                                 **{f"omega_{key}": slope(t[take], value[take])
                                    for key, value in phases.items()})
    valid = array(rows, "valid").astype(bool)
    e, q = array(rows, "energy"), array(rows, "charge")
    near, core = array(rows, "near_energy"), array(rows, "core_energy")
    late = t >= cfg["late_start"]
    periodic = {}
    if valid[late].all():
        periodic = {key: grid_periodic_error(t[late], qr[late], value[late]) for key, value in phases.items()}
        periodic["difference"] = grid_periodic_error(t[late], qr[late],
                                                      (phases["center"] - phases["template"])[late])
    max_core_speed = np.nanmax(np.hypot(*(np.diff(xy, axis=0) / np.diff(t)[:, None]).T))
    shortest_period = min(grid.shape) * grid.a
    available = shortest_period - e5["profile_boundary"] - cfg["near_radius"]
    full_turns = ((phases["center"][late][-1] - phases["center"][late][0]) / (2 * np.pi)
                  if valid[late].all() else None)
    nodal = [row for row in rows if row["e5_nodal_fraction"] is not None]
    return dict(name=case.name, resolution=case.resolution, initial_beta=case.fraction,
                angle_deg=case.angle_deg, a=grid.a, dt=grid.dt, c0=grid.c0, shape=grid.shape,
                fits=fit_windows, lattice_phase=periodic, late_turns=full_turns,
                first_invalid=t[~valid][0] if not valid.all() else None,
                conservation=dict(energy_initial=e[0], charge_initial=q[0],
                                  max_rel_energy=np.max(abs(e / e[0] - 1)),
                                  max_abs_charge=np.max(abs(q - q[0])),
                                  max_rel_charge=np.max(abs(q / q[0] - 1))),
                localization=dict(core_energy_initial=core[0], core_energy_final=core[-1],
                                  near_energy_initial=near[0], near_energy_final=near[-1],
                                  core_fraction_final=core[-1]/e[-1],
                                  near_fraction_final=near[-1]/e[-1],
                                  near_initial_relative_loss=(near[0]-near[-1])/near[0],
                                  near_initial_relative_max_loss=(near[0]-near.min())/near[0],
                                  core_r50_final=rows[-1]["core_r50"],
                                  center_amplitude_final=rows[-1]["center_amplitude"],
                                  min_late_coherence=array(rows, "template_coherence")[late].min()),
                torus=dict(shortest_period=shortest_period, sampled_max_massive_group_speed=max_group_speed,
                           max_sampled_core_speed=max_core_speed,
                           shortest_group_return_estimate=available / (max_group_speed + max_core_speed),
                           earliest_stencil_return_estimate=available / (grid.a / grid.dt + max_core_speed)),
                E5_sample=nodal[0] if nodal else None)


def clock_ratios(results, cfg, e5):
    group_speeds = {level: group_speed(next(run["grid"] for run in results
                                          if run["case"].resolution == level))
                    for level in E6_CASES}
    clocks = {run["case"].name: analyze_clock(run, cfg, e5, group_speeds[run["case"].resolution])
              for run in results}
    for case in clocks.values():
        rest = clocks[f"{case['resolution']}_v0"]
        for key, fit in case["fits"].items():
            ref = rest["fits"][key]
            if fit is None or ref is None:
                continue
            for method in METHODS:
                label = f"omega_{method}"
                fit[f"ratio_{method}"] = fit[label] / ref[label]
                fit[f"slow_{method}_pct"] = 100 * (1 - fit[f"ratio_{method}"])
            fit["theory_slow_pct"] = 100 * (1 - fit["theory_ratio"])
            fit["excess_slow_pct"] = fit["slow_center_pct"] - fit["theory_slow_pct"]
        full = case["fits"]["full"]
        if full is None:
            case["reading_spread"] = None
            continue
        maximum = lambda values: max(abs(v) for v in values)
        case["reading_spread"] = dict(
            rate_windows_pct=maximum(f["slow_center_pct"] - full["slow_center_pct"]
                                     for f in case["fits"].values() if f),
            theory_deviation_windows_pct=maximum(f["excess_slow_pct"] - full["excess_slow_pct"]
                                                 for f in case["fits"].values() if f),
            speed_windows=maximum(f["speed"] - full["speed"] for f in case["fits"].values() if f),
            readout_pct=maximum(f["slow_center_pct"] - f["slow_template_pct"]
                                for f in case["fits"].values() if f))
    for case in clocks.values():
        if case["reading_spread"] is None:
            continue
        others = [clocks[f"{level}_v{case['initial_beta']:g}"] for level in E6_CASES
                  if f"{level}_v{case['initial_beta']:g}" in clocks]
        others = [other["fits"]["full"] for other in others if other["fits"]["full"] is not None]
        case["reading_spread"]["resolution_pct"] = (max(f["slow_center_pct"] for f in others)
                                                   - min(f["slow_center_pct"] for f in others)
                                                   if others else None)
        case["reading_spread"]["resolution_theory_deviation_pct"] = (
            max(f["excess_slow_pct"] for f in others) - min(f["excess_slow_pct"] for f in others)
            if others else None)
    return clocks


def clock_table(out, clocks):
    rows = []
    for name, clock in clocks.items():
        for label, fit in clock["fits"].items():
            if fit is None:
                continue
            rows.append(dict(case=name, window=label, start=fit["interval"][0], end=fit["interval"][1],
                             **{key: value for key, value in fit.items() if key != "interval"}))
    table(out / "E7_rates.csv", rows)


def local_speed(time, position, at, width, degree=2):
    result = []
    for center in at:
        offset = time - center
        near = abs(offset) <= width / 2 + 1e-9
        coefficients = np.polynomial.polynomial.polyfit(offset[near], position[near], degree)
        result.append(np.linalg.norm(coefficients[1]))
    return np.array(result)


def calibration(clocks, level, method, fit_window):
    points = [clock["fits"][fit_window] for name, clock in clocks.items()
              if name.startswith(f"{level}_v") and clock["fits"][fit_window] is not None]
    points.sort(key=lambda fit: fit["speed"])
    speed = np.array([fit["speed"] for fit in points])
    speed[0] = 0  # Treat residual center drift of the rest control as round-off.
    omega = np.array([fit[f"omega_{method}"] for fit in points])
    return speed, omega - omega[0]


def expected_phase(time, speed, points, interpolation):
    x, y = points
    if speed.min() < x[0] or speed.max() > x[-1]:
        raise ValueError(f"Speed leaves the calibration range: {speed.min():.6g} to {speed.max():.6g}")
    if interpolation == "pchip_squared":
        rates = PchipInterpolator(x**2, y, extrapolate=False)(speed**2)
    elif interpolation == "linear_squared":
        rates = np.interp(speed**2, x**2, y)
    else:
        rates = PchipInterpolator(x, y, extrapolate=False)(speed)
    return cumulative_trapezoid(rates, time, initial=0)


def analyze_e6(out, e6_summary, rows_by_level, cfg, clocks):
    result = {}
    for level, case in E6_CASES.items():
        rows = rows_by_level[level]
        case_summary = e6_summary["cases"][case]
        control = clocks[f"{level}_v0"]
        e6_settings = case_summary["settings"]
        if (list(e6_settings["shape"]) != list(control["shape"])
                or not np.allclose([e6_settings["a"], e6_settings["dt"], e6_summary["base"]["c0"]],
                                   [control["a"], control["dt"], control["c0"]])):
            raise ValueError(f"E6 and E7 discretizations differ for {level}")
        start, end = case_summary["late_interval"]
        t_full = array(rows, "time")
        late = (t_full >= start - 1e-9) & (t_full <= end + 1e-9)
        time = t_full[late]
        phase = array(rows, "phase")[late]
        observed = phase - phase[0]
        xy = np.column_stack((array(rows, "SP_core_x"), array(rows, "SP_core_y")))
        if not np.isfinite(observed).all() or not np.isfinite(xy).all():
            raise ValueError(f"Missing E6 phase or trajectory for {level}")
        speed = local_speed(t_full, xy, time, cfg["e6_speed_windows"][1])
        points = calibration(clocks, level, "center", "full")
        motion = expected_phase(time, speed, points, "pchip_squared")
        residual = observed - motion
        duration = time[-1] - time[0]

        def fitted_phase(values, mask=None):
            if mask is None:
                mask = np.ones(len(time), dtype=bool)
            return slope(time[mask], values[mask]) * duration

        speed_methods = [local_speed(t_full, xy, time, width, degree)
                         for width, degree in product(cfg["e6_speed_windows"], (1, 2))]
        trial_speed = [expected_phase(time, trial, points, "pchip_squared") for trial in speed_methods]
        trial_cal = [
            expected_phase(time, speed, calibration(clocks, level, method, window), interp)
            for method, window, interp in product(METHODS, WINDOWS,
                                                 ("pchip_squared", "linear_squared", "pchip_speed"))]
        rest_e6_phase = np.unwrap(array(rows, "S_core_phase")[late])
        rest_e6_rate = slope(time, rest_e6_phase)
        rest_e7_rate = control["fits"]["full"]["omega_center"]
        rest_spread = abs(rest_e6_rate - rest_e7_rate) * duration
        fit_e6 = fitted_phase(observed)
        fit_motion = fitted_phase(motion)
        fit_rest = fitted_phase(residual)
        # Each shorter fit is scaled to the full duration for direct comparison.
        sensitivity = []
        windows_used = [(time[0] + left, time[-1] - right)
                        for left, right in product(cfg["e6_boundary_shifts"], repeat=2)]
        windows_used.extend(((time[0], time.mean()), (time.mean(), time[-1])))
        for low, high in windows_used:
            mask = (time >= low - 1e-9) & (time <= high + 1e-9)
            sensitivity.append(dict(start=time[mask][0], end=time[mask][-1],
                                    observed=fitted_phase(observed, mask),
                                    expected=fitted_phase(motion, mask),
                                    residual=fitted_phase(residual, mask)))
        e7_spread = max(abs(fitted_phase(series) - fit_motion) for series in trial_cal)
        speed_spread = max(abs(fitted_phase(series) - fit_motion) for series in trial_speed)
        e6_window_spread = max(abs(row["residual"] - fit_rest) for row in sensitivity)
        envelope = e7_spread + speed_spread + e6_window_spread + rest_spread
        endpoint_calibration = max(abs(series[-1] - motion[-1]) for series in trial_cal)
        endpoint_speed = max(abs(series[-1] - motion[-1]) for series in trial_speed)
        rows_out = [dict(time=t, speed=v, observed_phase=obs, motion_phase=pred,
                         residual_phase=res, observed_trend=fit_e6*(t-time[0])/duration,
                         motion_trend=fit_motion*(t-time[0])/duration,
                         residual_trend=fit_rest*(t-time[0])/duration)
                    for t, v, obs, pred, res in zip(time, speed, observed, motion, residual)]
        table(out / f"E6_comparison_{level}.csv", rows_out)
        result[level] = dict(E6_case=case, interval=[time[0], time[-1]],
                             duration_model_time=duration, speed_min=speed.min(), speed_max=speed.max(),
                             speed_mean=np.trapezoid(speed, time) / duration,
                             calibration_speed_span=[points[0][0], points[0][-1]],
                             endpoint=dict(observed=observed[-1], motion=motion[-1], residual=residual[-1],
                                           calibration_spread=endpoint_calibration,
                                           speed_filter_spread=endpoint_speed),
                             rest_rates=dict(E6=rest_e6_rate, E7=rest_e7_rate),
                             trend=dict(observed=fit_e6, motion=fit_motion, residual=fit_rest,
                                        explained_fraction=fit_motion/fit_e6),
                             uncertainty=dict(calibration=e7_spread, speed_filter=speed_spread,
                                              E6_windows=e6_window_spread, rest_rate=rest_spread,
                                              envelope=envelope),
                             window_sensitivity=sensitivity)
    return result
