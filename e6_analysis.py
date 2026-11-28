"""Reduce the E6 histories and render the comparison figures."""

import numpy as np
from experiments import save
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm

from experiment_e6 import RUNS


def values(rows, key):
    return np.array([row[key] for row in rows], dtype=float)


def trace(result, key):
    return values(result["rows"], key)


def suffix_start(time, bad):
    indices = np.flatnonzero(bad)
    if not len(indices):
        return float(time[0])
    if indices[-1] == len(time) - 1:
        return None
    return float(time[indices[-1] + 1])


def timing(result, cfg):
    t = trace(result, "time")
    fraction = trace(result, "P_near_energy_sites") / result["rows"][0]["P_energy"]
    moving = trace(result, "P_near_moving_energy_sites") / result["rows"][0]["P_energy"]
    near = trace(result, "P_core_energy")
    cleared_center = suffix_start(t, fraction > cfg["leave_fraction"])
    moving_known = np.isfinite(moving)
    # A destroyed core has no moving window. Its position and phase remain unavailable.
    if moving_known.all():
        cleared = suffix_start(t, np.maximum(fraction, moving) > cfg["leave_fraction"])
    else:
        cleared = cleared_center
    meeting = t[near >= .5 * near.max()]
    return dict(meeting=[meeting[0], meeting[-1]], meeting_peak=t[near.argmax()],
                cleared=cleared, cleared_at_origin=cleared_center,
                P_near_peak_fraction=fraction.max())


def fit(t, y):
    if len(t) < 3 or not np.isfinite(y).all():
        return None
    slope, intercept = np.polyfit(t - t.mean(), y, 1)
    residual = y - (intercept + slope * (t - t.mean()))
    return dict(mean=y.mean(), slope=slope, start=y[0], end=y[-1],
                residual_rms=np.sqrt(np.mean(residual**2)), residual_range=np.ptp(residual))


def flux_stats(result, cfg):
    f = result["flux"]
    t = values(f, "time")
    direction = result["case"].direction
    incoming, outgoing = ("left", "right") if direction > 0 else ("right", "left")

    def channel(run, side):
        return values(f, f"{run}_flux_{side}")

    p_in = channel("P", incoming)
    i_peak = np.argmin(p_in)
    # Begin the return gate once the control's inward current has subsided.
    start = suffix_start(t[i_peak:], p_in[i_peak:] < .01 * p_in[i_peak])
    initial_wave = result["rows"][0]["P_energy"]
    start_gate = t >= start if start is not None else np.zeros(len(t), dtype=bool)

    def integral(z, gate):
        return np.trapezoid(z[gate], t[gate])

    def compare(side, gate):
        flux = {run: integral(channel(run, side), gate) for run in RUNS}
        flux["excess"] = flux["SP"] - flux["S"] - flux["P"]
        flux["excess_over_wave_energy"] = flux["excess"] / initial_wave
        flux["P_inward"] = integral(np.maximum(-channel("P", side), 0), gate)
        flux["P_outward"] = integral(np.maximum(channel("P", side), 0), gate)
        return flux

    reflection = compare(incoming, start_gate) if start is not None else None
    if reflection:
        excess = channel("SP", incoming) - channel("S", incoming) - p_in
        reflection["excess_peak_time"] = t[np.argmax(np.where(start_gate, excess, -np.inf))]
        reflection["early_excess_net"] = integral(excess, t < start)
    transmission = compare(outgoing, np.ones(len(t), dtype=bool))
    transmission["cumulative_90pct_time"] = None
    positive = np.maximum(channel("P", outgoing), 0)
    accumulated = np.r_[0., np.cumsum(.5 * np.diff(t) * (positive[:-1] + positive[1:]))]
    if accumulated[-1] > 0:
        transmission["cumulative_90pct_time"] = t[np.searchsorted(accumulated, .9 * accumulated[-1])]
    guard = t <= cfg["flux_guard_end"]
    guarded = dict(end=t[guard][-1], transmission=compare(outgoing, guard))
    guarded["reflection"] = compare(incoming, guard & start_gate) if start is not None else None
    return dict(incoming_side=incoming, outgoing_side=outgoing, return_gate_start=start,
                initial_wave_energy=initial_wave, reflection=reflection, transmission=transmission,
                guarded=guarded)


def summarize(result, cfg, late_start):
    time = trace(result, "time")
    early = time <= cfg["background_end"]
    late = time >= late_start if late_start is not None else np.zeros(len(time), dtype=bool)
    t = time[late]
    near = trace(result, "P_near_energy_sites") / result["rows"][0]["P_energy"]
    p_energy = result["rows"][0]["P_energy"]
    moving_near = trace(result, "P_near_moving_energy_sites") / p_energy
    moving_inner = trace(result, "P_core_moving_energy_sites") / p_energy
    s_energy = trace(result, "S_core_energy")
    bg, fits = {}, {}
    keys = ("x", "y", "energy", "charge", "r50", "amplitude", "shell_energy")
    series = {key: trace(result, f"delta_{key}") for key in keys}
    series["phase"] = trace(result, "phase")
    series["overlap_loss"] = 1 - trace(result, "overlap")
    series["energy_fraction_of_initial_S_core"] = series["energy"] / s_energy[0]
    series["S_x"] = trace(result, "S_core_x")
    series["S_y"] = trace(result, "S_core_y")
    series["S_shell"] = trace(result, "S_core_shell_energy")
    series["SP_shell"] = trace(result, "SP_core_shell_energy")
    series["P_shell"] = trace(result, "P_shell_energy")
    series["D_L2"] = trace(result, "D_L2")
    series["D_L2_r18"] = trace(result, "D_L2_r18")
    for name, y in series.items():
        finite = y[early & np.isfinite(y)]
        bg[name] = np.max(abs(finite)) if len(finite) else None
        mid = t.mean() if len(t) else np.nan
        fits[name] = dict(full=fit(t, y[late]), first=fit(time[late & (time <= mid)], y[late & (time <= mid)]),
                          second=fit(time[late & (time >= mid)], y[late & (time >= mid)]))
    global_stats = {}
    for name in RUNS:
        e, q = trace(result, f"{name}_energy"), trace(result, f"{name}_charge")
        global_stats[name] = dict(E0=e[0], Q0=q[0], E_end=e[-1], Q_end=q[-1],
                                  max_abs_relative_E=np.max(abs(e / e[0] - 1)),
                                  max_abs_Q=np.max(abs(q - q[0])),
                                  max_abs_relative_Q=np.max(abs(q / q[0] - 1)),
                                  max_far_energy_fraction=np.max(trace(result, f"{name}_far_energy") / e))
    turns = None
    if len(t) > 1:
        phase = trace(result, "S_core_phase")[late]
        if np.isfinite(phase).all():
            unwrapped = np.unwrap(phase)
            turns = (unwrapped[-1] - unwrapped[0]) / (2 * np.pi)
    valid = {name: trace(result, f"{name}_core_valid").astype(bool) for name in ("S", "SP")}
    return dict(timing=timing(result, cfg), late_interval=[t[0], t[-1]] if len(t) else None,
                late_control_turns=turns, late_max_P_near_fraction=near[late].max() if len(t) else None,
                late_max_P_near_moving_fraction=np.nanmax(moving_near[late])
                if np.isfinite(moving_near[late]).any() else None,
                late_max_P_core_moving_fraction=np.nanmax(moving_inner[late])
                if np.isfinite(moving_inner[late]).any() else None,
                late_min_overlap=1 - np.nanmax(series["overlap_loss"][late])
                if np.isfinite(series["overlap_loss"][late]).any() else None,
                first_invalid_core={name: time[~mask][0] if not mask.all() else None
                                    for name, mask in valid.items()},
                initial_overlap=result["overlap"], background_max_abs=bg, fits=fits,
                max_D_L2=trace(result, "D_L2").max(), max_D_L2_r18=trace(result, "D_L2_r18").max(),
                global_conservation=global_stats, flux=flux_stats(result, cfg))


def periodic_bounds(result, cfg, profile_boundary):
    # Distances from copies of the two prepared supports to the central r=18 circle.
    grid = result["grid"]
    nq, nr = np.array(grid.shape) * grid.a
    if min(nq, nr) <= 2 * (cfg["offset"] + max(cfg["sigmas"]) * 4 + cfg["shell_radii"][1]):
        raise ValueError("Configured torus is too small for the E6 supports.")
    vectors = np.array([(i * nq + j * nr / 2, j * nr * np.sqrt(3) / 2)
                        for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
    center = np.array([result["case"].direction * -cfg["offset"], 0.])
    outer = cfg["shell_radii"][1]
    clearance = min(np.linalg.norm(vectors, axis=1).min() - profile_boundary,
                    np.linalg.norm(vectors + center, axis=1).min() - 4 * max(cfg["sigmas"])) - outer
    def detector_clearance(copies):
        dx = np.min(np.abs(copies[:, :1] - np.array([-cfg["detector_x"], cfg["detector_x"]])), axis=1)
        dy = np.maximum(np.abs(copies[:, 1]) - cfg["detector_half_height"], 0)
        return np.hypot(dx, dy).min()
    cut_clearance = min(detector_clearance(vectors) - profile_boundary,
                        detector_clearance(vectors + center) - 4 * max(cfg["sigmas"]))
    k = np.linspace(-np.pi, np.pi, 501)
    q, r = np.meshgrid(k, k, indexing="ij")
    w2 = 1 + 2 * grid.edge_weight * (3 - np.cos(q) - np.cos(r) - np.cos(q-r))
    dq = np.sin(q) + np.sin(q-r)
    dr = np.sin(r) - np.sin(q-r)
    factor = grid.a * grid.edge_weight / np.sqrt(w2 * (1 - grid.dt**2 * w2 / 4))
    vg = factor * np.hypot(dq + dr / 2, np.sqrt(3) * dr / 2)
    return dict(path_lower_bound_to_r18=clearance,
                stencil_earliest_time_from_compact_supports=clearance * grid.dt / grid.a,
                sampled_linear_max_group_speed=vg.max(),
                estimated_fastest_group_return_to_r18=clearance / vg.max(),
                estimated_fastest_group_return_to_detectors=cut_clearance / vg.max())


def overview(out, result, cfg):
    x, y = result["xy"]
    frames = result["frames"]
    fig, axes = plt.subplots(2, len(frames), figsize=(13, 5.7), constrained_layout=True, sharex=True, sharey=True)
    emax = max(f["SP"].max() for f in frames.values())
    dmax = max(f["D"].max() for f in frames.values())
    for column, (t, data) in enumerate(frames.items()):
        for row, key, vmax in ((0, "SP", emax), (1, "D", dmax)):
            ax = axes[row, column]
            image = ax.tripcolor(x, y, np.maximum(data[key], vmax * 1e-6), shading="gouraud",
                                 cmap="magma", norm=LogNorm(vmax * 1e-6, vmax))
            ax.set(xlim=(-84, 84), ylim=(-39, 39), aspect="equal")
            ax.add_patch(plt.Circle((0, 0), cfg["core_radius"], color="white", fill=False, alpha=.6))
            for cut in (-cfg["detector_x"], cfg["detector_x"]):
                ax.axvline(cut, color="white", ls=":", alpha=.45)
            if row == 0:
                ax.set_title(f"t = {t:g}")
            else:
                ax.set_xlabel("x")
            if column == len(frames) - 1:
                fig.colorbar(image, ax=axes[row, :], shrink=.75,
                             label="Плотность энергии SP" if row == 0 else "|D|²")
        if column == 0:
            axes[0, column].annotate("", xy=(-cfg["detector_x"] - 3, 19),
                                    xytext=(-cfg["offset"], 19),
                                    arrowprops=dict(arrowstyle="->", color="white"))
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    fig.suptitle(f"E6 · пакет A = {result['case'].amplitude:g}, подход слева")
    save(fig, out / "E6_overview.png")


def histories(out, cases, stats, primary):
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    keys = ("delta_x", "phase", "delta_energy", "delta_charge")
    labels = ("Δx (модельная длина)", "Δφ (рад)", "ΔE ядра", "ΔQ ядра")
    for result in cases:
        case = result["case"]
        t = trace(result, "time")
        for ax, key in zip(axes, keys):
            ax.plot(t, trace(result, key), label=case.name, lw=1.15)
    for ax, label in zip(axes, labels):
        ax.axhline(0, color=".75", lw=.7)
        ax.axvspan(*stats[primary]["timing"]["meeting"], alpha=.14, color="tab:orange")
        if stats[primary]["late_interval"]:
            ax.axvspan(*stats[primary]["late_interval"], alpha=.10, color="tab:green")
        ax.set_ylabel(label)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("Модельное время")
    fig.suptitle("Отклик ядра · оранжевый: встреча, зелёный: поздний интервал")
    save(fig, out / "E6_core_response.png")


def flux_plot(out, result, stats):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    t = values(result["flux"], "time")
    for side, ax in zip(("left", "right"), axes):
        s, p, sp = (values(result["flux"], f"{run}_flux_{side}") for run in RUNS)
        ax.plot(t, p, label="P", lw=1)
        ax.plot(t, sp, label="SP", lw=1)
        ax.plot(t, sp - s - p, label="SP − S − P", lw=1)
        ax.axhline(0, color=".7", lw=.7)
        ax.set_ylabel("Левый срез" if side == "left" else "Правый срез")
    gate = stats["flux"]["return_gate_start"]
    if gate is not None:
        axes[0].axvspan(gate, t[-1], color="tab:green", alpha=.1)
    axes[0].legend()
    axes[-1].set_xlabel("Модельное время")
    fig.suptitle("Поток энергии через срезы · положительный направлен наружу")
    save(fig, out / "E6_flux.png")
