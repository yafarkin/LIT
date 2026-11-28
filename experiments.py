"""Initial data, measurements, and plots for experiments E1 to E5."""

from collections import deque
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from field import Grid, NEIGHBORS, norm2


def table(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def e1(out, config, base):
    grid = Grid(tuple(config["shape"]), **base)
    rows, chain = [], []
    for name, location in (("interior", (15, 24)), ("seam", (grid.shape[0] - 1, 24))):
        distance = np.full(grid.shape, -1)
        distance[location] = 0
        queue = deque([location])
        while queue:
            q, r = queue.popleft()
            for dq, dr in NEIGHBORS:
                pos = ((q + dq) % grid.shape[0], (r + dr) % grid.shape[1])
                if distance[pos] == -1:
                    distance[pos] = distance[q, r] + 1
                    queue.append(pos)
        zero = np.zeros(grid.shape, dtype=np.complex128)
        impulse = zero.copy()
        impulse[location] = 1
        # A velocity kick gives the same current, and changes previous at one site.
        kicked = grid.start(zero, impulse, "free")
        reference = grid.start(zero, zero, "free")
        for step in range(config["steps"] + 1):
            delta = kicked[1] - reference[1]
            outside = delta[distance > step]
            nonzero = int(np.count_nonzero(outside))
            rows.append(dict(case=name, step=step, time=step * grid.dt,
                             outside_cells=outside.size, outside_nonzero=nonzero,
                             furthest_nonzero_edge=int(distance[delta != 0].max(initial=-1))))
            assert nonzero == 0
            assert rows[-1]["furthest_nonzero_edge"] == step - 1
            kicked = kicked[1], grid.step(*kicked, "free")
            reference = reference[1], grid.step(*reference, "free")
        sites = [(int((location[0] + i) % grid.shape[0]), location[1]) for i in range(3)]
        for direction in ("A_to_C", "C_to_A"):
            source, _, target = sites if direction == "A_to_C" else sites[::-1]
            previous, current = zero, zero.copy()
            current[source] = 1
            for step in range(3):
                values = [float(current[site].real) for site in sites]
                chain.append(dict(case=name, direction=direction, step=step,
                                  time=step * grid.dt, A_qr=str(sites[0]), B_qr=str(sites[1]),
                                  C_qr=str(sites[2]), A=values[0], B=values[1], C=values[2]))
                if step == 1:
                    assert current[target] == 0 and current[sites[1]] == grid.dt ** 2 * grid.edge_weight
                if step == 2:
                    assert current[target] == (grid.dt ** 2 * grid.edge_weight) ** 2
                previous, current = current, grid.step(previous, current, "free")
    table(out / "E1_cone.csv", rows)
    table(out / "E1_chain.csv", chain)
    return chain


def collision(grid, config, mode, amplitude, end, frame_times):
    mass = int(mode != "free")
    wl, offset = config["wavelength"], config["offset"]
    sigmas = config["sigma_long"], config["sigma_transverse"]
    left, left_v = grid.packet((-offset, 0), 0, wl, amplitude, sigmas, mass, taper=True)
    # Invert both coordinates and phase by pi. Single packets are mirror images.
    q = (2 * (grid.shape[0] // 2) - np.arange(grid.shape[0])) % grid.shape[0]
    r = (2 * (grid.shape[1] // 2) - np.arange(grid.shape[1])) % grid.shape[1]
    right, right_v = -left[np.ix_(q, r)], -left_v[np.ix_(q, r)]
    states = [grid.start(z, v, mode) for z, v in
              ((left, left_v), (right, right_v), (left + right, left_v + right_v))]
    start_norm = np.sqrt(norm2(left).sum())
    x, y = grid.xy()
    image_x, image_y = grid.images(x, y, (0, 0))
    inside = np.hypot(image_x, image_y) <= 20
    mid = grid.shape[0] // 2, grid.shape[1] // 2
    frames = {round(t / grid.dt) for t in frame_times}
    metrics, snapshots = [], []
    if mode == "nonlinear":
        control = grid.start(left, left_v, "massive")
    for step in range(round(end / grid.dt) + 1):
        time = step * grid.dt
        L, R, both = [current for _, current in states]
        D = both - L - R
        d2 = norm2(D)
        peak = np.unravel_index(d2.argmax(), d2.shape)
        total = d2.sum()
        if mode == "nonlinear":
            solo_change = np.sqrt(norm2(L - control[1]).sum()) / start_norm
            control = control[1], grid.step(*control, "massive")
        else:
            solo_change = 0.0
        following = [grid.step(prev, current, mode) for prev, current in states]
        energy = [grid.energy_density(prev, current, nxt, mode).sum()
                  for (prev, current), nxt in zip(states, following)] if mass else [0.0] * 3
        power_L = norm2(L) if mass else None
        metrics.append(dict(step=step, time=time, D_inf_over_A=np.sqrt(d2[peak]) / amplitude,
                            D_l2_over_initial_L=np.sqrt(total) / start_norm,
                            D_squared_fraction_r20=d2[inside].sum() / total if total else 0.,
                            D_peak_x=image_x[peak] if total else 0., D_peak_y=image_y[peak] if total else 0.,
                            L_centroid_x=np.sum(image_x * power_L) / power_L.sum() if mass else "",
                            center_abs_L=abs(L[mid]), center_abs_R=abs(R[mid]), center_abs_sum=abs(both[mid]),
                            solo_L_l2_difference_from_linear_over_initial_L=solo_change,
                            energy_L=energy[0], energy_R=energy[1], energy_both=energy[2]))
        if step in frames:
            snapshots.append((time, L, R, both, D))
        states = [(current, nxt) for (_, current), nxt in zip(states, following)]
    return metrics, snapshots


def plot_free(out, grid, rows, frames):
    fig, axes = plt.subplots(2, len(frames), figsize=(11.5, 5.8), layout="constrained")
    x, y = grid.xy()
    nx, ny = grid.shape
    selection = (slice(nx // 2 - 90, nx // 2 + 91), slice(ny // 2 - 40, ny // 2 + 41))
    limit = max(np.max(np.abs(both.real)) for _, _, _, both, _ in frames)
    cuts = []
    for col, (time, left, right, both, _) in enumerate(frames):
        ax = axes[0, col]
        pcm = ax.pcolormesh(x[selection], y[selection], both[selection].real,
                            cmap="RdBu_r", vmin=-limit, vmax=limit, shading="nearest")
        ax.set(title=f"t = {time:g}", ylim=(-28, 28), xlim=(-58, 58), ylabel="y")
        ax.set_aspect("equal")
        ax = axes[1, col]
        for data, label in ((left, "L"), (right, "R"), (both, "L+R")):
            ax.plot(x[:, ny // 2], data[:, ny // 2].real, label=label, lw=1.3)
        cuts.extend(dict(time=time, x=x0, real_L=l, real_R=r, real_joint=j)
                    for x0, l, r, j in zip(x[:, ny // 2], left[:, ny // 2].real,
                                            right[:, ny // 2].real, both[:, ny // 2].real))
        ax.set(xlabel="x at y = 0", ylabel="Re ψ", ylim=(-1.06 * limit, 1.06 * limit), xlim=(-58, 58))
    axes[1, -1].legend(loc="upper right")
    fig.colorbar(pcm, ax=axes[0, :], label="Re ψ")
    save(fig, out / "E2_waves.png")
    table(out / "E2_center_cuts.csv", cuts)

    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    ax.plot([r["time"] for r in rows], [r["D_inf_over_A"] for r in rows])
    ax.set(xlabel="Model time", ylabel="max |D| / A", title="Free-field superposition error")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    save(fig, out / "E2_superposition.png")


def peak_time(y, dt):
    i = int(np.argmax(y))
    if not 0 < i < len(y) - 1:
        raise RuntimeError("Detector peak lies at the edge of the recording.")
    fractional = 0.5 * (y[i - 1] - y[i + 1]) / (y[i - 1] - 2 * y[i] + y[i + 1])
    return (i + fractional) * dt


def e3(out, config, base):
    grid = Grid(tuple(config["shape"]), **base)
    times = np.arange(round(config["end"] / grid.dt) + 1) * grid.dt
    summary, traces = [], []
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), layout="constrained", sharex=True)
    for ax, (degrees, wl) in zip(axes.flat, ((d, w) for d in config["directions_deg"] for w in config["wavelengths"])):
        angle = np.deg2rad(degrees)
        direction = np.array([np.cos(angle), np.sin(angle)])
        field, velocity = grid.packet((0, 0), angle, wl, 1.,
                                      (config["sigma_long"], config["sigma_transverse"]), taper=True)
        windows = []
        sl, st = config["detector_sigma"]
        distance = config["detectors"][1] - config["detectors"][0]
        for offset in config["detectors"]:
            x, y = grid.images(*grid.xy(), direction * offset)
            long = direction[0] * x + direction[1] * y
            trans = -direction[1] * x + direction[0] * y
            ell2 = (long / sl) ** 2 + (trans / st) ** 2
            mask = ell2 <= 16
            weights = np.exp(-ell2[mask] / 2)
            windows.append((mask, weights / weights.sum()))
        previous, current = grid.start(field, velocity, "free")
        signal = np.empty((len(times), 2))
        centroid = np.empty(len(times))
        x, y = grid.images(*grid.xy(), (0, 0))
        projected = (direction[0] * x + direction[1] * y).ravel()
        for i, t in enumerate(times):
            for j, (mask, weights) in enumerate(windows):
                signal[i, j] = np.sum(weights * norm2(current[mask]))
            power = norm2(current).ravel()
            centroid[i] = np.sum(projected * power) / power.sum()
            previous, current = current, grid.step(previous, current, "free")
        signals = signal / signal.max(axis=0)
        first, second = (peak_time(y, grid.dt) for y in signals.T)
        above = [np.flatnonzero(y >= 0.5) for y in signals.T]
        assert 0 < first < second < times[-1] and all(
            i[0] > 0 and i[-1] < len(times) - 1 and np.all(np.diff(i) == 1) for i in above)
        assert signals[-1].max() < .15 and centroid[-1] > config["detectors"][1]
        # Alternate arrival uses the midpoint of the half-maximum interval, with
        # fractional steps from linear interpolation at both crossings.
        half_midpoints = []
        for y, i in zip(signals.T, above):
            front, back = i[0], i[-1]
            rise = np.interp(.5, y[front - 1:front + 1], times[front - 1:front + 1])
            fall = np.interp(.5, y[back:back + 2][::-1], times[back:back + 2][::-1])
            half_midpoints.append((rise + fall) / 2)
        delta = second - first
        speed = distance / delta
        alternate_speed = distance / np.diff(half_midpoints)[0]
        t = np.linspace(-22, 22, 301)
        shape_corr = np.corrcoef(np.interp(t + first, times, signals[:, 0]),
                                 np.interp(t + second, times, signals[:, 1]))[0, 1]
        assert shape_corr > .95
        bonds = grid.a * np.array([[1, 0], [.5, np.sqrt(3) / 2], [.5, -np.sqrt(3) / 2]])
        projection = bonds @ direction
        phase = 2 * np.pi / wl * projection
        w = np.sqrt(2 * grid.edge_weight * np.sum(1 - np.cos(phase)))
        predicted = grid.edge_weight * np.sum(np.sin(phase) * projection) / (
            w * np.sqrt(1 - (grid.dt * w / 2) ** 2))
        summary.append(dict(angle_deg=degrees, wavelength=wl, detector_distance=distance,
                            arrival_1=first, arrival_2=second, travel_time=delta, speed=speed,
                            speed_over_c0=speed / grid.c0, half_height_midpoint_speed=alternate_speed,
                            arrival_method_sensitivity=abs(speed - alternate_speed),
                            aligned_shape_correlation=shape_corr, predicted_carrier_group_speed=predicted,
                            centroid_at_arrival_1=np.interp(first, times, centroid),
                            centroid_at_arrival_2=np.interp(second, times, centroid), last_relative_signal=signals[-1].max()))
        traces.extend(dict(angle_deg=degrees, wavelength=wl, time=t, detector_1=p1, detector_2=p2, centroid=c)
                      for t, (p1, p2), c in zip(times, signal, centroid))
        ax.plot(times, signals)
        ax.axvline(first, color="C0", alpha=.4, lw=1)
        ax.axvline(second, color="C1", alpha=.4, lw=1)
        ax.set(title=f"{degrees}°, λ = {wl:g}", ylabel="Relative detector power", xlabel="Model time")
    axes[0, 0].legend(["Near detector", "Far detector"], loc="upper right", fontsize=8)
    save(fig, out / "E3_detectors.png")
    table(out / "E3_speed.csv", summary)
    table(out / "E3_traces.csv", traces)
    return summary


def e4(out, config, base):
    grid = Grid(tuple(config["shape"]), **base)
    end, frames = config["massive"]["end"], config["massive"]["frames"]
    summary, maps = [], []
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharex=True)
    for axcol, amplitude in enumerate(config["massive"]["amplitudes"]):
        for mode in ("massive", "nonlinear"):
            rows, snapshots = collision(grid, config, mode, amplitude, end, frames)
            table(out / f"E4_{mode}_{amplitude:g}.csv", rows)
            time = [r["time"] for r in rows]
            ax = axes[0, axcol]
            ax.plot(time, [r["D_l2_over_initial_L"] for r in rows], label=f"D, {mode}")
            if mode == "nonlinear":
                ax.plot(time, [r["solo_L_l2_difference_from_linear_over_initial_L"] for r in rows],
                        "--", label="Solo L change vs. linear")
                maps.append((amplitude, snapshots))
            ax.set(title=f"Initial amplitude {amplitude:g}", ylabel="Relative field L² norm", ylim=(-1e-7, None))
            ax.set_yscale("symlog", linthresh=1e-6)
            ax.legend(fontsize=8)
            ax = axes[1, axcol]
            start = rows[0]["energy_both"]
            ax.plot(time, [(r["energy_both"] - start) / start for r in rows], label=mode)
            ax.set(xlabel="Model time", ylabel="Relative total energy change")
            ax.legend(fontsize=8)
            s = dict(amplitude=amplitude, mode=mode,
                     peak=max(rows, key=lambda r: r["D_l2_over_initial_L"]), last=rows[-1],
                     frames=[min(rows, key=lambda r: abs(r["time"] - t)) for t in frames],
                     max_energy_change=max(abs(r["energy_both"] / start - 1) for r in rows),
                     max_D_inf_over_A=max(r["D_inf_over_A"] for r in rows))
            if mode == "massive":
                assert s["max_D_inf_over_A"] < 1e-10
            summary.append(s)
    save(fig, out / "E4_interaction_and_energy.png")

    fig, axes = plt.subplots(len(maps), len(frames), figsize=(10, 5), squeeze=False, layout="constrained")
    x, y = grid.xy()
    nx, ny = grid.shape
    cut = (slice(nx // 2 - 90, nx // 2 + 91), slice(ny // 2 - 45, ny // 2 + 46))
    vmax = max(np.abs(snapshot[-1]).max() / amp for amp, snapshots in maps for snapshot in snapshots)
    for axrow, (amp, snapshots) in zip(axes, maps):
        for ax, (t, _, _, _, d) in zip(axrow, snapshots):
            pcm = ax.pcolormesh(x[cut], y[cut], np.maximum(np.abs(d[cut]) / amp, 1e-5), shading="nearest",
                                norm=LogNorm(vmin=1e-5, vmax=vmax), cmap="magma")
            ax.set(title=f"A = {amp:g}, t = {t:g}", xlim=(-57, 57), ylim=(-36, 36), xlabel="x", ylabel="y")
            ax.set_aspect("equal")
    fig.colorbar(pcm, ax=axes, label="|D| / A", extend="min")
    save(fig, out / "E4_difference_maps.png")
    return summary
