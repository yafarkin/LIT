"""Collision of a wave packet with the E5 rotating profile."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates

from experiments import table
from progress import track_progress
from field import EDGES, Grid, norm2

MODE = "nonlinear"
RUNS = ("S", "P", "SP")


@dataclass(frozen=True)
class Case:
    name: str
    amplitude: float
    phase: float = 0.0
    direction: int = 1
    fine: bool = False
    half_dt: bool = False


class Core:
    def __init__(self, grid, cfg):
        self.a = grid.a
        self.radius = cfg["core_radius"]
        self.tracking_radius = cfg["tracking_radius"]
        self.shell = cfg["shell_radii"]
        self.n = int(np.ceil((self.shell[1] + 44) * 1.6 / grid.a))
        i, j = np.array(grid.shape) // 2
        self.patch = np.s_[i-self.n:i+self.n+1, j-self.n:j+self.n+1]
        self.x, self.y = (v[self.patch] for v in grid.xy())
        # Midpoint quadrature with equal-area radial bins and equally spaced angles.
        angle = np.arange(96) * (2 * np.pi / 96)
        self.core_xy = self.disk(0, self.radius, 40, angle)
        self.shell_xy = self.disk(*self.shell, 40, angle)
        self.center_xy = np.zeros((2, 1))

    @staticmethod
    def disk(inner, outer, count, angle):
        squared_edges = np.linspace(inner**2, outer**2, count + 1)
        radius = np.sqrt((squared_edges[1:] + squared_edges[:-1]) / 2)
        xy = np.array([radius[:, None] * np.cos(angle), radius[:, None] * np.sin(angle)])
        return xy, np.sqrt(squared_edges), np.pi * (outer**2 - inner**2) / count / len(angle)

    def sample(self, patch, center, xy):
        x, y = xy + np.asarray(center).reshape((2,) + (1,) * (xy.ndim - 1))
        r = y / (self.a * np.sqrt(3) / 2)
        q = x / self.a - r / 2
        return map_coordinates(patch, [self.n + q, self.n + r], order=3)

    def track(self, density, old):
        # Recenter a smoothly weighted window on the energy peak.
        center = np.array(old)
        for _ in range(24):
            distance2 = (self.x - center[0])**2 + (self.y - center[1])**2
            weights = density * np.maximum(1 - distance2 / self.tracking_radius**2, 0)**2
            total = weights.sum()
            if total <= 0:
                break
            point = np.array([(weights * v).sum() / total for v in (self.x, self.y)])
            change = np.linalg.norm(point - center)
            center = point
            if change < 1e-8:
                break
        return center

    def energy_in(self, energy, center, quadrature):
        xy, _, weight = quadrature
        return np.maximum(self.sample(energy, center, xy), 0) * weight

    def measure(self, grid, density, current, following, old, reference_energy):
        local = density[self.patch] / grid.area
        center = self.track(local, old)
        xy, edges, weight = self.core_xy
        rings = self.energy_in(local, center, self.core_xy)
        cumulative = np.r_[0., np.cumsum(rings.sum(axis=1))]
        energy = cumulative[-1]
        r50 = np.interp(energy / 2, cumulative, edges)
        field = current[self.patch]
        core_field = self.sample(field, center, xy)
        amplitude = abs(self.sample(field, center, self.center_xy)[0])
        charge = 2 / grid.dt * (field.conj() * following[self.patch]).imag
        shell = self.energy_in(local, center, self.shell_xy).sum()
        charge = self.sample(charge, center, xy).sum() * weight
        in_range = np.hypot(*center) < 40
        valid = bool(in_range and amplitude > .35 and r50 < 4.5
                     and energy > .3 * (reference_energy or energy))
        return center, core_field, dict(
            x=center[0], y=center[1], energy=energy, charge=charge, r50=r50,
            amplitude=amplitude, shell_energy=shell, valid=valid)


class Detectors:
    def __init__(self, grid, x, y, config):
        # Each cut is crossed by single lattice edges, oriented outwards.
        cut, height = config["detector_x"], config["detector_half_height"]
        self.cuts = []
        for sign in (-1, 1):
            inside, outside = [], []
            for dq, dr in EDGES + tuple((-q, -r) for q, r in EDGES):
                target = np.roll(sign * x, (-dq, -dr), axis=(0, 1))
                ii, jj = np.where((sign * x <= cut) & (target > cut)
                                  & (abs(target - sign * x) <= grid.a * 1.01)
                                  & (abs(y + grid.a * np.sqrt(3) * dr / 4) < height))
                inside.extend(np.ravel_multi_index((ii, jj), grid.shape))
                outside.extend(np.ravel_multi_index(
                    ((ii + dq) % grid.shape[0], (jj + dr) % grid.shape[1]), grid.shape))
            self.cuts.append((np.array(inside), np.array(outside)))
        self.factor = -grid.area * grid.edge_weight / (2 * grid.dt)

    def flux(self, previous, current, following):
        pp, zz, ff = (layer.ravel() for layer in (previous, current, following))
        return [self.factor * np.vdot(ff[i] + ff[j] - pp[i] - pp[j], zz[j] - zz[i]).real
                for i, j in self.cuts]


def run_case(out, cfg, base, e5, solution, case, capture=False, recorder=None, progress_label=None):
    tic = perf_counter()
    shape = tuple(cfg["fine_shape"] if case.fine else cfg["shape"])
    a = cfg["fine_a"] if case.fine else base["a"]
    dt = base["dt"] / (2 if case.half_dt else 1)
    grid = Grid(shape, a, base["c0"], dt)
    x, y = grid.images(*grid.xy(), (0, 0))
    rho = np.hypot(x, y)
    boundary, omega = e5["profile_boundary"], np.sqrt(e5["omega_squared"])
    lump = solution.sol(np.minimum(rho, boundary))[0].astype(np.complex128)
    lump[rho >= boundary] = 0
    wave, velocity = grid.packet((-cfg["offset"], 0), 0, cfg["wavelength"],
                                 case.amplitude, cfg["sigmas"], mass=1, taper=True)
    if case.direction < 0:
        # Inversion (x,y) -> (-x,-y) is exact on the axial torus.
        axes = np.ix_(*[(2 * (n // 2) - np.arange(n)) % n for n in shape])
        wave, velocity = wave[axes], velocity[axes]
    rotation = np.exp(1j * case.phase)
    wave, velocity = rotation * wave, rotation * velocity
    states = [grid.start(z, v, MODE) for z, v in
              ((lump, 1j * omega * lump), (wave, velocity),
               (lump + wave, 1j * omega * lump + velocity))]
    initial_core = rho <= cfg["core_radius"]
    overlap = dict(
        field_product_L2_relative=np.linalg.norm(lump * wave) /
        (np.max(abs(lump)) * np.linalg.norm(wave)),
        wave_peak_abs_in_core=abs(wave[initial_core]).max(),
        wave_velocity_peak_abs_in_core=abs(velocity[initial_core]).max())
    core, detectors = Core(grid, cfg), Detectors(grid, x, y, cfg)
    core_centers = [np.zeros(2), np.zeros(2)]
    rows, frames, flux_rows = [], {}, []
    steps = round(cfg["end"] / dt)
    # Common physical sample times for dt and dt/2.
    stride = round(cfg["sample_interval"] / dt)
    at_frame = {round(t / dt) for t in cfg["frame_times"]} if capture else set()
    far = rho >= .4 * min(shape) * a
    centered_near = rho <= core.shell[1]
    plot_mask = (abs(x) <= 90) & (abs(y) <= 48)
    phase_valid_previous = False
    label = progress_label or f"E6 {case.name}"
    for step in track_progress(range(steps + 1), label, "steps", first=0):
        following = [grid.step(prev, current, MODE) for prev, current in states]
        if recorder is not None:
            for track, (previous, current), after in zip(RUNS, states, following):
                recorder.save(track, step, previous, current, after)
        flux_row = {"time": step * dt}
        for name, (prev, z), after in zip(RUNS, states, following):
            for side, value in zip(("left", "right"), detectors.flux(prev, z, after)):
                flux_row[f"{name}_flux_{side}"] = value
        flux_rows.append(flux_row)
        if step % stride == 0 or step == steps or step in at_frame:
            row = {"time": step * dt, "charge_time": (step + .5) * dt}
            fields = [z for _, z in states]
            densities = [grid.energy_density(*state, after, MODE)
                         for state, after in zip(states, following)]
            if step == 0:
                overlap["P_energy_fraction_in_core_sites"] = (
                    densities[1][initial_core].sum() / densities[1].sum())
                overlap["initial_energy_cross_term_over_P"] = (
                    (densities[2] - densities[0] - densities[1]).sum() / densities[1].sum())
                overlap["initial_charge_cross_term"] = (
                    grid.charge(fields[2], following[2]) - grid.charge(fields[0], following[0])
                    - grid.charge(fields[1], following[1]))
            for name, z, after, density in zip(RUNS, fields, following, densities):
                row[f"{name}_energy"] = density.sum()
                row[f"{name}_charge"] = grid.charge(z, after)
                row[f"{name}_far_energy"] = density[far].sum()
                if not np.isfinite(row[f"{name}_energy"]):
                    raise FloatingPointError(f"{case.name} {name}: nonfinite energy at {step * dt}")
            measured = []
            for index, name in enumerate(("S", "SP")):
                run = RUNS.index(name)
                reference = rows[0]["S_core_energy"] if rows else None
                center, field, obs = core.measure(
                    grid, densities[run], fields[run], following[run], core_centers[index], reference)
                if rows and not rows[-1][f"{name}_core_valid"]:
                    obs["valid"] = False
                if obs["valid"]:
                    core_centers[index] = center
                else:
                    for key in ("x", "y", "r50", "amplitude"):
                        obs[key] = None
                row.update((f"{name}_core_{key}", value) for key, value in obs.items())
                measured.append(field)
            p_local = densities[1][core.patch] / grid.area
            row["P_core_energy"] = core.energy_in(p_local, (0., 0.), core.core_xy).sum()
            row["P_shell_energy"] = core.energy_in(p_local, (0., 0.), core.shell_xy).sum()
            row["P_near_energy_sites"] = densities[1][centered_near].sum()
            if row["SP_core_valid"]:
                px, py = core_centers[1]
                p_distance2 = (core.x - px)**2 + (core.y - py)**2
                row["P_near_moving_energy_sites"] = densities[1][core.patch][
                    p_distance2 <= core.shell[1]**2].sum()
                row["P_core_moving_energy_sites"] = densities[1][core.patch][
                    p_distance2 <= core.radius**2].sum()
            else:
                row["P_near_moving_energy_sites"] = None
                row["P_core_moving_energy_sites"] = None
            d = fields[2] - fields[0] - fields[1]
            dd = norm2(d)
            row["D_L2"] = np.sqrt(grid.area * dd.sum())
            row["D_L2_r18"] = np.sqrt(grid.area * dd[centered_near].sum())
            row["D_max"] = np.sqrt(dd.max())
            s, sp = measured
            dot = np.vdot(s, sp)
            coherence = abs(dot) / (np.linalg.norm(s) * np.linalg.norm(sp))
            row["overlap"] = coherence if row["S_core_valid"] and row["SP_core_valid"] else None
            if row["overlap"] is not None and coherence >= .85:
                raw = np.angle(dot)
                if phase_valid_previous:
                    old = rows[-1]["phase"]
                    raw = old + np.angle(np.exp(1j * (raw - old)))
                row["phase"] = raw
                phase_valid_previous = True
            else:
                row["phase"] = None
                phase_valid_previous = False
            for key in ("x", "y", "energy", "charge", "r50", "amplitude", "shell_energy"):
                row[f"delta_{key}"] = (row[f"SP_core_{key}"] - row[f"S_core_{key}"]
                                       if row["S_core_valid"] and row["SP_core_valid"] else None)
            for name in ("S", "SP"):
                row[f"{name}_core_phase"] = (np.angle(measured[("S", "SP").index(name)].sum())
                                             if row[f"{name}_core_valid"] else None)
            if step in at_frame:
                frames[step * dt] = {name: values[plot_mask] / grid.area
                                     for name, values in zip(RUNS, densities)}
                frames[step * dt]["D"] = dd[plot_mask]
            if step % stride == 0 or step == steps:
                rows.append(row)
        states = [(current, after) for (_, current), after in zip(states, following)]
    table(out / f"{case.name}_core.csv", rows)
    table(out / f"{case.name}_flux.csv", flux_rows)
    print(f"E6 {case.name}: {shape[0]} × {shape[1]}, dt={dt:g}, {perf_counter() - tic:.1f} с",
          flush=True)
    return dict(case=case, grid=grid, rows=rows, flux=flux_rows, overlap=overlap,
                frames=frames, xy=(x[plot_mask], y[plot_mask]))
