"""Free evolution and field-based measurements of two E5 profiles."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter, spline_filter

from experiment_e6 import Core, MODE
from experiment_e7 import axial, boosted_data, physical
from experiments import table
from field import Grid, NEIGHBORS, norm2
from progress import track_progress


@dataclass(frozen=True)
class PairCase:
    name: str
    distance: float
    phase_pi: float = 0.
    right_sign: int = 1
    speed_fraction: float = 0.


def cases(cfg):
    for distance in cfg["distances"]:
        for sign, phases in ((1, (0, .5, 1)), (-1, (0, .5))):
            label = "same" if sign == 1 else "opposite"
            for phi in phases:
                yield PairCase(f"rest_d{distance:g}_{label}_p{phi:g}", distance, phi, sign)
    for sign, label in ((1, "same"), (-1, "opposite")):
        yield PairCase(f"headon_{label}", cfg["collision_distance"],
                       right_sign=sign, speed_fraction=cfg["collision_speed_fraction"])


def grid_for(cfg, base, level="base"):
    shape = cfg["shape"]
    a, dt = base["a"], base["dt"]
    if level == "large":
        shape = cfg["large_shape"]
    if level in ("half", "fine"):
        dt /= 2
    if level == "fine":
        shape, a = cfg["fine_shape"], cfg["fine_a"]
    return Grid(tuple(shape), a, base["c0"], dt)


def component(grid, solution, e5, center, sign=1, phase=0., fraction=0.):
    x, y = grid.images(*grid.xy(), center)
    z, velocity = boosted_data(x, y, solution, e5["profile_boundary"],
                               np.sqrt(e5["omega_squared"]), grid.c0,
                               fraction * grid.c0, 0)
    if sign < 0:
        z, velocity = z.conj(), velocity.conj()
    rotate = np.exp(1j * phase)
    return z * rotate, velocity * rotate


class PairReader:
    def __init__(self, grid, cfg):
        self.grid, self.cfg = grid, cfg
        nq, nr = grid.shape
        half = int(np.ceil(cfg["observation_radius"] * 2 / (np.sqrt(3) * grid.a))) + 6
        iq, ir = min(half, nq//2-1), min(half, nr//2-1)
        self.patch = np.s_[nq//2-iq:nq//2+iq+1, nr//2-ir:nr//2+ir+1]
        self.origin = np.array([iq, ir])
        self.xy = np.array([axis[self.patch] for axis in grid.xy()])
        self.search = np.hypot(*self.xy) <= cfg["observation_radius"]
        self.offsets = np.array([(0, 0), *NEIGHBORS])
        x, y = physical(self.offsets.T, grid.a)
        self.quadratic = np.linalg.pinv(np.array([np.ones(7), x, y, x*x/2, x*y, y*y/2]).T)
        disk, _, self.weight = Core.disk(0, cfg["core_radius"], 12, np.linspace(0, 2*np.pi, 48, endpoint=False))
        self.disk = disk
        self.axis = np.linspace(-.2, 1.2, 141)

    def interp(self, coefficients, xy):
        qr = axial(xy, self.grid.a)
        indices = qr + self.origin.reshape((2,) + (1,)*(qr.ndim-1))
        return map_coordinates(coefficients, indices, order=3, prefilter=False)

    def peaks(self, strength):
        mask = ((strength == maximum_filter(strength, size=3, mode="nearest")) & self.search
                & (strength >= self.cfg["candidate_amplitude"]**2))
        candidates = np.argwhere(mask)
        order = sorted(candidates, key=lambda ij: strength[tuple(ij)], reverse=True)
        selected = []
        for index in order:
            sample = index + self.offsets
            neighborhood = strength[sample[:, 0], sample[:, 1]]
            _, gx, gy, xx, xy, yy = self.quadratic @ np.log(np.maximum(neighborhood, 1e-12))
            hessian = np.array([[xx, xy], [xy, yy]])
            shift = np.zeros(2)
            if xx < 0 and np.linalg.det(hessian) > 1e-12:
                candidate = np.linalg.solve(hessian, -np.array([gx, gy]))
                if np.linalg.norm(candidate) <= self.grid.a:
                    shift = candidate
            position = self.xy[:, index[0], index[1]] + shift
            if all(np.linalg.norm(position - old) >= 2.5 for old in selected):
                selected.append(position)
        return sorted(selected, key=lambda xy: (xy[0], xy[1]))

    def read(self, density, field, following):
        local = field[self.patch]
        peaks = self.peaks(norm2(local))
        count = len(peaks)
        row = dict(state="unresolved", peaks=count, distance=None, candidate_distance=None,
                   left_x=None, left_y=None, right_x=None, right_y=None,
                   line_peak_left=None, line_peak_right=None, line_valley=None, valley_ratio=None,
                   left_energy=None, right_energy=None, left_charge=None, right_charge=None,
                   left_phase=None, right_phase=None, relative_phase=None,
                   max_amplitude=np.max(abs(local)), outside_observation_energy=None)
        trace = np.full(len(self.axis), np.nan)
        row["outside_observation_energy"] = density.sum() - density[self.patch][self.search].sum()
        if count != 2:
            row["state"] = {0: "no compact maxima", 1: "one maximum"}.get(count, "multiple maxima")
            return row, trace
        left, right = peaks
        difference = right - left
        distance = np.linalg.norm(difference)
        row["candidate_distance"] = distance
        energy = spline_filter(density[self.patch] / self.grid.area)
        trace = np.maximum(self.interp(energy, left[:, None] + difference[:, None] * self.axis), 0)
        near_left, near_right = abs(self.axis) <= .18, abs(self.axis-1) <= .18
        i = np.flatnonzero(near_left)[np.argmax(trace[near_left])]
        j = np.flatnonzero(near_right)[np.argmax(trace[near_right])]
        valley = np.min(trace[i:j+1])
        ratio = valley / min(trace[i], trace[j]) if min(trace[i], trace[j]) > 0 else 1.
        row.update(line_peak_left=trace[i], line_peak_right=trace[j], line_valley=valley, valley_ratio=ratio)
        if distance < 2*self.cfg["core_radius"] or ratio > self.cfg["valley_threshold"]:
            row["state"] = "overlap or shallow saddle"
            return row, trace
        row.update(state="two resolved", distance=distance,
                   left_x=left[0], left_y=left[1], right_x=right[0], right_y=right[1])
        local_charge = (local.conj() * following[self.patch]).imag * (2/self.grid.dt)
        charge = spline_filter(local_charge)
        field_coeff = spline_filter(local.real) + 1j*spline_filter(local.imag)
        for name, position in zip(("left", "right"), peaks):
            samples = position[:, None, None] + self.disk
            row[f"{name}_energy"] = self.weight * np.maximum(self.interp(energy, samples), 0).sum()
            row[f"{name}_charge"] = self.weight * self.interp(charge, samples).sum()
            z = self.interp(field_coeff, position[:, None])[0]
            if abs(z) >= self.cfg["candidate_amplitude"]:
                row[f"{name}_phase"] = np.angle(z)
        if row["left_phase"] is not None and row["right_phase"] is not None:
            row["relative_phase"] = np.angle(np.exp(1j*(row["right_phase"]-row["left_phase"])))
        return row, trace


def evolve(out, cfg, grid, e5, solution, case, end, recorder=None, capture_times=()):
    start = perf_counter()
    left, right = (-case.distance/2, 0.), (case.distance/2, 0.)
    z_l, v_l = component(grid, solution, e5, left, fraction=case.speed_fraction)
    z_r, v_r = component(grid, solution, e5, right, case.right_sign, np.pi*case.phase_pi,
                         -case.speed_fraction)
    component_energy = component_charge = 0.
    for z, velocity in ((z_l, v_l), (z_r, v_r)):
        previous_one, one = grid.start(z, velocity, MODE)
        next_one = grid.step(previous_one, one, MODE)
        component_energy += grid.energy_density(previous_one, one, next_one, MODE).sum()
        component_charge += grid.charge(one, next_one)
    previous, field = grid.start(z_l + z_r, v_l + v_r, MODE)
    del z_l, z_r, v_l, v_r, z, velocity, previous_one, one, next_one
    stride, steps = round(cfg["sample_interval"]/grid.dt), round(end/grid.dt)
    snapshots = {round(time / grid.dt): time for time in capture_times}
    reader = PairReader(grid, cfg)
    rows, profiles, frames = [], [], {}
    for step in track_progress(range(steps+1), f"E8 {case.name}", "steps", first=0):
        following = grid.step(previous, field, MODE)
        if recorder is not None:
            recorder.save("pair", step, previous, field, following)
        if step % stride == 0 or step == steps or step in snapshots:
            density = grid.energy_density(previous, field, following, MODE)
            if step in snapshots:
                frames[step * grid.dt] = density[reader.patch] / grid.area
            if step % stride == 0 or step == steps:
                row, profile = reader.read(density, field, following)
                energy, charge = density.sum(), grid.charge(field, following)
                if not np.isfinite(energy + charge):
                    raise FloatingPointError(f"Nonfinite state in {case.name} at step {step}")
                rows.append(dict(step=step, time=step*grid.dt, energy=energy, charge=charge,
                                 initial_component_energy_sum=component_energy if step == 0 else None,
                                 initial_component_charge_sum=component_charge if step == 0 else None,
                                 **row))
                profiles.append(profile)
        previous, field = field, following
    for key in ("left_phase", "right_phase", "relative_phase"):
        phase = np.asarray([row[key] for row in rows], dtype=float)
        valid = np.flatnonzero(np.isfinite(phase))
        groups = np.split(valid, np.flatnonzero(np.diff(valid) != 1)+1)
        for group in groups:
            phase[group] = np.unwrap(phase[group])
        for row, angle in zip(rows, phase):
            row[f"{key}_unwrapped"] = angle if np.isfinite(angle) else None
    table(out / f"{case.name}.csv", rows)
    np.savez_compressed(out / f"{case.name}_profiles.npz", time=[row["time"] for row in rows],
                        axis_fraction=reader.axis, energy_density=profiles)
    print(f"E8 {case.name}: {perf_counter()-start:.1f}s", flush=True)
    return rows, (reader.xy, frames)


def controls(out, cfg, grid, e5, solution, end):
    reader = PairReader(grid, cfg)
    setups = (("positive", 1, 0.), ("negative", -1, 0.), ("offset", 1, 7.25))
    states = []
    for _, sign, offset in setups:
        initial, speed = component(grid, solution, e5, (offset, 0.), sign)
        states.append(grid.start(initial, speed, MODE))
    steps, stride = round(end/grid.dt), round(cfg["sample_interval"]/grid.dt)
    rows = []
    for step in track_progress(range(steps+1), "E8 singles", "steps", first=0):
        after = [grid.step(*state, MODE) for state in states]
        if step % stride == 0 or step == steps:
            densities = [grid.energy_density(*state, following, MODE) for state, following in zip(states, after)]
            row = {"time":step*grid.dt, "sign_density_max_difference": np.max(abs(densities[0]-densities[1]))}
            for (name, _, offset), (_, z), following, density in zip(setups, states, after, densities):
                peaks = reader.peaks(norm2(z[reader.patch]))
                if len(peaks) != 1:
                    raise RuntimeError(f"Single control {name} has {len(peaks)} peaks at step {step}")
                center = peaks[0]
                coeff = spline_filter(z[reader.patch].real) + 1j*spline_filter(z[reader.patch].imag)
                rho = np.hypot(reader.xy[0]-center[0], reader.xy[1]-center[1])
                row.update({f"{name}_energy": density.sum(), f"{name}_charge":grid.charge(z, following),
                            f"{name}_local_energy_r6": density[reader.patch][rho <= 6].sum(),
                            f"{name}_x": center[0], f"{name}_y": center[1],
                            f"{name}_center_shift": np.linalg.norm(center-[offset, 0.]),
                            f"{name}_phase":np.angle(reader.interp(coeff, center[:, None])[0])})
            rows.append(row)
        states = [(z, current) for (_, z), current in zip(states, after)]
    table(out / "singles.csv", rows)
    return rows
