"""Initial boosts and read-only measurements of free lattice evolution."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates

from experiment_e6 import MODE, Core
from experiments import table
from progress import track_progress
from field import Grid, norm2


@dataclass(frozen=True)
class ClockCase:
    name: str
    resolution: str
    fraction: float
    angle_deg: float = 0


def make_grid(cfg, base, resolution):
    fine = resolution == "fine"
    return Grid(tuple(cfg["fine_shape"] if fine else cfg["shape"]),
                cfg["fine_a"] if fine else base["a"], base["c0"],
                base["dt"] if resolution == "base" else base["dt"] / 2)


def axial(xy, a):
    x, y = xy
    r = 2 * y / (a * np.sqrt(3))
    return np.array([x / a - r / 2, r])


def physical(qr, a):
    q, r = qr
    return a * np.array([q + r / 2, np.sqrt(3) * r / 2])


def boosted_data(x, y, solution, boundary, omega, c0, velocity, angle_deg, time=0):
    # The time argument is used only to verify the initial derivative.
    angle = np.deg2rad(angle_deg)
    cosine, sine = np.cos(angle), np.sin(angle)
    along, across = cosine * x + sine * y, -sine * x + cosine * y
    gamma = 1 / np.sqrt(1 - (velocity / c0)**2)
    x_prime = gamma * (along - velocity * time)
    radius = np.hypot(x_prime, across)
    phase = np.exp(1j * omega * gamma * (time - velocity * along / c0**2))
    amplitude, radial_slope = solution.sol(np.minimum(radius, boundary))
    support = radius < boundary
    direction = np.divide(x_prime, radius, out=np.zeros_like(radius), where=radius > 0)
    field = np.where(support, amplitude * phase, 0)
    derivative = np.where(support, phase * (-gamma * velocity * radial_slope * direction
                                           + 1j * omega * gamma * amplitude), 0)
    return field, derivative


def verify_boost(solution, e5, c0):
    x = np.array([0, 1, 2.6, -8, 0, 4, -25, 50.])
    y = np.array([0, 0, 3, 0, 7, -2, 4, 0.])
    omega = np.sqrt(e5["omega_squared"])
    worst = 0.
    for fraction in (0, .148, -.148, .3):
        for angle in (0, 30):
            def initial(time):
                return boosted_data(x, y, solution, e5["profile_boundary"],
                                    omega, c0, fraction * c0, angle, time)
            step = 2e-5
            numeric = (initial(step)[0] - initial(-step)[0]) / (2 * step)
            error = abs(numeric - initial(0)[1]).max()
            worst = max(worst, error)
            np.testing.assert_allclose(numeric, initial(0)[1], atol=2e-9)
    return worst


class ClockReader:
    def __init__(self, grid, cfg, solution):
        self.grid = grid
        self.radius = cfg["core_radius"]
        self.tracking_radius = cfg["tracking_radius"]
        self.near_radius = cfg["near_radius"]
        self.half = int(np.ceil(self.near_radius * 2 / (np.sqrt(3) * grid.a))) + 4
        self.indices = np.arange(-self.half, self.half + 1)
        self.sites = physical(np.meshgrid(self.indices, self.indices, indexing="ij"), grid.a)
        self.solution = solution
        angles = np.arange(64) * (2 * np.pi / 64)
        disk, self.ring_edges, self.weight = Core.disk(0, self.radius, 32, angles)
        self.disk = axial(disk, grid.a)

    def read(self, density, field, previous_center, reference_energy):
        grid = self.grid
        q0, r0 = np.rint(axial(previous_center, grid.a)).astype(int)
        origin = physical((q0, r0), grid.a)
        # The patch wraps by index. The origin is kept in unwrapped coordinates.
        axes = np.ix_((q0 + grid.shape[0] // 2 + self.indices) % grid.shape[0],
                      (r0 + grid.shape[1] // 2 + self.indices) % grid.shape[1])
        local_density, local_field = density[axes] / grid.area, field[axes]
        center = previous_center - origin
        for _ in range(22):
            distance = (self.sites[0] - center[0])**2 + (self.sites[1] - center[1])**2
            weights = local_density * np.maximum(1 - distance / self.tracking_radius**2, 0)**2
            total = weights.sum()
            if total == 0:
                break
            update = (self.sites * weights).sum(axis=(1, 2)) / total
            change = np.linalg.norm(update - center)
            center = update
            if change < 1e-9:
                break
        shift = self.sites - center[:, None, None]
        radius = np.hypot(*shift)
        center_index = self.half + axial(center, grid.a)
        z_center = map_coordinates(local_field, center_index[:, None], order=3)[0]
        points = self.disk + center_index[:, None, None]
        energy_samples = np.maximum(map_coordinates(local_density, points, order=3), 0)
        cumulative = np.r_[0, np.cumsum(energy_samples.sum(axis=1) * self.weight)]
        core_energy = cumulative[-1]
        half_energy = np.interp(core_energy / 2, cumulative, self.ring_edges)
        near_energy = local_density[radius <= self.near_radius].sum() * grid.area

        # Estimate two components of the spatial phase gradient from raw bonds.
        # Fit within the inner field, then read overlap against a real radial template.
        bond_weights = np.maximum(1 - (radius / 4)**2, 0)**2
        phases = []
        for first, second in ((np.s_[:-1, :], np.s_[1:, :]),
                              (np.s_[:, :-1], np.s_[:, 1:])):
            bond = local_field[first].conj() * local_field[second]
            phases.append(np.angle(np.sum(bond_weights[first] * bond_weights[second] * bond)))
        kx = phases[0] / grid.a
        ky = (phases[1] - phases[0] / 2) * 2 / (np.sqrt(3) * grid.a)
        inner = radius <= self.radius
        x, y = shift[:, inner]
        template = self.solution.sol(radius[inner])[0]
        weight = np.maximum(1 - (radius[inner] / self.radius)**2, 0)**2
        derotated = local_field[inner] * np.exp(-1j * (kx * x + ky * y))
        overlap = np.sum(weight * template * derotated)
        normalize = np.sqrt(np.sum(weight * template**2) * np.sum(weight * norm2(derotated)))
        coherent = abs(overlap) / normalize if normalize else 0.
        valid = bool(abs(z_center) > .35 and half_energy < 4.5
                     and core_energy > .3 * (reference_energy or core_energy) and coherent > .85)
        return origin + center, dict(core_energy=core_energy, near_energy=near_energy,
                                    core_r50=half_energy, center_amplitude=abs(z_center),
                                    center_phase=np.angle(z_center), template_phase=np.angle(overlap),
                                    template_coherence=coherent, kx=kx, ky=ky, valid=valid)


def evolve(out, cfg, base, e5, solution, case, recorder=None, progress_label=None):
    start = perf_counter()
    grid = make_grid(cfg, base, case.resolution)
    x, y = grid.images(*grid.xy(), (0, 0))
    omega = np.sqrt(e5["omega_squared"])
    field, velocity = boosted_data(x, y, solution, e5["profile_boundary"],
                                   omega, grid.c0, case.fraction * grid.c0, case.angle_deg)
    previous, current = grid.start(field, velocity, MODE)
    reader = ClockReader(grid, cfg, solution)
    steps = round(cfg["end"] / grid.dt)
    stride = round(cfg["sample_interval"] / grid.dt)
    e5_step = round(round(e5["turns"] * 2 * np.pi / (omega * base["dt"])) * base["dt"] / grid.dt)
    check_e5 = case.resolution == "base" and case.fraction == 0
    eye = np.array(grid.shape) // 2
    center = np.zeros(2)
    rows = []
    lost = False
    label = progress_label or f"E7 {case.name}"
    for step in track_progress(range(steps + 1), label, "steps", first=0):
        following = grid.step(previous, current, MODE)
        if recorder is not None:
            recorder.save(case.name, step, previous, current, following)
        if step % stride == 0 or step == steps or (check_e5 and step == e5_step):
            density = grid.energy_density(previous, current, following, MODE)
            energy, charge = density.sum(), grid.charge(current, following)
            if not np.isfinite(energy):
                raise FloatingPointError(f"Nonfinite energy in {case.name} at step {step}")
            candidate, obs = reader.read(density, current, center, rows[0]["core_energy"] if rows else None)
            lost |= not obs["valid"]
            obs["valid"] = not lost
            if not lost:
                center = candidate
            nodal_e5 = None
            if check_e5 and step == e5_step:
                nodal_e5 = density[np.hypot(x, y) <= cfg["core_radius"]].sum() / energy
            row = dict(time=step * grid.dt, charge_time=(step + .5) * grid.dt,
                       x=center[0] if not lost else None, y=center[1] if not lost else None,
                       q=axial(center, grid.a)[0] if not lost else None,
                       r=axial(center, grid.a)[1] if not lost else None,
                       energy=energy, charge=charge,
                       point_amplitude=abs(current[tuple(eye)]), point_phase=np.angle(current[tuple(eye)]),
                       e5_nodal_fraction=nodal_e5)
            if lost:
                for key in ("center_phase", "template_phase", "kx", "ky"):
                    obs[key] = None
            rows.append(row | obs)
        previous, current = current, following
    for key in ("center_phase", "template_phase"):
        good = [row for row in rows if row["valid"]]
        for row, phase in zip(good, np.unwrap([row[key] for row in good])):
            row[f"{key}_unwrapped"] = phase
        for row in rows[len(good):]:
            row[f"{key}_unwrapped"] = None
    # Keep a common header on the rare failure at the initial step.
    table(out / f"{case.name}.csv", rows)
    print(f"E7 {case.name}: {perf_counter() - start:.1f} s", flush=True)
    return dict(case=case, grid=grid, rows=rows)
