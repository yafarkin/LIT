"""Periodic triangular-grid wave equation and observables."""

from dataclasses import dataclass

import numpy as np


EDGES = ((1, 0), (0, 1), (1, -1))
NEIGHBORS = EDGES + tuple((-q, -r) for q, r in EDGES)


def norm2(z):
    return z.real ** 2 + z.imag ** 2


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, int]
    a: float = 1.0
    c0: float = 1.0
    dt: float = 0.2

    def __post_init__(self):
        if any(n < 3 for n in self.shape) or min(self.a, self.c0, self.dt) <= 0:
            raise ValueError("Grid dimensions must be at least 3 and scales positive.")
        if self.dt ** 2 * (6 * (self.c0 / self.a) ** 2 + 1) >= 4:
            raise ValueError("Step violates the linear massive stability bound.")

    @property
    def area(self):
        return self.a ** 2 * np.sqrt(3) / 2

    @property
    def edge_weight(self):
        return 2 * (self.c0 / self.a) ** 2 / 3

    def xy(self):
        """Coordinates relative to the middle cell of the array."""
        q, r = np.indices(self.shape)
        q, r = q - self.shape[0] // 2, r - self.shape[1] // 2
        return self.a * (q + r / 2), self.a * (np.sqrt(3) / 2 * r)

    def images(self, x, y, center):
        """Displacements to the closest physical periodic image."""
        nq, nr = self.shape
        x, y = x - center[0], y - center[1]
        r = y / (np.sqrt(3) / 2 * self.a)
        q = x / self.a - r / 2
        q = q - nq * np.rint(q / nq)
        r = r - nr * np.rint(r / nr)
        # A first pass supplies an upper bound on closest-image distance.
        dx, dy = self.a * (q + r / 2), self.a * (np.sqrt(3) / 2 * r)
        best = dx ** 2 + dy ** 2
        # The triangular metric is bounded below by half the axial norm squared.
        axial_bound = np.sqrt(2 * best.max()) / self.a
        q_images = int(np.floor(axial_bound / nq + 0.5))
        r_images = int(np.floor(axial_bound / nr + 0.5))
        for m in range(-q_images, q_images + 1):
            for n in range(-r_images, r_images + 1):
                qr, rr = q + m * nq, r + n * nr
                px, py = self.a * (qr + rr / 2), self.a * (np.sqrt(3) / 2 * rr)
                radius_squared = px ** 2 + py ** 2
                closer = radius_squared < best
                dx[closer], dy[closer], best[closer] = px[closer], py[closer], radius_squared[closer]
        return dx, dy

    def spatial_force(self, z):
        # Slice the axial shifts explicitly. Each sum term reads the same layer.
        total = np.empty_like(z)
        total[1:] = z[:-1]
        total[0] = z[-1]
        total[:-1] += z[1:]
        total[-1] += z[0]
        total[:, 1:] += z[:, :-1]
        total[:, 0] += z[:, -1]
        total[:, :-1] += z[:, 1:]
        total[:, -1] += z[:, 0]
        total[1:, :-1] += z[:-1, 1:]
        total[0, :-1] += z[-1, 1:]
        total[1:, -1] += z[:-1, 0]
        total[0, -1] += z[-1, 0]
        total[:-1, 1:] += z[1:, :-1]
        total[-1, 1:] += z[0, :-1]
        total[:-1, 0] += z[1:, -1]
        total[-1, 0] += z[0, -1]
        total -= 6 * z
        return self.edge_weight * total

    def acceleration(self, z, mode):
        force = self.spatial_force(z)
        if mode == "massive":
            force -= z
        elif mode == "nonlinear":
            s = norm2(z)
            force -= (1 - 2 * s + 1.5 * s ** 2) * z
        elif mode != "free":
            raise ValueError(f"Unknown field mode {mode}")
        return force

    def start(self, field, velocity, mode):
        current = np.array(field, dtype=np.complex128, copy=True)
        previous = current - self.dt * velocity + (self.dt ** 2 / 2) * self.acceleration(current, mode)
        return previous, current

    def step(self, previous, current, mode):
        return 2 * current - previous + self.dt ** 2 * self.acceleration(current, mode)

    def energy_density(self, previous, current, following, mode):
        # Centered velocity at t_n. Split each distinct edge equally at its endpoints.
        density = norm2((following - previous) / (2 * self.dt))
        if mode != "free":
            s = norm2(current)
            density += s if mode == "massive" else s * (1 - s + 0.5 * s ** 2)
        for shift in EDGES:
            edge = (self.edge_weight / 2) * norm2(current - np.roll(current, shift, axis=(0, 1)))
            density += edge + np.roll(edge, tuple(-k for k in shift), axis=(0, 1))
        return self.area * density

    def charge(self, current, following):
        # Exact discrete U(1) charge, labeled by the time halfway between layers.
        return 2 * self.area / self.dt * np.vdot(current.ravel(), following.ravel()).imag

    def packet(self, center, angle, wavelength, amplitude, sigmas, mass=0, taper=False):
        x, y = self.images(*self.xy(), center)
        co, si = np.cos(angle), np.sin(angle)
        along, across = co * x + si * y, -si * x + co * y
        ell = np.sqrt((along / sigmas[0]) ** 2 + (across / sigmas[1]) ** 2)
        envelope = np.exp(-ell ** 2 / 2)
        if taper:
            # A smooth cutoff gives disjoint initial field supports in the collision.
            t = np.clip(ell - 3, 0, 1)
            rising = np.exp(-1 / np.maximum(t, 1e-100))
            falling = np.exp(-1 / np.maximum(1 - t, 1e-100))
            envelope *= falling / (rising + falling)
        initial = amplitude * envelope * np.exp(2j * np.pi * along / wavelength)
        # Positive-frequency data for the spatially discrete linear equation.
        # Reversing the carrier reverses transport along the chosen axis.
        kq = 2 * np.pi * np.fft.fftfreq(self.shape[0])[:, None]
        kr = 2 * np.pi * np.fft.fftfreq(self.shape[1])[None, :]
        w = np.sqrt(mass ** 2 + 4 * self.edge_weight * sum(
            np.sin(k / 2) ** 2 for k in (kq, kr, kq - kr)
        ))
        velocity = np.fft.ifft2(-1j * w * np.fft.fft2(initial))
        return initial, velocity
