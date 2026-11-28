"""Select actual recorded states for a constant-frame-rate MP4."""

from dataclasses import dataclass
import argparse
import math

import numpy as np


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def positive(value):
    number = finite(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected an integer >= 1")
    return number


def add_timing_arguments(parser):
    parser.add_argument("--fps", type=positive, help="MP4 frames per second (default: 30)")
    parser.add_argument("--sim-units-per-second", type=positive, metavar="S",
                        help="model time per video second; omit for one saved slice per frame")
    parser.add_argument("--t-start", type=finite, help="start of the selected model-time interval")
    parser.add_argument("--t-end", type=finite,
                        help="end of interval, excluded at explicit speed; included in slice mode")
    parser.add_argument("--view", choices=("energy", "amplitude", "phase"),
                        help="field view (default: the experiment camera)")


@dataclass(frozen=True)
class VideoPlan:
    fps: float
    speed: float | None
    start: float
    stop: float
    indices: np.ndarray
    targets: np.ndarray
    unique: int
    skipped: int

    @property
    def frames(self):
        return len(self.indices)

    @property
    def duration(self):
        return self.frames / self.fps

    def describe(self, times, dt, every):
        line = f"MP4: {self.fps:g} FPS, {self.frames} frames, {self.duration:.6g} s"
        if self.speed is None:
            speed = dt * every * self.fps
            print(f"{line}. One saved slice per frame. Regular speed: {speed:g} model units/s.")
            selected = times[self.indices]
            if len(selected) > 1:
                effective = (selected[-1] - selected[0]) * self.fps / (len(selected) - 1)
                print(f"Mean speed between first and last frames: {effective:g} model units/s.")
                last_interval = selected[-1] - selected[-2]
                if not math.isclose(last_interval, dt * every):
                    print(f"Short final interval: {last_interval:g} model units; "
                          f"{last_interval * self.fps:g} model units/s for that transition.")
            else:
                print("This interval contains one saved slice and no time progression between frames.")
        else:
            nominal = self.speed / (dt * every)
            print(f"{line}. Explicit speed: {self.speed:g} model units/s.")
            print(f"Regular recording supplies {nominal:.6g} states/s at this speed.")
        repeated = self.frames - self.unique
        print(f"Model interval {self.start:g} to {self.stop:g}: "
              f"{self.unique} unique states ({self.unique / self.duration:.6g} unique states/s), "
              f"{repeated} repeated frames, {self.skipped} skipped slices.")
        if repeated:
            max_fps = self.speed / dt
            if max_fps < self.fps and not math.isclose(max_fps, self.fps):
                print(f"Even --save-every 1 cannot supply {self.fps:g} FPS. "
                      f"Use --save-every 1 with --fps {math.floor(max_fps) or max_fps:g}, "
                      f"or --sim-units-per-second {self.fps * dt:.12g} at the requested FPS.")
            else:
                ratio = max_fps / self.fps
                count = max(1, math.floor(ratio + 4 * math.ulp(ratio)))
                print(f"For the next recording use --save-every {count} or a smaller interval.")


def plan_video(times, fps=30., speed=None, start=None, stop=None):
    first, last = float(times[0]), float(times[-1])
    start = first if start is None else start
    stop = last if stop is None else stop
    tolerance = 4 * math.ulp(max(abs(first), abs(last), abs(start), abs(stop)))
    if start < first - tolerance or stop > last + tolerance or start > last + tolerance or stop < first - tolerance:
        raise ValueError(f"Requested interval is outside the recording. Available model time: [{first:g}, {last:g}]")
    start, stop = max(first, min(last, start)), max(first, min(last, stop))
    if stop <= start:
        raise ValueError("The model-time interval must have t-end > t-start")
    if speed is None:
        indices = np.flatnonzero((times >= start - tolerance) & (times <= stop + tolerance))
        if not len(indices):
            raise ValueError("No saved slices in this interval; use --sim-units-per-second to hold the preceding slice")
        return VideoPlan(fps, speed, start, stop, indices, times[indices], len(indices), 0)
    count = (stop - start) * fps / speed
    if not math.isfinite(count) or count >= np.iinfo(np.intp).max:
        raise ValueError("Requested video has too many frames")
    nearest = round(count)
    if nearest > 0 and abs(count - nearest) <= max(4 * math.ulp(count), tolerance * fps / speed):
        count = nearest
    frames = max(1, math.ceil(count))
    targets = start + np.arange(frames, dtype=float) * (speed / fps)
    targets = np.minimum(targets, np.nextafter(stop, -np.inf))
    eligible = np.searchsorted(times, stop - tolerance, side="left")
    # Match equivalent floating-point times while excluding the interval endpoint.
    indices = np.searchsorted(times, targets + tolerance, side="right") - 1
    indices = np.clip(indices, 0, max(0, eligible - 1))
    unique = 1 + np.count_nonzero(np.diff(indices))
    candidates = max(1, eligible - indices[0])
    return VideoPlan(fps, speed, start, stop, indices, targets, unique, candidates - unique)
