"""Shared on-disk history of the two leapfrog layers."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os

import numpy as np

from field import Grid


def require_hdf5():
    try:
        import h5py
    except (ImportError, OSError) as error:
        raise RuntimeError("HDF5 recording requires h5py. Install requirements-video.txt.") from error
    return h5py


@dataclass(frozen=True)
class HistorySpec:
    experiment: str
    grid: Grid
    steps: int
    tracks: tuple[str, ...]
    camera: dict
    mode: str

    def schedule(self, every):
        steps = np.arange(0, self.steps + 1, min(every, self.steps + 1), dtype=np.int64)
        return steps if steps[-1] == self.steps else np.append(steps, self.steps)

    def raw_bytes(self, frames):
        return frames * (16 + len(self.tracks) * 40 * int(np.prod(self.grid.shape)))


class HistoryWriter:
    def __init__(self, path, spec, every, h5py):
        self.path, self.spec, self.h5py = Path(path), spec, h5py
        self.every, self.steps = every, spec.schedule(every)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, suffix=".h5", delete=False) as staging:
            self.staging = Path(staging.name)
        try:
            self.file = self.h5py.File(self.staging, "w")
            s = self.spec
            g = s.grid
            metadata = dict(experiment=s.experiment, tracks=s.tracks, camera=s.camera, mode=s.mode,
                            dt=g.dt, a=g.a, c0=g.c0, shape=g.shape, save_every=self.every)
            self.file.attrs.update(format="field-lab-history-1", metadata=json.dumps(metadata))
            self.file["step"] = self.steps
            self.file["model_time"] = self.steps * g.dt
            self.positions = dict.fromkeys(s.tracks, 0)
            shape = (len(self.steps), *g.shape)
            for track in s.tracks:
                group = self.file.require_group(f"tracks/{track}")
                for layer, dtype in (("previous", np.complex128), ("current", np.complex128),
                                     ("energy", np.float64)):
                    group.create_dataset(layer, shape, dtype=dtype, chunks=(1, *g.shape),
                                         compression="lzf", shuffle=True)
        except BaseException:
            if hasattr(self, "file"):
                self.file.close()
            self.staging.unlink(missing_ok=True)
            raise
        return self

    def save(self, track, step, previous, current, following):
        if track not in self.positions or (step % self.every and step != self.spec.steps):
            return
        index = self.positions[track]
        if index >= len(self.steps) or step != self.steps[index]:
            raise RuntimeError(f"Unexpected history step {step} for {track}")
        group = self.file[f"tracks/{track}"]
        group["previous"][index] = previous
        group["current"][index] = current
        group["energy"][index] = self.spec.grid.energy_density(
            previous, current, following, self.spec.mode)
        self.positions[track] = index + 1

    def add_series(self, name, time, values):
        """Store diagnostics on their own time grid, retaining undefined values."""
        series = self.file.require_group(f"series/{name}")
        series["time"] = time
        series["values"] = values

    def __exit__(self, kind, value, traceback):
        try:
            self.file.close()
            if kind is None:
                if any(count != len(self.steps) for count in self.positions.values()):
                    raise RuntimeError("Incomplete recording: not all configured tracks were saved")
                os.replace(self.staging, self.path)
        finally:
            self.staging.unlink(missing_ok=True)


class HistoryReader:
    def __init__(self, file):
        if file.attrs.get("format") != "field-lab-history-1":
            raise ValueError("Unsupported field history format")
        meta = json.loads(file.attrs["metadata"])
        self.grid = Grid(tuple(meta["shape"]), meta["a"], meta["c0"], meta["dt"])
        self.experiment, self.mode = meta["experiment"], meta["mode"]
        self.tracks, self.camera, self.every = tuple(meta["tracks"]), meta["camera"], meta["save_every"]
        self.steps, self.times = file["step"][:], file["model_time"][:]
        if (not len(self.times) or len(self.steps) != len(self.times)
                or not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Invalid history time stamps")
        self.file = file

    def series(self, name):
        diagnostic = self.file[f"series/{name}"]
        return diagnostic["time"][:], diagnostic["values"][:]

    def frame_data(self, track, index):
        group = self.file[f"tracks/{track}"]
        return group["current"][index], group["energy"][index]
