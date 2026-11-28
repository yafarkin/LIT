"""Shared CLI and preflight for experiment recording and optional MP4 rendering."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from field_history import HistorySpec, HistoryWriter, require_hdf5
from video_timing import add_timing_arguments, plan_video, positive_int

CAPTURE_SOURCES = ("field_history.py", "video_timing.py", "render_video.py",
                   "lab_capture.py", "progress.py", "requirements-video.txt")


def capture_arguments(parser):
    parser.add_argument("--record", type=Path, metavar="HISTORY.h5",
                        help="save the configured demonstration run for offline rendering")
    parser.add_argument("--video", type=Path, metavar="VIDEO.mp4",
                        help="preflight MP4, record a history, and render a video; defaults to a sibling .h5 history")
    parser.add_argument("--save-every", type=positive_int, metavar="N",
                        help="save every N physical steps, plus the start and end (default: 5)")
    add_timing_arguments(parser)


def validate_capture(parser, args):
    if not (args.record or args.video) and (args.save_every is not None
                                            or getattr(args, "record_case", None) is not None):
        parser.error("--save-every and --record-case require --record or --video")
    if not args.video and any(getattr(args, key) is not None for key in
                              ("fps", "sim_units_per_second", "t_start", "t_end", "view")):
        parser.error("video timing and view options require --video; use render_video.py for an existing history")


@dataclass(frozen=True)
class CapturePlan:
    path: Path
    spec: HistorySpec
    every: int
    h5py: object
    binary: str | None


def prepare_capture(args, experiment, grid, end, tracks, camera, mode):
    if not (args.record or args.video):
        return None
    spec = HistorySpec(experiment, grid, round(end / grid.dt), tuple(tracks), camera, mode)
    path = args.record or args.video.with_suffix(".h5")
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("History output must have an .h5 or .hdf5 extension")
    if path.is_dir():
        raise ValueError(f"History output is a directory: {path}")
    if args.video and path.resolve() == args.video.resolve():
        raise ValueError("History and video output must be different files")
    every = args.save_every or 5
    steps = spec.schedule(every)
    times = steps * grid.dt
    h5py = require_hdf5()
    print(f"{experiment}: dt={grid.dt:g}, {spec.steps} physical steps, "
          f"record every {every} steps ({every * grid.dt:g} model units).", flush=True)
    print(f"History: [{times[0]:g}, {times[-1]:g}], {len(steps)} slices, {len(tracks)} tracks, "
          f"{spec.raw_bytes(len(steps)) / 2**30:.3f} GiB uncompressed "
          f"({spec.raw_bytes(len(steps)):,} bytes).", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent):
        pass
    binary = None
    if args.video:
        from render_video import preflight_video

        plan = plan_video(times, args.fps or 30., args.sim_units_per_second, args.t_start, args.t_end)
        plan.describe(times, grid.dt, every)
        binary = preflight_video(args.video, plan.fps)
        print("Preflight passed: HDF5, graphics libraries, and a real MP4 test encode.", flush=True)
    return CapturePlan(path, spec, every, h5py, binary)


@contextmanager
def record_capture(args, plan, *, experiment=None, camera=None):
    if plan is None:
        yield None
        return
    spec = replace(plan.spec, experiment=experiment or plan.spec.experiment,
                   camera=camera or plan.spec.camera)
    with HistoryWriter(plan.path, spec, plan.every, plan.h5py) as recorder:
        yield recorder
    print(f"Field history: {plan.path.resolve()}", flush=True)
    if args.video:
        from render_video import render

        render(plan.path, args.video, args, h5py=plan.h5py, binary=plan.binary)


@contextmanager
def experiment_capture(args, experiment, grid, end, tracks, camera, mode):
    plan = prepare_capture(args, experiment, grid, end, tracks, camera, mode)
    with record_capture(args, plan) as recorder:
        yield recorder
