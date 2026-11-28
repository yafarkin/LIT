"""Render a saved field history to MP4 without running an experiment."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryFile, TemporaryDirectory

import numpy as np

from field_history import HistoryReader, require_hdf5
from progress import track_progress
from video_timing import add_timing_arguments, plan_video

WIDTH, HEIGHT = 960, 540


def ffmpeg_command(binary, fps, output):
    return [
        binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]


def preflight_video(output, fps):
    # Import and use the same graphics libraries as the real renderer.
    try:
        from PIL import Image, ImageFont
        from matplotlib import colormaps
    except ImportError as error:
        raise RuntimeError("Rendering requires Pillow and Matplotlib. Install requirements-video.txt.") from error

    if output.suffix.lower() != ".mp4":
        raise ValueError("Video output must have a .mp4 extension")
    if output.is_dir():
        raise ValueError(f"Video output is a directory: {output}")
    ImageFont.load_default(size=15)
    binary = shutil.which("ffmpeg")
    if not binary:
        raise RuntimeError("FFmpeg is required for MP4 video; install ffmpeg with libx264 support")
    output.parent.mkdir(parents=True, exist_ok=True)
    color = tuple(colormaps["magma"](0, bytes=True)[:3])
    frame = Image.new("RGB", (WIDTH, HEIGHT), color).tobytes()
    with TemporaryDirectory(prefix=".video-check-", dir=output.parent) as folder:
        sample = Path(folder) / "probe.mp4"
        try:
            result = subprocess.run(ffmpeg_command(binary, fps, sample), input=frame * 2,
                                    capture_output=True, timeout=30, check=False)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("FFmpeg test encode timed out") from error
        header = b""
        if sample.is_file():
            with sample.open("rb") as file:
                header = file.read(8)
        if result.returncode or header[4:8] != b"ftyp":
            detail = result.stderr.decode(errors="replace").strip() or "no valid MP4 output"
            raise RuntimeError("FFmpeg test encode failed: " + detail)
    return binary


def pixel_indices(grid, xlim, ylim, width, height):
    # Nearest node in the physical triangular metric, wrapping on the axial torus.
    x = xlim[0] + (np.arange(width) + .5) * (xlim[1] - xlim[0]) / width
    y = ylim[1] - (np.arange(height) + .5) * (ylim[1] - ylim[0]) / height
    r = 2 * y[:, None] / (np.sqrt(3) * grid.a)
    q = x[None, :] / grid.a - r / 2
    rq, rr = np.floor(q), np.floor(r)
    distances = [(q - rq - i)**2 + (q-rq-i)*(r-rr-j) + (r-rr-j)**2
                 for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
    nearest = np.argmin(distances, axis=0)
    return ((rq.astype(int) + nearest // 2 + grid.shape[0]//2) % grid.shape[0],
            (rr.astype(int) + nearest % 2 + grid.shape[1]//2) % grid.shape[1])


class FramePainter:
    def __init__(self, history, view):
        from matplotlib import colormaps
        from PIL import Image, ImageDraw, ImageFont

        self.Image, self.Draw = Image, ImageDraw.Draw
        self.font = ImageFont.load_default(size=15)
        self.header = ImageFont.load_default(size=20)
        self.history, self.view = history, view
        self.tracks = history.camera.get("show_tracks", list(history.tracks))
        self.xlim, self.ylim = history.camera["xlim"], history.camera["ylim"]
        columns, gap = len(self.tracks), 12
        self.series = history.camera.get("series")
        self.field_width = 590 if self.series else WIDTH
        if self.series and columns != 1:
            raise ValueError("A diagnostic side panel requires one field track")
        max_width, max_height = (self.field_width - (columns + 1) * gap) // columns, HEIGHT - 108
        ratio = (self.xlim[1] - self.xlim[0]) / (self.ylim[1] - self.ylim[0])
        self.width = min(max_width, round(max_height * ratio))
        self.height = min(max_height, round(self.width / ratio))
        self.center_y = 67 + (max_height - self.height) // 2
        self.x = (self.field_width - (self.width * columns + (columns - 1) * gap)) // 2
        self.gap = gap
        self.indices = pixel_indices(history.grid, self.xlim, self.ylim, self.width, self.height)
        cmap = {"energy": "magma", "amplitude": "viridis", "phase": "twilight"}[view]
        self.colors = colormaps[cmap](np.linspace(0, 1, 256), bytes=True)[:, :3]
        if self.series:
            self.chart = self.prepare_chart()

    def prepare_chart(self):
        time, data = self.history.series(self.series["name"])
        finite = data[np.isfinite(data)]
        ceiling = max(1., float(finite.max()) * 1.1) if len(finite) else 1.
        chart = self.Image.new("RGB", (WIDTH-self.field_width, HEIGHT), (16, 20, 28))
        draw = self.Draw(chart)
        ink = "#d4e0e9"
        left, top, right, bottom = 43, 153, chart.width-20, 398
        for fraction in np.linspace(0, 1, 5):
            y = bottom-(bottom-top)*fraction
            draw.line((left, y, right, y), fill="#354252")
            draw.text((left-6, y), f"{fraction*ceiling:.2g}", font=self.font, fill=ink, anchor="rm")
            x = left + (right-left)*fraction
            draw.text((x, bottom+7), f"{time[0]+fraction*(time[-1]-time[0]):.0f}",
                      font=self.font, fill=ink, anchor="mt")
        draw.text((left, top-33), self.series["label"], font=self.header, fill=ink)
        draw.text(((left+right)//2, bottom+41), "model time", font=self.font, fill=ink, anchor="mt")
        x = left + (time-time[0])*(right-left)/(time[-1]-time[0])
        y = bottom - data*(bottom-top)/ceiling
        points = np.column_stack((x, y))
        valid = np.flatnonzero(np.isfinite(data))
        for group in np.split(valid, np.flatnonzero(np.diff(valid) > 1)+1):
            if len(group) > 1:
                draw.line([tuple(point) for point in points[group]], fill="#5ad7e0", width=3)
            elif len(group) == 1:
                i = group[0]
                draw.ellipse((x[i]-2,y[i]-2,x[i]+2,y[i]+2), fill="#5ad7e0")
        draw.text((left, bottom+70), "Gap: two cores unresolved", font=self.font, fill=ink)
        return chart, (left, top, right, bottom), (time[0], time[-1])

    def frame(self, index):
        hist, grid = self.history, self.history.grid
        canvas = self.Image.new("RGB", (WIDTH, HEIGHT), (16, 20, 28))
        draw = self.Draw(canvas)
        draw.text((24, 18), f"{hist.experiment}   {self.view}",
                  fill="white", font=self.header)
        draw.text((WIDTH-24, 18), f"t = {hist.times[index]:.9g}   step {hist.steps[index]}",
                  fill="white", font=self.header, anchor="ra")
        for panel, track in enumerate(self.tracks):
            field, energy = hist.frame_data(track, index)
            if self.view == "energy":
                lo, hi = hist.camera.get("energy_limits", [1e-6, 1.5])
                scaled = (np.log10(np.maximum(energy[self.indices] / grid.area, lo)) - np.log10(lo)) / np.log10(hi / lo)
            elif self.view == "amplitude":
                scaled = abs(field[self.indices]) / hist.camera.get("amplitude_max", 1.2)
            else:
                scaled = (np.angle(field[self.indices]) + np.pi) / (2 * np.pi)
            pixels = self.colors[np.rint(255 * np.clip(scaled, 0, 1)).astype(np.uint8)]
            if self.view == "phase":
                pixels[abs(field[self.indices]) < 1e-4] = (16, 20, 28)
            left = self.x + panel * (self.width + self.gap)
            canvas.paste(self.Image.fromarray(pixels), (left, self.center_y))
            for x0, y0 in hist.camera.get("initial_centers", []):
                x = left + self.width*(x0-self.xlim[0])/(self.xlim[1]-self.xlim[0])
                y = self.center_y + self.height*(self.ylim[1]-y0)/(self.ylim[1]-self.ylim[0])
                draw.ellipse((x-7,y-7,x+7,y+7), outline="#d4e0e9", width=1)
            phase = np.angle(field.flat[abs(field).argmax()])
            diagnostic = f"E = {energy.sum():.6g}   peak-site phase = {phase:+.3f} rad"
            draw.text((left, self.center_y-23), track, fill="white", font=self.font)
            draw.text((left, self.center_y+self.height+8), diagnostic, fill="white", font=self.font)
        if self.series:
            chart, (left, top, right, bottom), (start, stop) = self.chart
            canvas.paste(chart.crop((0, 57, chart.width, HEIGHT)), (self.field_width, 57))
            x = self.field_width + left + (right-left)*(hist.times[index]-start)/(stop-start)
            draw.line((x, top, x, bottom), fill="#f7d879", width=2)
        return canvas.tobytes()


def encode(history, plan, output, view, binary):
    painter = FramePainter(history, view)
    with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with TemporaryFile() as errors:
            with subprocess.Popen(ffmpeg_command(binary, plan.fps, staging),
                                  stdin=subprocess.PIPE, stderr=errors) as process:
                last, frame = None, None
                try:
                    for index in track_progress(plan.indices, "Rendering", "frames sent"):
                        if index != last:
                            frame = painter.frame(index)
                            last = index
                        process.stdin.write(frame)
                    process.stdin.close()
                    print("Finalizing MP4...", file=sys.stderr, flush=True)
                except BrokenPipeError:
                    pass
                except BaseException:
                    process.kill()
                    raise
                status = process.wait()
            if status:
                errors.seek(0)
                raise RuntimeError("FFmpeg encode failed: " + errors.read().decode(errors="replace").strip())
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)


def render(path, output, args, *, h5py=None, binary=None):
    h5py = h5py or require_hdf5()
    if Path(path).resolve() == output.resolve():
        raise ValueError("History and video output must be different files")
    with h5py.File(path, "r") as file:
        history = HistoryReader(file)
        plan = plan_video(history.times, args.fps or 30., args.sim_units_per_second,
                          args.t_start, args.t_end)
        if binary is None:
            plan.describe(history.times, history.grid.dt, history.every)
            binary = preflight_video(output, plan.fps)
            print("MP4 preflight passed.", flush=True)
        view = args.view or history.camera["view"]
        encode(history, plan, output, view, binary)
    print(f"MP4: {output.resolve()}", flush=True)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    add_timing_arguments(parser)
    args = parser.parse_args()
    try:
        render(args.history, args.output, args)
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
