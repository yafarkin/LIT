"""Report progress for a sequence with a known length."""

from math import ceil
import sys
from time import perf_counter


def track_progress(items, label, unit, *, first=1):
    """Yield each item and update the indicator after processing it.

    Use first=0 for a simulation that visits the initial state before step 1.
    """
    stream = sys.stderr
    terminal = stream.isatty()
    interval = 0.5 if terminal else 5.0
    total = len(items) + first - 1
    if not len(items):
        return

    started = perf_counter()
    last_update = started
    last_width = 0

    def display(done, now, final=False):
        nonlocal last_width
        fraction = done / total if total else int(final)
        elapsed = now - started
        eta = f"{ceil(elapsed * (1 / fraction - 1))}s" if fraction else "--"
        filled = int(20 * fraction)
        bar = "#" * filled + "-" * (20 - filled)
        line = f"{label} [{bar}] {fraction:6.1%}  {done}/{total} {unit}  ETA {eta}"
        if terminal:
            stream.write("\r" + line.ljust(last_width) + ("\n" if final else ""))
            last_width = len(line)
        else:
            stream.write(line + "\n")
        stream.flush()

    display(0, started)
    completed = False
    try:
        for done, item in enumerate(items, first):
            yield item
            now = perf_counter()
            if done == total or now - last_update >= interval:
                display(done, now, final=done == total)
                last_update = now
        completed = True
    finally:
        if terminal and not completed:
            stream.write("\n")
            stream.flush()
