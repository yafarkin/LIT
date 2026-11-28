"""Classify the measured trajectories without assigning particle identities."""

from collections import Counter
from dataclasses import asdict, replace

import numpy as np
from scipy.signal import find_peaks

from e7_analysis import group_speed
from experiments import table


def values(rows, key):
    return np.array([row[key] for row in rows], dtype=float)


def intervals(mask):
    indices = np.flatnonzero(mask)
    return [part for part in np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1) if len(part)]


def single_metrics(rows):
    time = values(rows, "time")
    phase = np.unwrap(values(rows, "positive_phase"))
    late = time >= time[-1]/2
    period = 2*np.pi/np.polyfit(time[late], phase[late], 1)[0]
    drift = {}
    for name in ("positive", "negative", "offset"):
        x, y = values(rows, f"{name}_x"), values(rows, f"{name}_y")
        drift[name] = np.max(np.hypot(x-x[0], y-y[0]))
    q = values(rows, "positive_charge")
    e = values(rows, "positive_energy")
    density_error = values(rows, "sign_density_max_difference").max()
    opposite_q_error = np.max(abs(q+values(rows, "negative_charge")))
    if density_error > 1e-10 or opposite_q_error > 1e-9:
        raise RuntimeError("Conjugate controls should have identical energy density and opposite charge")
    return dict(period=period, energy=e[0], charge=q[0], local_energy_fraction=rows[-1]["positive_local_energy_r6"]/e[-1],
                energy_sign_difference_max=density_error, charge_sign_sum_max=opposite_q_error,
                drift_from_measured_start=drift, max_charge_drift=np.max(abs(q-q[0])))


def summarize(rows, case, cfg, grid, single, profile_boundary, vg=None):
    time, d = values(rows, "time"), values(rows, "distance")
    effective = np.isfinite(d)
    segments = intervals(effective)
    first, last = rows[0], rows[-1]
    duration = time[-1]
    period = single["period"]
    # Compare windows rather than a single lattice crossing or a one-sample dropout.
    count = max(3, round(period / cfg["sample_interval"]))
    start_values, late_values = d[:count], d[-count:]
    d0 = np.nanmedian(start_values) if np.isfinite(start_values).any() else None
    dlate = np.nanmedian(late_values) if np.isfinite(late_values).any() else None
    late = rows[-count:]
    late_counts = Counter(row["state"] for row in late)
    longs = [part for part in intervals(~effective) if len(part) >= count//2]
    lo = np.nanmin(d) if segments else None
    hi = np.nanmax(d) if segments else None
    range_d = hi-lo if segments else None
    noise = max(cfg["minimum_motion"], 4*max(single["drift_from_measured_start"].values()))
    cycles = 0
    spans = []
    for run in segments:
        if len(run) < 5:
            continue
        local = d[run]
        peaks, _ = find_peaks(local, prominence=cfg["minimum_cycle_prominence"], distance=count)
        troughs, _ = find_peaks(-local, prominence=cfg["minimum_cycle_prominence"], distance=count)
        for left, right in zip(peaks, peaks[1:]):
            if np.any((troughs > left) & (troughs < right)):
                cycles += 1
                spans.append([time[run[left]], time[run[right]]])
    late_resolved = late_counts.get("two resolved", 0) >= .75*len(late)
    if not segments:
        outcome = "unresolved"
    elif longs:
        if not late_resolved:
            outcome = ("approach to one maximum" if late_counts.get("one maximum", 0) > len(late)/2
                       else "approach to an unresolved structure")
        elif longs[-1][-1] < len(rows) - 1:
            outcome = "approach and separation"
        else:
            outcome = "intermittently resolved"
    elif effective.mean() < .9:
        outcome = "intermittently resolved"
    elif range_d <= noise:
        outcome = "weak"
    elif cycles >= 1 and dlate is not None and abs(dlate-d0) < max(.7, .35*range_d):
        outcome = "resolved oscillations"
    elif dlate is not None and d0 is not None and dlate < d0-noise:
        outcome = "approach"
    elif dlate is not None and d0 is not None and dlate > d0+noise:
        outcome = "approach and separation" if d0-lo > max(noise, .3) else "separation"
    else:
        outcome = "resolved drifting pair"

    phase = values(rows, "relative_phase_unwrapped")
    phase_group = max(intervals(np.isfinite(phase)), key=len, default=np.array([], dtype=int))
    # A half-period mean after a comparable initial window measures the early tendency.
    early = d[count:3*count]
    early_median = np.nanmedian(early) if np.isfinite(early).any() else None
    centers = np.concatenate((np.hypot(values(rows, "left_x"), values(rows, "left_y")),
                              np.hypot(values(rows, "right_x"), values(rows, "right_y"))))
    max_center = np.nanmax(centers) if np.isfinite(centers).any() else cfg["observation_radius"]
    speed = group_speed(grid) if vg is None else vg
    # Bound the return of small-amplitude radiation to the whole search disk.
    period_length = min(grid.shape)*grid.a
    source = max(profile_boundary+case.distance/2, min(max_center+4, cfg["observation_radius"]))
    path = period_length-source-cfg["observation_radius"]
    q = values(rows, "charge")
    e = values(rows, "energy")
    longest_group = max(segments, key=lambda g: time[g[-1]]-time[g[0]], default=[])
    longest = time[longest_group[-1]]-time[longest_group[0]] if len(longest_group) else 0.
    phase_turns = {}
    for side in ("left", "right"):
        core_phase = values(rows, f"{side}_phase_unwrapped")
        group = longest_group
        phase_turns[side] = ((core_phase[group[-1]]-core_phase[group[0]])/(2*np.pi)
                             if len(group) and np.isfinite(core_phase[group]).all() else None)
    last_valid = segments[-1][-1] if segments else None
    return dict(case=asdict(case), grid=dict(shape=grid.shape, a=grid.a, dt=grid.dt, c0=grid.c0),
                outcome=outcome, end=duration, turns=duration/period, period=period,
                distance_first=first["distance"], distance_min=lo, distance_max=hi,
                distance_last=last["distance"], distance_last_resolved=d[last_valid] if last_valid is not None else None,
                distance_span=range_d, early_delta=early_median-d0 if early_median is not None and d0 is not None else None,
                median_initial_distance=d0, median_late_distance=dlate,
                measured_motion_threshold=noise, max_resolved_center_radius=max_center,
                resolved_fraction=effective.mean(), longest_resolved_turns=longest/period,
                actual_phase_turns_in_longest_resolved_segment=phase_turns,
                first_unresolved_time=time[np.flatnonzero(~effective)[0]] if not effective.all() else None,
                first_sustained_unresolved=time[longs[0][0]] if longs else None,
                final_states=dict(late_counts), cycles=cycles, cycle_intervals=spans,
                relative_phase_slope=(np.polyfit(time[phase_group], phase[phase_group], 1)[0]
                                      if len(phase_group) > 4 else None),
                initial_energy=e[0], initial_charge=q[0],
                initial_component_energy_sum=first["initial_component_energy_sum"],
                initial_component_charge_sum=first["initial_component_charge_sum"],
                initial_charge_excess=q[0]-first["initial_component_charge_sum"],
                initial_energy_excess=e[0]-first["initial_component_energy_sum"],
                max_relative_energy_drift=np.max(abs((e-e[0])/e[0])),
                max_charge_drift_over_controls=np.max(abs(q-q[0]))/(2*abs(single["charge"])),
                estimated_group_return=path/speed, maximum_sampled_group_speed=speed,
                strict_earliest_return=path*grid.dt/grid.a)


def choose_demo(scans):
    resolved = [(key, item) for key, item in scans.items() if item["outcome"] == "resolved oscillations"]
    if resolved:
        return max(resolved, key=lambda pair: (pair[1]["cycles"], pair[1]["longest_resolved_turns"]))[0]
    rest = [(key, item) for key, item in scans.items()
            if not item["case"]["speed_fraction"] and item["first_sustained_unresolved"] is not None
            and item["outcome"] in ("approach to one maximum", "approach to an unresolved structure")]
    if rest:
        # Prefer a visible approach with time for the late structure.
        return max(rest, key=lambda pair: min(pair[1]["first_sustained_unresolved"],
                                              pair[1]["end"]-pair[1]["first_sustained_unresolved"]))[0]
    return max(scans, key=lambda key: scans[key]["distance_span"] or 0.)


def boundary_cases(scan, cases):
    by_d = {}
    for case in cases:
        if not case.speed_fraction and case.right_sign == 1:
            by_d.setdefault(case.distance, []).append(case)
    neighbors = [(left, right) for subset in by_d.values()
                 for left, right in zip(subset, subset[1:])
                 if scan[left.name]["outcome"] != scan[right.name]["outcome"]]
    if not neighbors:
        return []
    left, right = max(neighbors, key=lambda pair: (
        scan[pair[0].name]["outcome"] == "approach to one maximum",
        (scan[pair[0].name]["first_sustained_unresolved"] or 0)))
    sections = np.linspace(left.phase_pi, right.phase_pi, 5)[1:-1]
    return [replace(left, name=f"boundary_d{left.distance:g}_p{phase:g}", phase_pi=phase) for phase in sections]


def make_outcome_table(out, all_runs):
    table(out / "outcomes.csv", [dict(id=name, outcome=x["outcome"], d_start=x["case"]["distance"],
          phase_over_pi=x["case"]["phase_pi"], sign_right=x["case"]["right_sign"],
          inward_v_over_c0=x["case"]["speed_fraction"], a=x["grid"]["a"], dt=x["grid"]["dt"],
          end=x["end"], turns=x["turns"], d_first=x["distance_first"], d_min=x["distance_min"],
          d_max=x["distance_max"], d_last=x["distance_last"], fraction_resolved=x["resolved_fraction"],
          earliest_long_loss=x["first_sustained_unresolved"], distance_cycles=x["cycles"],
          charge_drift_normalized=x["max_charge_drift_over_controls"], energy_drift=x["max_relative_energy_drift"])
          for name, x in all_runs.items()])
