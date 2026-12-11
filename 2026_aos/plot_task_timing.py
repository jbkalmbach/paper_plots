#!/usr/bin/env python
# This file is part of the 2026 AOS paper plots.
#
# Developed for the Vera C. Rubin Observatory Telescope and Site Systems.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Progression of pipeline task timings over time for the 2026 AOS paper.

Reads the RubinTV sidecar metadata JSON files (one per ``dayObs``, each a
dict keyed by sequence number) and plots how a task's per-quantum runtime has
evolved night to night, with optional annotations marking code deployments.

Each ``dayObs_YYYYMMDD.json`` entry stores, per task, the numeric summaries
``<task> mean/min/max runtime``, ``<task> std dev`` and ``<task> fail count``,
plus a ``<task> timings`` dict holding the individual per-quantum runtimes as
strings like ``"✅ in 6.9"``. By default this module parses those individual
timings so the daily distribution reflects every quantum that ran.

Example
-------
>>> from plot_task_timing import plot_task_timing_progression
>>> deployments = {
...     20250601: "ts_wep w_2025_22",
...     20251015: "danish 1.2 (triangle modes)",
...     20260201: "blitz Zernikes",
... }
>>> fig, ax = plot_task_timing_progression(
...     "/sdf/home/m/mfl/u/rubintv/raPerformance/sidecar_metadata",
...     task="calcZernikesTask",
...     deployments=deployments,
... )
>>> fig.savefig("calc_zernikes_timing.pdf", dpi=300, bbox_inches="tight")
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import pickle
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "load_task_timings",
    "clear_timing_cache",
    "plot_task_timing_progression",
    "plot_deployment_histograms",
    "plot_task_timing_summary",
    "plot_deployment_means",
    "load_sidecar_values",
    "plot_zernike_delivery_progression",
]

ZERNIKE_DELIVERY_KEY = "Zernike delivery time (shutter)"


_DAYOBS_RE = re.compile(r"dayObs_(\d{8})\.json$")
_TIMING_RE = re.compile(r"in\s+([0-9]*\.?[0-9]+)")

# In-memory cache of loaded timings, keyed by (dir, task, metric, min, max).
# Each value is (signature, per_day); the signature is invalidated when the
# set of matching files or their modification times change.
_TIMING_CACHE: dict[tuple, tuple[tuple, dict]] = {}


def clear_timing_cache() -> None:
    """Empty the in-memory timings cache (see `load_task_timings`)."""
    _TIMING_CACHE.clear()


def day_obs_to_datetime(day_obs: int | str) -> datetime:
    """Convert an integer/string ``YYYYMMDD`` dayObs to a `datetime`."""
    return datetime.strptime(str(int(day_obs)), "%Y%m%d")


def _parse_timing(value: Any) -> float | None:
    """Pull the runtime in seconds out of a timing string like ``"✅ in 6.9"``.

    Returns ``None`` for failures or anything without a parseable number.
    """
    if not isinstance(value, str):
        return None
    match = _TIMING_RE.search(value)
    if match is None:
        return None
    return float(match.group(1))


def load_task_timings(
    metadata_dir: str | Path,
    task: str = "calcZernikesTask",
    metric: str = "samples",
    day_obs_min: int | None = None,
    day_obs_max: int | None = None,
    cache: bool = True,
    refresh: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Load per-dayObs runtime samples for a task from the sidecar metadata.

    The parse over all ``dayObs_*.json`` files is the slow part, and it depends
    only on ``task``/``metric``/date bounds -- not on which deployments you
    later plot. Results are therefore cached (keyed on those arguments) so that
    re-plotting with different deployments does not re-read the folder. The
    cache is invalidated automatically if the set of matching files or their
    modification times change (e.g. a new night lands).

    Parameters
    ----------
    metadata_dir : `str` or `pathlib.Path`
        Directory holding ``dayObs_YYYYMMDD.json`` files.
    task : `str`, optional
        Task name as it appears in the metadata keys (default
        ``"calcZernikesTask"``).
    metric : `str`, optional
        Where per-dayObs samples come from:

        * ``"samples"`` (default) -- every individual per-quantum runtime,
          parsed from the ``<task> timings`` dict. Richest view.
        * ``"mean"`` / ``"min"`` / ``"max"`` -- one value per sequence number,
          read from the numeric ``<task> <metric> runtime`` field.
    day_obs_min, day_obs_max : `int`, optional
        Inclusive ``YYYYMMDD`` bounds; days outside are skipped.
    cache : `bool`, optional
        If `True` (default) use and populate the in-memory cache. Set `False`
        to always re-read.
    refresh : `bool`, optional
        If `True`, ignore any cached result and re-read, then overwrite the
        cache. Use after editing the metadata files in place.
    cache_dir : `str` or `pathlib.Path`, optional
        If given, also persist the parsed result to a pickle in this directory
        so the cache survives a kernel/process restart. The on-disk entry
        carries the same file signature and is ignored if it no longer matches.

    Returns
    -------
    per_day : `dict`
        Maps ``dayObs`` (int) to a dict with keys ``"samples"`` (1-D
        `numpy.ndarray` of runtimes in seconds), ``"n_fail"`` (int, total
        ``fail count`` that day) and ``"n_quanta"`` (int, number of samples).
        Days with no data for the task are omitted.
    """
    metadata_dir = Path(metadata_dir)
    if metric == "samples":
        timings_key = f"{task} timings"
    elif metric in ("mean", "min", "max"):
        numeric_key = f"{task} {metric} runtime"
    else:
        raise ValueError(f"metric must be 'samples', 'mean', 'min' or 'max', got {metric!r}")
    fail_key = f"{task} fail count"

    paths = sorted(glob.glob(str(metadata_dir / "dayObs_*.json")))
    # Signature for cache invalidation: file count + the newest mtime. Cheap to
    # compute and catches both new nights and in-place edits.
    signature = (
        len(paths),
        max((os.path.getmtime(p) for p in paths), default=0.0),
    )
    cache_key = (str(metadata_dir.resolve()), task, metric, day_obs_min, day_obs_max)

    if cache and not refresh and cache_key in _TIMING_CACHE:
        cached_sig, cached = _TIMING_CACHE[cache_key]
        if cached_sig == signature:
            return cached

    disk_path: Path | None = None
    if cache_dir is not None:
        digest = hashlib.sha1(repr(cache_key).encode()).hexdigest()[:16]
        disk_path = Path(cache_dir) / f"task_timings_{task}_{metric}_{digest}.pkl"
        if not refresh and disk_path.exists():
            try:
                with open(disk_path, "rb") as f:
                    disk_sig, disk_per_day = pickle.load(f)
                if disk_sig == signature:
                    if cache:
                        _TIMING_CACHE[cache_key] = (signature, disk_per_day)
                    return disk_per_day
            except (pickle.UnpicklingError, EOFError, ValueError):
                pass  # corrupt/stale on-disk cache: fall through and re-read

    per_day: dict[int, dict[str, Any]] = {}
    for path in paths:
        match = _DAYOBS_RE.search(path)
        if match is None:
            continue
        day_obs = int(match.group(1))
        if day_obs_min is not None and day_obs < day_obs_min:
            continue
        if day_obs_max is not None and day_obs > day_obs_max:
            continue

        with open(path) as f:
            day_data = json.load(f)

        samples: list[float] = []
        n_fail = 0
        for entry in day_data.values():
            if not isinstance(entry, dict):
                continue
            try:
                n_fail += int(float(entry.get(fail_key, 0) or 0))
            except (TypeError, ValueError):
                pass
            if metric == "samples":
                timings = entry.get(timings_key)
                if not isinstance(timings, dict):
                    continue
                for key, value in timings.items():
                    if key == "DISPLAY_VALUE":
                        continue
                    parsed = _parse_timing(value)
                    if parsed is not None:
                        samples.append(parsed)
            else:
                value = entry.get(numeric_key)
                # The numeric fields are sometimes stored as strings
                # (e.g. "20.42"), so coerce rather than calling np.isfinite
                # on a str (which raises a TypeError).
                if value is not None:
                    try:
                        parsed = float(value)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(parsed):
                        samples.append(parsed)

        if samples:
            per_day[day_obs] = {
                "samples": np.asarray(samples, dtype=float),
                "n_fail": n_fail,
                "n_quanta": len(samples),
            }

    if cache:
        _TIMING_CACHE[cache_key] = (signature, per_day)
    if disk_path is not None:
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        with open(disk_path, "wb") as f:
            pickle.dump((signature, per_day), f)
    return per_day


def plot_task_timing_progression(
    metadata_dir: str | Path | None = None,
    task: str = "calcZernikesTask",
    deployments: dict[int | str, str] | None = None,
    metric: str = "samples",
    stat: str = "median",
    band: tuple[float, float] | None = (16.0, 84.0),
    day_obs_min: int | None = None,
    day_obs_max: int | None = None,
    max_gap_days: int | None = 7,
    show_points: bool = False,
    ax: Any = None,
    figsize: tuple[float, float] = (11.0, 5.0),
    color: str = "C0",
    deployment_color: str = "firebrick",
    deployment_colors: dict[int | str, Any] | None = None,
    per_day: dict[int, dict[str, Any]] | None = None,
    cache: bool = True,
    refresh: bool = False,
) -> tuple[Any, Any]:
    """Plot the night-to-night progression of a task's runtime.

    Draws a central-statistic line (per observing night) with an optional
    shaded percentile band, and marks code deployments as labelled vertical
    lines.

    Parameters
    ----------
    metadata_dir : `str` or `pathlib.Path`
        Directory of ``dayObs_YYYYMMDD.json`` sidecar metadata files.
    task : `str`, optional
        Task name (default ``"calcZernikesTask"``).
    deployments : `dict`, optional
        Maps a ``dayObs`` (``int`` or ``str`` ``YYYYMMDD``) to an annotation
        string. Each is drawn as a dashed vertical line with a rotated label,
        so you can highlight when a deployment may have changed performance.
    metric : `str`, optional
        Sample source, see `load_task_timings` (default ``"samples"``).
    stat : `str`, optional
        Central statistic per night: ``"median"`` (default) or ``"mean"``.
    band : `tuple` of `float`, optional
        Lower/upper percentiles for the shaded band (default ``(16, 84)``,
        i.e. the central 68%). Pass ``None`` to disable the band.
    day_obs_min, day_obs_max : `int`, optional
        Inclusive ``YYYYMMDD`` bounds on the days plotted.
    max_gap_days : `int`, optional
        Break the line and band wherever consecutive observing nights are more
        than this many days apart, so stretches with no data read as gaps
        rather than an interpolated trend (default 7). Pass `None` to connect
        across all gaps. The faint sample points (``show_points``) are
        unaffected.
    show_points : `bool`, optional
        If `True`, overlay every individual sample as faint points.
    ax : `matplotlib.axes.Axes`, optional
        Axis to draw on; a new figure/axis is created if omitted.
    figsize : `tuple` of `float`, optional
        Figure size when creating a new figure.
    color : `str`, optional
        Color for the runtime line/band.
    deployment_color : `str`, optional
        Default color for the deployment marker lines and labels.
    deployment_colors : `dict`, optional
        Maps a ``dayObs`` to a per-deployment color for its marker line and
        label, overriding ``deployment_color`` for that deployment. Used by
        `plot_task_timing_summary` to match each line to its histogram.
    per_day : `dict`, optional
        A result from `load_task_timings` to plot directly, skipping the folder
        read. When given, ``metadata_dir`` is not needed. Load once and pass it
        in to re-plot (e.g. with different deployments) without re-reading.
    cache, refresh : `bool`, optional
        Forwarded to `load_task_timings` when ``per_day`` is not supplied.

    Returns
    -------
    fig, ax : `matplotlib.figure.Figure`, `matplotlib.axes.Axes`
        The figure and axis drawn on.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    if stat not in ("median", "mean"):
        raise ValueError(f"stat must be 'median' or 'mean', got {stat!r}")

    if per_day is None:
        if metadata_dir is None:
            raise ValueError("Provide either metadata_dir or per_day.")
        per_day = load_task_timings(
            metadata_dir,
            task=task,
            metric=metric,
            day_obs_min=day_obs_min,
            day_obs_max=day_obs_max,
            cache=cache,
            refresh=refresh,
        )
    if not per_day:
        raise ValueError(f"No {task!r} timing data found in {metadata_dir}.")

    days = sorted(per_day)
    dates = [day_obs_to_datetime(d) for d in days]
    central_fn = np.median if stat == "median" else np.mean
    central = np.array([central_fn(per_day[d]["samples"]) for d in days])

    # Break the connected line/band wherever there is a multi-day gap between
    # observing nights, by inserting a NaN sample at each gap. matplotlib
    # leaves a gap in plot()/fill_between() at NaN values.
    def _break_gaps(series: np.ndarray) -> tuple[list[datetime], np.ndarray]:
        if max_gap_days is None:
            return dates, series
        out_dates: list[datetime] = []
        out_vals: list[float] = []
        for i, (dt, day) in enumerate(zip(dates, days)):
            if i > 0 and (dt - dates[i - 1]).days > max_gap_days:
                out_dates.append(dates[i - 1] + (dt - dates[i - 1]) / 2)
                out_vals.append(np.nan)
            out_dates.append(dt)
            out_vals.append(series[i])
        return out_dates, np.asarray(out_vals, dtype=float)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if show_points:
        pt_x: list[datetime] = []
        pt_y: list[float] = []
        for d, dt in zip(days, dates):
            s = per_day[d]["samples"]
            pt_x.extend([dt] * len(s))
            pt_y.extend(s.tolist())
        ax.plot(
            pt_x, pt_y, ".", color=color, alpha=0.08, ms=3,
            markeredgewidth=0, zorder=1, label="_nolegend_",
        )

    if band is not None:
        lo = np.array([np.percentile(per_day[d]["samples"], band[0]) for d in days])
        hi = np.array([np.percentile(per_day[d]["samples"], band[1]) for d in days])
        band_dates, lo_b = _break_gaps(lo)
        _, hi_b = _break_gaps(hi)
        ax.fill_between(
            band_dates, lo_b, hi_b, color=color, alpha=0.2, zorder=2,
            label=f"{band[0]:g}–{band[1]:g} percentile",
        )

    line_dates, central_b = _break_gaps(central)
    ax.plot(
        line_dates, central_b, "-", color=color, lw=1.5, zorder=3,
        label=f"nightly {stat}",
    )

    # Deployment annotations.
    if deployments:
        ymin, ymax = ax.get_ylim()
        for day_obs, label in sorted(deployments.items(), key=lambda kv: int(kv[0])):
            dt = day_obs_to_datetime(day_obs)
            dcolor = deployment_color
            if deployment_colors is not None and day_obs in deployment_colors:
                dcolor = deployment_colors[day_obs]
            ax.axvline(dt, color=dcolor, ls="--", lw=1.2, alpha=0.8, zorder=4)
            ax.annotate(
                label,
                xy=(dt, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(3, -3),
                textcoords="offset points",
                rotation=90,
                va="top",
                ha="left",
                fontsize="small",
                color=dcolor,
                zorder=5,
            )

    ax.set_xlabel("Observing night (dayObs)")
    ax.set_ylabel(f"{task} {metric} runtime (s)")
    ax.set_title(f"{task} {metric} runtime progression")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.margins(x=0.01)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize="small", framealpha=0.9)
    return fig, ax


def _deployment_colors(deployments: dict[int | str, str], cmap: str = "turbo") -> dict[int, Any]:
    """Assign a distinct color to each deployment, ordered by date."""
    import matplotlib.pyplot as plt

    days = sorted(int(d) for d in deployments)
    n = len(days)
    cm = plt.get_cmap(cmap)
    # Sample the interior of the colormap to avoid its extreme (often pale)
    # endpoints when there are only a few deployments.
    fracs = [0.5] if n == 1 else [0.08 + 0.84 * i / (n - 1) for i in range(n)]
    return {day: cm(frac) for day, frac in zip(days, fracs)}


def _bucket_samples_by_deployment(
    per_day: dict[int, dict[str, Any]],
    deployments: dict[int | str, str],
    include_pre: bool = False,
) -> list[dict[str, Any]]:
    """Group per-night samples into deployment eras.

    Each deployment date begins an era running until the next deployment date
    (or the end of the data). Returns an ordered list of eras, each a dict
    with ``day_obs`` (the deployment dayObs, or ``None`` for the pre-deployment
    era), ``label`` and ``samples`` (concatenated `numpy.ndarray`).
    """
    deploy_days = sorted(int(d) for d in deployments)
    # Map normalized int dayObs back to the original key for label lookup.
    key_by_int = {int(d): d for d in deployments}
    bounds = deploy_days + [np.inf]

    eras: list[dict[str, Any]] = []
    if include_pre and deploy_days:
        pre = [per_day[d]["samples"] for d in sorted(per_day) if d < deploy_days[0]]
        if pre:
            eras.append(
                {
                    "day_obs": None,
                    "label": f"before {deployments[key_by_int[deploy_days[0]]]}",
                    "samples": np.concatenate(pre),
                }
            )

    for lo, hi in zip(bounds[:-1], bounds[1:]):
        chunk = [per_day[d]["samples"] for d in sorted(per_day) if lo <= d < hi]
        samples = np.concatenate(chunk) if chunk else np.array([], dtype=float)
        eras.append(
            {
                "day_obs": lo,
                "label": deployments[key_by_int[lo]],
                "samples": samples,
            }
        )
    return eras


def plot_deployment_histograms(
    metadata_dir: str | Path | None = None,
    deployments: dict[int | str, str] | None = None,
    task: str = "calcZernikesTask",
    metric: str = "samples",
    bins: int | Any = 40,
    hist_range: tuple[float, float] | None = None,
    range_percentile: float = 99.0,
    density: bool = True,
    include_pre: bool = False,
    day_obs_min: int | None = None,
    day_obs_max: int | None = None,
    colors: dict[int | str, Any] | None = None,
    ax: Any = None,
    figsize: tuple[float, float] = (11.0, 4.0),
    per_day: dict[int, dict[str, Any]] | None = None,
    cache: bool = True,
    refresh: bool = False,
) -> tuple[Any, Any]:
    """Overlay per-deployment runtime distributions with shared bin borders.

    Each deployment date defines an era (until the next deployment), and all
    runtime samples in that era are histogrammed. Every histogram uses the
    same bin edges so the distributions are directly comparable.

    Parameters
    ----------
    metadata_dir : `str` or `pathlib.Path`
        Directory of ``dayObs_YYYYMMDD.json`` sidecar metadata files.
    deployments : `dict`
        Maps a ``dayObs`` (``int`` or ``str`` ``YYYYMMDD``) to a label. One
        histogram is drawn per entry, covering that deployment's era.
    task, metric : `str`, optional
        See `load_task_timings`.
    bins : `int` or array-like, optional
        Number of bins (spanning the shared range) or explicit bin edges
        (default 40).
    hist_range : `tuple` of `float`, optional
        ``(low, high)`` runtime range for the shared bins. If omitted, it runs
        from the overall minimum to the ``range_percentile`` of all samples
        (to keep extreme outliers from flattening the plot).
    range_percentile : `float`, optional
        Upper percentile used for the automatic range (default 99).
    density : `bool`, optional
        If `True` (default) normalize each histogram to a probability density,
        so eras with different sample counts remain comparable.
    include_pre : `bool`, optional
        If `True`, add a histogram for the period before the first deployment.
    day_obs_min, day_obs_max : `int`, optional
        Inclusive ``YYYYMMDD`` bounds on the days included.
    colors : `dict`, optional
        Maps a ``dayObs`` to a color for its histogram. Defaults to a distinct
        color per deployment.
    ax : `matplotlib.axes.Axes`, optional
        Axis to draw on; a new figure/axis is created if omitted.
    figsize : `tuple` of `float`, optional
        Figure size when creating a new figure.
    per_day : `dict`, optional
        A result from `load_task_timings` to use directly, skipping the folder
        read. When given, ``metadata_dir`` is not needed.
    cache, refresh : `bool`, optional
        Forwarded to `load_task_timings` when ``per_day`` is not supplied.

    Returns
    -------
    fig, ax : `matplotlib.figure.Figure`, `matplotlib.axes.Axes`
    """
    import matplotlib.pyplot as plt

    if not deployments:
        raise ValueError("deployments must be a non-empty {dayObs: label} mapping.")

    if per_day is None:
        if metadata_dir is None:
            raise ValueError("Provide either metadata_dir or per_day.")
        per_day = load_task_timings(
            metadata_dir,
            task=task,
            metric=metric,
            day_obs_min=day_obs_min,
            day_obs_max=day_obs_max,
            cache=cache,
            refresh=refresh,
        )
    if not per_day:
        raise ValueError(f"No {task!r} timing data found in {metadata_dir}.")

    eras = _bucket_samples_by_deployment(per_day, deployments, include_pre=include_pre)
    all_samples = np.concatenate(
        [era["samples"] for era in eras if era["samples"].size] or [np.array([0.0])]
    )

    # Shared bin edges for every era.
    if np.isscalar(bins):
        if hist_range is None:
            lo = float(np.min(all_samples))
            hi = float(np.percentile(all_samples, range_percentile))
            if hi <= lo:
                hi = lo + 1.0
        else:
            lo, hi = hist_range
        edges = np.linspace(lo, hi, int(bins) + 1)
    else:
        edges = np.asarray(bins, dtype=float)

    if colors is None:
        colors = _deployment_colors(deployments)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for era in eras:
        samples = era["samples"]
        if samples.size == 0:
            continue
        med = float(np.median(samples))
        # Pre-deployment era (day_obs None) gets a neutral gray so it does not
        # clash with the first deployment's color.
        color = "0.5" if era["day_obs"] is None else colors.get(era["day_obs"])
        ax.hist(
            samples,
            bins=edges,
            density=density,
            histtype="step",
            lw=1.6,
            color=color,
            label=f"{era['label']}  (n={samples.size}, med={med:.1f}s)",
        )

    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel(f"{task} {metric} runtime (s)")
    ax.set_ylabel("density" if density else "count")
    ax.set_title(f"{task} {metric} runtime distribution by deployment")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize="small", framealpha=0.9)
    return fig, ax


def plot_task_timing_summary(
    metadata_dir: str | Path,
    deployments: dict[int | str, str],
    task: str = "calcZernikesTask",
    metric: str = "samples",
    stat: str = "median",
    band: tuple[float, float] | None = (16.0, 84.0),
    max_gap_days: int | None = 7,
    show_points: bool = False,
    bins: int | Any = 40,
    hist_range: tuple[float, float] | None = None,
    range_percentile: float = 99.0,
    density: bool = True,
    include_pre: bool = False,
    day_obs_min: int | None = None,
    day_obs_max: int | None = None,
    figsize: tuple[float, float] = (11.0, 9.0),
    color: str = "C0",
    cmap: str = "turbo",
    per_day: dict[int, dict[str, Any]] | None = None,
    cache: bool = True,
    refresh: bool = False,
) -> tuple[Any, Any]:
    """Two-panel figure: runtime progression (top) and per-deployment
    histograms (bottom), with each deployment drawn in a matching color.

    The timings are loaded once (via the cache in `load_task_timings`) and
    shared between both panels, so re-running with different ``deployments``
    does not re-read the folder. Pass a preloaded ``per_day`` to skip loading
    entirely.

    Returns
    -------
    fig, (ax_top, ax_hist) : `matplotlib.figure.Figure`, `tuple` of `Axes`
    """
    import matplotlib.pyplot as plt

    colors = _deployment_colors(deployments, cmap=cmap) if deployments else None

    # Load once (cached) and feed both panels the same samples.
    if per_day is None:
        if metadata_dir is None:
            raise ValueError("Provide either metadata_dir or per_day.")
        per_day = load_task_timings(
            metadata_dir,
            task=task,
            metric=metric,
            day_obs_min=day_obs_min,
            day_obs_max=day_obs_max,
            cache=cache,
            refresh=refresh,
        )

    fig, (ax_top, ax_hist) = plt.subplots(2, 1, figsize=figsize)
    plot_task_timing_progression(
        task=task,
        deployments=deployments,
        metric=metric,
        stat=stat,
        band=band,
        max_gap_days=max_gap_days,
        show_points=show_points,
        ax=ax_top,
        color=color,
        deployment_colors=colors,
        per_day=per_day,
    )
    plot_deployment_histograms(
        deployments=deployments,
        task=task,
        metric=metric,
        bins=bins,
        hist_range=hist_range,
        range_percentile=range_percentile,
        density=density,
        include_pre=include_pre,
        colors=colors,
        ax=ax_hist,
        per_day=per_day,
    )
    fig.tight_layout()
    return fig, (ax_top, ax_hist)


# Fixed color/marker order for multiple series in `plot_deployment_means`.
_SERIES_STYLES = (
    dict(color="#2F6B8A", marker="o"),
    dict(color="#C8613A", marker="s"),
    dict(color="#4E9B7A", marker="^"),
    dict(color="#7A5195", marker="D"),
)


def _era_stats(
    eras: list[dict[str, Any]], stat: str, error: str,
    percentile: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Central value, lower/upper error and sample count for each era."""
    centers, lo_err, hi_err, counts = [], [], [], []
    for era in eras:
        samples = era["samples"][np.isfinite(era["samples"])]
        counts.append(int(samples.size))
        if samples.size == 0:
            centers.append(np.nan)
            lo_err.append(np.nan)
            hi_err.append(np.nan)
            continue
        center = float(np.median(samples) if stat == "median"
                       else np.mean(samples))
        centers.append(center)
        if error == "percentile":
            p_lo, p_hi = np.percentile(samples, percentile)
            # A mean can fall outside the percentile range; clamp so the bar
            # still spans from the center toward each percentile.
            lo_err.append(max(center - p_lo, 0.0))
            hi_err.append(max(p_hi - center, 0.0))
        else:
            spread = float(np.std(samples, ddof=1)) if samples.size > 1 else 0.0
            if error == "sem":
                spread /= np.sqrt(samples.size)
            lo_err.append(spread)
            hi_err.append(spread)
    return np.asarray(centers), np.asarray(lo_err), np.asarray(hi_err), counts


def plot_deployment_means(
    metadata_dir: str | Path | None = None,
    deployments: dict[int | str, str] | None = None,
    task: str = "calcZernikesTask",
    metric: str = "samples",
    stat: str = "median",
    error: str = "percentile",
    percentile: tuple[float, float] = (5.0, 95.0),
    include_pre: bool = False,
    day_obs_min: int | None = None,
    day_obs_max: int | None = None,
    show_counts: bool = True,
    label_rotation: float = 35.0,
    figsize: tuple[float, float] = (5, 4),
    color: str = "#2F6B8A",
    ax: Any = None,
    per_day: dict[int, dict[str, Any]] | None = None,
    series: dict[str, dict[int, dict[str, Any]]] | None = None,
    series_offset: float = 0.22,
    ylabel: str | None = None,
    legend_loc: str = "upper right",
    cache: bool = True,
    refresh: bool = False,
) -> tuple[Any, Any]:
    """Compact summary: typical runtime per deployment with error bars.

    Each deployment date defines an era running until the next deployment
    (as in `plot_deployment_histograms`), and all runtime samples in that era
    are reduced to a central value (median by default) and an error bar (the
    5th-95th percentile range by default). Deployments are categories on the
    x axis, in date order, with diagonal labels.

    Several quantities in the same units (seconds) can share the plot via
    ``series``, e.g. a task runtime and the Zernike delivery time; each is
    drawn side by side within its deployment, with its own color and marker
    and a legend.

    Parameters
    ----------
    metadata_dir : `str` or `pathlib.Path`, optional
        Directory of ``dayObs_YYYYMMDD.json`` files. Not needed if
        ``per_day`` or ``series`` is given.
    deployments : `dict`
        Maps a deployment ``dayObs`` to its label.
    task, metric : `str`, optional
        Passed to `load_task_timings` when loading a single series.
    stat : {"median", "mean"}, optional
        Central value plotted for each deployment.
    error : {"percentile", "std", "sem"}, optional
        Error bar: the ``percentile`` range of the samples (asymmetric,
        drawn from the lower to the upper percentile), the standard
        deviation of the samples, or the standard error of the mean. The
        last two are symmetric about ``stat``.
    percentile : `tuple` of `float`, optional
        Lower and upper percentiles for ``error="percentile"``. Default
        ``(5, 95)``.
    include_pre : `bool`, optional
        Add an era for the data before the first deployment.
    day_obs_min, day_obs_max : `int`, optional
        Inclusive ``YYYYMMDD`` bounds passed to `load_task_timings`. They
        are also applied to ``per_day`` / ``series`` data.
    show_counts : `bool`, optional
        Write the number of samples above each deployment's tallest error
        bar. With ``metric`` ``"mean"``/``"min"``/``"max"`` there is one
        sample per sequence number, so this is the number of visits. With
        several series the count is shown once if all series agree, else
        one per series (``a / b``) in legend order.
    label_rotation : `float`, optional
        Angle of the x tick labels in degrees.
    figsize : `tuple` of `float`, optional
        Figure size when a new figure is made.
    color : `str`, optional
        Marker and error bar color for a single series.
    ax : `matplotlib.axes.Axes`, optional
        Axes to draw on. A new figure is created if `None`.
    per_day : `dict`, optional
        Preloaded output of `load_task_timings` or `load_sidecar_values`;
        skips loading.
    series : `dict`, optional
        Maps a legend label to a ``per_day`` dict, to plot several
        quantities together. Overrides ``per_day``/``task``.
    series_offset : `float`, optional
        Horizontal spacing between series within a deployment, in units
        of the deployment spacing.
    ylabel : `str`, optional
        y axis label. Defaults to ``"Runtime [s]"`` for one series and
        ``"Time [s]"`` for several.
    legend_loc : `str`, optional
        Legend location when there are several series.
    cache, refresh : `bool`, optional
        Passed to `load_task_timings`.

    Returns
    -------
    fig : `matplotlib.figure.Figure`
    ax : `matplotlib.axes.Axes`
    """
    import matplotlib.pyplot as plt

    if not deployments:
        raise ValueError("Provide at least one deployment.")
    if stat not in ("median", "mean"):
        raise ValueError(f"Unknown stat={stat!r}.")
    if error not in ("std", "sem", "percentile"):
        raise ValueError(f"Unknown error={error!r}.")
    if series is None:
        if per_day is None:
            if metadata_dir is None:
                raise ValueError("Provide metadata_dir, per_day or series.")
            per_day = load_task_timings(
                metadata_dir,
                task=task,
                metric=metric,
                day_obs_min=day_obs_min,
                day_obs_max=day_obs_max,
                cache=cache,
                refresh=refresh,
            )
        series = {task: per_day}
        styles = [dict(color=color, marker="o")]
        multi = False
    else:
        if len(series) > len(_SERIES_STYLES):
            raise ValueError(f"At most {len(_SERIES_STYLES)} series.")
        styles = list(_SERIES_STYLES[:len(series)])
        multi = len(series) > 1

    def _in_range(pdict: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
        return {
            d: v for d, v in pdict.items()
            if (day_obs_min is None or d >= day_obs_min)
            and (day_obs_max is None or d <= day_obs_max)
        }

    results = []
    labels: list[str] = []
    for name, pdict in series.items():
        eras = _bucket_samples_by_deployment(_in_range(pdict), deployments,
                                             include_pre=include_pre)
        labels = [era["label"] for era in eras]
        results.append((name, *_era_stats(eras, stat, error, percentile)))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure

    n_eras = len(labels)
    x = np.arange(n_eras)
    offsets = (np.arange(len(results)) - (len(results) - 1) / 2) * series_offset
    for (name, centers, lo, hi, _), style, dx in zip(results, styles, offsets):
        ax.errorbar(x + dx, centers, yerr=[lo, hi], fmt=style["marker"], ms=5,
                    color=style["color"], ecolor=style["color"],
                    elinewidth=1.2, capsize=3, capthick=1.2, zorder=3,
                    label=name)

    tops = np.vstack([c + h for _, c, _, h, _ in results])
    if show_counts:
        all_counts = np.array([cnt for *_, cnt in results])
        for i in range(n_eras):
            if not np.isfinite(tops[:, i]).any():
                continue
            col = all_counts[:, i]
            text = str(col[0]) if np.all(col == col[0]) else " / ".join(map(str, col))
            ax.annotate(f"n$_{{\\mathrm{{visits}}}}$={text}",
                        (x[i], np.nanmax(tops[:, i])), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize="x-small", color="0.3")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=label_rotation, ha="right",
                       rotation_mode="anchor")
    # Wider side margins with counts so the end labels stay inside.
    pad = 0.7 if show_counts else 0.5
    ax.set_xlim(-pad, n_eras - 1 + pad)
    if np.isfinite(tops).any():
        # Leave headroom for the count labels above the tallest error bar.
        headroom = 1.15 if show_counts else 1.05
        if multi:
            headroom += 0.1  # room for the legend
        ax.set_ylim(0, np.nanmax(tops) * headroom)
    else:
        ax.set_ylim(bottom=0)
    if ylabel is None:
        ylabel = "Time [s]" if multi else "Runtime [s]"
    ax.set_ylabel(ylabel)
    if multi:
        ax.legend(loc=legend_loc, fontsize="x-small", frameon=False)
    ax.tick_params(direction="in", top=False, right=True)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="0.9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    return fig, ax


def _task_has_metrics(entry: dict[str, Any], task: str) -> bool:
    """Whether a sidecar entry has populated runtime metrics for ``task``."""
    for stat in ("mean", "min", "max"):
        try:
            if np.isfinite(float(entry.get(f"{task} {stat} runtime"))):
                return True
        except (TypeError, ValueError):
            pass
    timings = entry.get(f"{task} timings")
    if isinstance(timings, dict):
        return any(
            _parse_timing(v) is not None
            for k, v in timings.items() if k != "DISPLAY_VALUE"
        )
    return False


_VALUE_CACHE: dict[tuple, tuple[tuple, dict]] = {}


def load_sidecar_values(
    metadata_dir: str | Path,
    key: str = ZERNIKE_DELIVERY_KEY,
    require_task: str | None = "calcZernikesTask",
    image_types: tuple[str, ...] | None = None,
    day_obs_min: int | None = None,
    day_obs_max: int | None = None,
    cache: bool = True,
    refresh: bool = False,
) -> dict[int, dict[str, Any]]:
    """Load a per-visit numeric sidecar field, night by night.

    Parameters
    ----------
    metadata_dir : `str` or `pathlib.Path`
        Directory holding ``dayObs_YYYYMMDD.json`` files.
    key : `str`, optional
        Per-visit field to read. Defaults to
        ``"Zernike delivery time (shutter)"``, the time in seconds from
        shutter close until the Zernikes are delivered.
    require_task : `str`, optional
        Only keep visits that also have populated runtime metrics for this
        task (``"<task> mean/min/max runtime"`` or ``"<task> timings"``).
        Defaults to ``"calcZernikesTask"``; `None` keeps every visit.
    image_types : `tuple` of `str`, optional
        Only keep visits whose ``"Image type"`` is one of these (e.g.
        ``("science", "acq")``). `None` keeps all.
    day_obs_min, day_obs_max : `int`, optional
        Inclusive ``YYYYMMDD`` bounds; days outside are skipped.
    cache, refresh : `bool`, optional
        Use / bypass the in-memory cache, as in `load_task_timings`.

    Returns
    -------
    per_day : `dict`
        Same format as `load_task_timings`: maps ``dayObs`` to a dict with
        ``"samples"`` (one value per kept visit), ``"n_fail"`` (always 0)
        and ``"n_quanta"``. Can be passed as ``per_day`` to the plotting
        functions in this module.
    """
    metadata_dir = Path(metadata_dir)
    paths = sorted(glob.glob(str(metadata_dir / "dayObs_*.json")))
    signature = (
        len(paths),
        max((os.path.getmtime(p) for p in paths), default=0.0),
    )
    types = None if image_types is None else tuple(sorted(image_types))
    cache_key = (str(metadata_dir.resolve()), key, require_task, types,
                 day_obs_min, day_obs_max)
    if cache and not refresh and cache_key in _VALUE_CACHE:
        cached_sig, cached = _VALUE_CACHE[cache_key]
        if cached_sig == signature:
            return cached

    per_day: dict[int, dict[str, Any]] = {}
    for path in paths:
        match = _DAYOBS_RE.search(path)
        if match is None:
            continue
        day_obs = int(match.group(1))
        if day_obs_min is not None and day_obs < day_obs_min:
            continue
        if day_obs_max is not None and day_obs > day_obs_max:
            continue
        with open(path) as f:
            day_data = json.load(f)

        values: list[float] = []
        for entry in day_data.values():
            if not isinstance(entry, dict):
                continue
            if types is not None and entry.get("Image type") not in types:
                continue
            try:
                value = float(entry.get(key))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            if require_task is not None and not _task_has_metrics(entry, require_task):
                continue
            values.append(value)
        if values:
            per_day[day_obs] = {
                "samples": np.asarray(values, dtype=float),
                "n_fail": 0,
                "n_quanta": len(values),
            }

    if cache:
        _VALUE_CACHE[cache_key] = (signature, per_day)
    return per_day


def plot_zernike_delivery_progression(
    metadata_dir: str | Path | None = None,
    deployments: dict[int | str, str] | None = None,
    require_task: str | None = "calcZernikesTask",
    image_types: tuple[str, ...] | None = None,
    key: str = ZERNIKE_DELIVERY_KEY,
    day_obs_min: int | None = None,
    day_obs_max: int | None = None,
    ylim: tuple[float, float] | None = None,
    per_day: dict[int, dict[str, Any]] | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Night-to-night progression of the Zernike delivery time.

    Loads ``key`` with `load_sidecar_values` (keeping only visits where
    ``require_task`` has metrics) and draws it with
    `plot_task_timing_progression`: nightly median, a 16-84 percentile band
    and the deployment markers.

    Parameters
    ----------
    metadata_dir : `str` or `pathlib.Path`, optional
        Directory of ``dayObs_YYYYMMDD.json`` files. Not needed if
        ``per_day`` is given.
    deployments : `dict`, optional
        Maps a deployment ``dayObs`` to its label.
    require_task : `str`, optional
        Task that must have metrics for a visit to be kept. `None` keeps
        every visit.
    image_types : `tuple` of `str`, optional
        Restrict to these ``"Image type"`` values.
    key : `str`, optional
        Sidecar field to plot.
    day_obs_min, day_obs_max : `int`, optional
        Inclusive ``YYYYMMDD`` bounds.
    ylim : `tuple` of `float`, optional
        y range in seconds. Defaults to 0 up to 1.2 times the 99th percentile
        of the nightly upper band values, so a few nights with extreme
        outliers do not flatten the rest; pass ``ylim`` to override.
    per_day : `dict`, optional
        Preloaded output of `load_sidecar_values`; skips loading.
    **kwargs
        Passed to `plot_task_timing_progression` (e.g. ``stat``, ``band``,
        ``show_points``, ``figsize``, ``ax``, ``max_gap_days``).

    Returns
    -------
    fig : `matplotlib.figure.Figure`
    ax : `matplotlib.axes.Axes`
    """
    if per_day is None:
        if metadata_dir is None:
            raise ValueError("Provide either metadata_dir or per_day.")
        per_day = load_sidecar_values(
            metadata_dir, key=key, require_task=require_task,
            image_types=image_types, day_obs_min=day_obs_min,
            day_obs_max=day_obs_max,
        )
    if not per_day:
        raise ValueError(f"No {key!r} values found.")
    fig, ax = plot_task_timing_progression(
        task=require_task or key, deployments=deployments, per_day=per_day,
        **kwargs,
    )
    if ylim is None:
        upper = kwargs.get("band", (16.0, 84.0))
        q = upper[1] if upper is not None else 50.0
        nightly = [np.percentile(v["samples"], q) for v in per_day.values()]
        ylim = (0.0, 1.2 * float(np.percentile(nightly, 99)))
    ax.set_ylim(ylim)
    ax.set_ylabel("Zernike delivery time [s]")
    note = f" (visits with {require_task})" if require_task else ""
    ax.set_title(f"Shutter close to Zernike delivery{note}")
    return fig, ax


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "metadata_dir",
        nargs="?",
        default="/sdf/home/m/mfl/u/rubintv/raPerformance/sidecar_metadata",
        help="Directory of dayObs_YYYYMMDD.json files.",
    )
    parser.add_argument("--task", default="calcZernikesTask")
    parser.add_argument("--metric", default="samples", choices=["samples", "mean", "min", "max"])
    parser.add_argument("--stat", default="median", choices=["median", "mean"])
    parser.add_argument("--day-obs-min", type=int, default=None)
    parser.add_argument("--day-obs-max", type=int, default=None)
    parser.add_argument("--show-points", action="store_true")
    parser.add_argument(
        "--deployment",
        action="append",
        default=[],
        metavar="DAYOBS=LABEL",
        help="A deployment marker, e.g. 20250601='ts_wep w_2025_22'. Repeatable.",
    )
    parser.add_argument("-o", "--output", default="task_timing.pdf")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    deployments: dict[int | str, str] = {}
    for item in args.deployment:
        key, _, label = item.partition("=")
        deployments[int(key)] = label

    if deployments:
        # With deployments, draw the two-panel summary (progression +
        # per-deployment histograms).
        fig, _ = plot_task_timing_summary(
            args.metadata_dir,
            deployments=deployments,
            task=args.task,
            metric=args.metric,
            stat=args.stat,
            day_obs_min=args.day_obs_min,
            day_obs_max=args.day_obs_max,
            show_points=args.show_points,
        )
    else:
        fig, _ = plot_task_timing_progression(
            args.metadata_dir,
            task=args.task,
            deployments=None,
            metric=args.metric,
            stat=args.stat,
            day_obs_min=args.day_obs_min,
            day_obs_max=args.day_obs_max,
            show_points=args.show_points,
        )
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    _main()
