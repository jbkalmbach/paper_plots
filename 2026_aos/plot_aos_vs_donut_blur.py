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

"""AOS FWHM versus donut blur FWHM for a single night.

The per-visit ``aos_fwhm`` and ``donut_blur_fwhm`` values are read from the
ConsDB ``cdb_lsstcam.visit1_quicklook`` table, joined to
``cdb_lsstcam.exposure`` for the observing metadata, following the query in
``ts_aos_analysis/notebooks/nightly_report/nightly_report_ts_version.ipynb``.
That notebook joins down to the corner-wavefront ``ccdvisit1`` rows and then
averages per ``seq_num``; both columns are visit-level, so this module queries
the visit tables directly and gets the same values with one row per visit.

Example
-------
>>> from plot_aos_vs_donut_blur import fetch_aos_fwhm, plot_aos_vs_donut_blur
>>> df = fetch_aos_fwhm(20261206)
>>> fig, ax = plot_aos_vs_donut_blur(df)
>>> fig.savefig("aos_vs_donut_blur.pdf", bbox_inches="tight")
"""

from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "make_consdb_client",
    "fetch_aos_fwhm",
    "plot_aos_vs_donut_blur",
    "BAND_STYLE",
]

# URL reachable from inside the RSP / USDF Kubernetes cluster (as used by the
# nightly report notebook). Outside the cluster use the public RSP endpoint
# ``https://usdf-rsp.slac.stanford.edu/consdb`` together with a token.
DEFAULT_CONSDB_URL = "http://consdb-pq.consdb:8080/consdb"

# Rubin band colors (RTN-045) with a distinct marker per band so band identity
# does not rely on color alone (colorblind readers, grayscale print).
BAND_STYLE: dict[str, dict[str, Any]] = {
    "u": dict(color="#1600EA", marker="o"),
    "g": dict(color="#31DE1F", marker="^"),
    "r": dict(color="#B52626", marker="s"),
    "i": dict(color="#370201", marker="D"),
    "z": dict(color="#BA52FF", marker="v"),
    "y": dict(color="#61A2B3", marker="P"),
}
_OTHER_STYLE = dict(color="0.5", marker="x")


def make_consdb_client(consdb_url: str | None = None, token: str | None = None):
    """Make a ConsDB client, resolving the URL and token from the environment.

    Parameters
    ----------
    consdb_url : `str`, optional
        ConsDB URL. Defaults to ``$LSST_CONSDB_PQ_URL`` if set, otherwise the
        in-cluster URL used by the nightly report.
    token : `str`, optional
        Gafaelfawr token (``gt-...``), needed when querying through the public
        RSP endpoint. Defaults to ``$ACCESS_TOKEN`` if it is set and
        ``consdb_url`` is not the in-cluster URL.

    Returns
    -------
    client : `lsst.summit.utils.ConsDbClient`
    """
    from lsst.summit.utils import ConsDbClient

    if consdb_url is None:
        consdb_url = os.environ.get("LSST_CONSDB_PQ_URL", DEFAULT_CONSDB_URL)
    if token is None and consdb_url != DEFAULT_CONSDB_URL:
        token = os.environ.get("ACCESS_TOKEN")
    if consdb_url == DEFAULT_CONSDB_URL:
        # The in-cluster host must bypass the proxy (as in the nightly report).
        no_proxy = os.environ.get("no_proxy", "")
        if ".consdb" not in no_proxy:
            os.environ["no_proxy"] = f"{no_proxy},.consdb".lstrip(",")
    return ConsDbClient(consdb_url, token=token)


def fetch_aos_fwhm(
    day_obs: int,
    seq_min: int = 0,
    seq_max: int = 99999,
    img_types: tuple[str, ...] = ("science", "acq", "engtest"),
    consdb_url: str | None = None,
    token: str | None = None,
) -> pd.DataFrame:
    """Fetch per-visit AOS and donut blur FWHM for one night from ConsDB.

    Parameters
    ----------
    day_obs : `int`
        Observing day, ``YYYYMMDD``.
    seq_min, seq_max : `int`, optional
        Inclusive range of sequence numbers to fetch.
    img_types : `tuple` of `str`, optional
        Exposure ``img_type`` values to keep. Defaults to the same set as the
        nightly report.
    consdb_url : `str`, optional
        ConsDB URL. Defaults to ``$LSST_CONSDB_PQ_URL`` if set, otherwise the
        in-cluster URL used by the nightly report.
    token : `str`, optional
        Gafaelfawr token (``gt-...``), needed when querying through the public
        RSP endpoint. Defaults to ``$ACCESS_TOKEN`` if it is set and
        ``consdb_url`` is not the in-cluster URL.

    Returns
    -------
    df : `pandas.DataFrame`
        One row per visit with columns ``day_obs``, ``seq``, ``visit_id``,
        ``band``, ``physical_filter``, ``img_type``, ``airmass``,
        ``obs_start``, ``aos_fwhm`` and ``donut_blur_fwhm`` (arcsec). Visits
        missing either FWHM are dropped.
    """
    img_type_list = ", ".join(f"'{t}'" for t in img_types)
    query = f"""
        SELECT
            e.day_obs AS day_obs,
            e.seq_num AS seq,
            e.exposure_id AS visit_id,
            e.band AS band,
            e.physical_filter AS physical_filter,
            e.img_type AS img_type,
            e.airmass AS airmass,
            e.obs_start AS obs_start,
            q.aos_fwhm AS aos_fwhm,
            q.donut_blur_fwhm AS donut_blur_fwhm
        FROM
            cdb_lsstcam.exposure AS e,
            cdb_lsstcam.visit1_quicklook AS q
        WHERE
            e.exposure_id = q.visit_id
            AND e.img_type IN ({img_type_list})
            AND e.day_obs = {int(day_obs)}
            AND (e.seq_num BETWEEN {int(seq_min)} AND {int(seq_max)})
        ORDER BY e.seq_num
    """
    df = make_consdb_client(consdb_url, token).query(query).to_pandas()

    for col in ("aos_fwhm", "donut_blur_fwhm", "airmass"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Older rows may lack ``band``; fall back to the physical filter prefix.
    band = df["band"].astype("string")
    fallback = df["physical_filter"].astype("string").str.split("_").str[0]
    df["band"] = band.fillna(fallback)

    df = df.dropna(subset=["aos_fwhm", "donut_blur_fwhm"])
    return df.reset_index(drop=True)


def _band_order(bands: np.ndarray) -> list[str]:
    """Bands present in ``bands``, in ugrizy order then any others sorted."""
    present = set(bands)
    order = [b for b in BAND_STYLE if b in present]
    return order + sorted(present - set(BAND_STYLE))


def _nice_upper(values: np.ndarray, step: float = 0.1) -> float:
    """Round 5% above the max of ``values`` up to a multiple of ``step``."""
    return float(np.ceil(np.nanmax(values) * 1.05 / step) * step)


def plot_aos_vs_donut_blur(
    df: pd.DataFrame,
    ax: plt.Axes | tuple[plt.Axes, plt.Axes] | None = None,
    color_by: str | None = "band",
    show_hist: bool = False,
    figsize: tuple[float, float] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    one_to_one: bool = False,
    show_stats: bool = True,
    title: str | None = None,
    markersize: float = 14.0,
    marker_alpha: float = 0.5,
    cmap: str = "viridis",
    hist_bins: int | np.ndarray = 25,
    hist_density: bool = False,
) -> tuple[plt.Figure, plt.Axes | tuple[plt.Axes, plt.Axes]]:
    """Scatter the AOS FWHM against the donut blur FWHM for each visit.

    The two quantities are not expected to be equal: ``aos_fwhm`` is only the
    optical (AOS) contribution, while the delivered image quality also has
    other terms. A y = x line is therefore off by default.

    Parameters
    ----------
    df : `pandas.DataFrame`
        Output of `fetch_aos_fwhm` (needs ``aos_fwhm``, ``donut_blur_fwhm``,
        and ``band`` for ``color_by="band"`` or ``show_hist``, or ``seq`` for
        ``color_by="seq"``).
    ax : `matplotlib.axes.Axes` or `tuple` of two, optional
        Axes to draw on: one Axes, or ``(ax_scatter, ax_hist)`` when
        ``show_hist`` is set. A new figure is created if `None`.
    color_by : {"band", "seq", None}, optional
        ``"band"`` colors and marks each point by filter, ``"seq"`` colors by
        sequence number (time through the night) with a colorbar, and `None`
        draws all points in one color.
    show_hist : `bool`, optional
        Add a panel to the right with histograms of the AOS FWHM, one per
        band, sharing the y axis of the scatter.
    figsize : `tuple` of `float`, optional
        Figure size in inches when a new figure is made. Defaults to a single
        journal column (3.5 in) without the histogram and a full page width
        (7 in) with it.
    xlim, ylim : `tuple` of `float`, optional
        Axis ranges in arcsec. Each defaults to zero up to just above the
        largest value.
    one_to_one : `bool`, optional
        Draw a y = x reference line (and use equal axis ranges).
    show_stats : `bool`, optional
        Annotate the number of visits and the median of each quantity.
    title : `str`, optional
        Figure title, e.g. the ``day_obs``.
    markersize : `float`, optional
        Scatter marker area (points^2).
    marker_alpha : `float`, optional
        Scatter marker opacity.
    cmap : `str`, optional
        Colormap when ``color_by="seq"``.
    hist_bins : `int` or `numpy.ndarray`, optional
        Number of bins across ``ylim``, or explicit bin edges, shared by all
        bands.
    hist_density : `bool`, optional
        Normalize each band's histogram to unit area so bands with few visits
        stay visible. Otherwise plot counts.

    Returns
    -------
    fig : `matplotlib.figure.Figure`
    ax : `matplotlib.axes.Axes` or `tuple` of two
        The scatter Axes, or ``(ax_scatter, ax_hist)`` when ``show_hist``.
    """
    x = df["donut_blur_fwhm"].to_numpy(dtype=float)
    y = df["aos_fwhm"].to_numpy(dtype=float)
    if len(x) == 0:
        raise ValueError("No visits with both aos_fwhm and donut_blur_fwhm.")

    # Figure / axes setup.
    if ax is None:
        if figsize is None:
            figsize = (7.0, 3.3) if show_hist else (3.5, 3.3)
        if show_hist:
            fig, (ax, ax_hist) = plt.subplots(
                1, 2, figsize=figsize, sharey=True, constrained_layout=True,
                gridspec_kw=dict(width_ratios=(3, 2)),
            )
        else:
            fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
            ax_hist = None
    elif show_hist:
        ax, ax_hist = ax
        fig = ax.figure
    else:
        fig, ax_hist = ax.figure, None

    # Axis ranges.
    if one_to_one and xlim is None and ylim is None:
        hi = _nice_upper(np.concatenate([x, y]))
        xlim = ylim = (0.0, hi)
    if xlim is None:
        xlim = (0.0, _nice_upper(x))
    if ylim is None:
        ylim = (0.0, _nice_upper(y))

    if one_to_one:
        lo, hi = min(xlim[0], ylim[0]), max(xlim[1], ylim[1])
        ax.plot((lo, hi), (lo, hi), ls="--", lw=0.8, color="0.6", zorder=1,
                label="_nolegend_")

    # Scatter. Thin white edge separates overlapping points.
    common = dict(s=markersize, alpha=marker_alpha, linewidths=0.4,
                  edgecolors="white", zorder=3)
    bands = df["band"].astype(str).to_numpy() if "band" in df else None
    order = _band_order(bands) if bands is not None else []
    if color_by == "band":
        for band in order:
            sel = bands == band
            style = BAND_STYLE.get(band, _OTHER_STYLE)
            ax.scatter(x[sel], y[sel], c=style["color"], marker=style["marker"],
                       label=f"{band} ({sel.sum()})", **common)
        # With the histogram panel the band legend lives there instead.
        if len(order) > 1 and ax_hist is None:
            ax.legend(loc="upper left", fontsize="x-small", frameon=False,
                      handletextpad=0.2, borderaxespad=0.3, labelspacing=0.3)
    elif color_by == "seq":
        sc = ax.scatter(x, y, c=df["seq"].to_numpy(), cmap=cmap, **common)
        cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
        cbar.set_label("Sequence number")
        cbar.outline.set_linewidth(0.5)
    elif color_by is None:
        ax.scatter(x, y, c="#2F6B8A", **common)
    else:
        raise ValueError(f"Unknown color_by={color_by!r}.")

    if show_stats:
        text = (
            f"N = {len(x)}\n"
            f"median blur = {np.nanmedian(x):.2f}″\n"
            f"median AOS = {np.nanmedian(y):.2f}″"
        )
        ax.text(0.97, 0.97, text, transform=ax.transAxes, ha="right",
                va="top", fontsize="x-small", color="0.2")

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    if one_to_one:
        ax.set_aspect("equal")
    ax.set_xlabel("Atmospheric blur [arcsec]")
    ax.set_ylabel("AOS FWHM [arcsec]")
    ax.tick_params(direction="in", top=True, right=True)

    # Histograms of AOS FWHM per band, horizontal so they share the y axis.
    if ax_hist is not None:
        if bands is None:
            raise ValueError("show_hist needs a 'band' column.")
        if np.isscalar(hist_bins):
            hist_bins = np.linspace(ylim[0], ylim[1], int(hist_bins) + 1)
        for band in order:
            sel = bands == band
            style = BAND_STYLE.get(band, _OTHER_STYLE)
            ax_hist.hist(
                y[sel], bins=hist_bins, orientation="horizontal",
                histtype="step", lw=1.2, color=style["color"],
                density=hist_density,
                label=f"{band}: N={sel.sum()}, "
                      f"median {np.nanmedian(y[sel]):.2f}″",
            )
        ax_hist.set_xlabel("Density" if hist_density else "Visits")
        ax_hist.tick_params(direction="in", top=True, right=True,
                            labelleft=False)
        if order:
            ax_hist.legend(loc="upper right", fontsize="x-small",
                           frameon=False, handlelength=1.2,
                           labelspacing=0.3)

    if title is not None:
        fig.suptitle(title, fontsize="medium")
    return fig, (ax, ax_hist) if ax_hist is not None else ax
