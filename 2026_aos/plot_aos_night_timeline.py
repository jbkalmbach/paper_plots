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

"""AOS FWHM, donut blur FWHM and telescope pointing through one night.

Stacked panels share a sequence-number x axis: the AOS and donut blur FWHM,
then elevation, azimuth and camera rotator angle, with an optional solid bar
along the bottom showing the filter in use (with a legend) and light
filter-colored shading behind the data panels. The per-visit values come
from ConsDB (``cdb_lsstcam.exposure`` joined to
``cdb_lsstcam.visit1_quicklook``), using the same columns as the
``ts_aos_analysis`` nightly report: ``e.altitude`` for elevation,
``e.azimuth`` and ``q.physical_rotator_angle`` for the rotation.

An optional second column on the right shows the median Zernike coefficients
over the corner wavefront sensors (Z4/Z11, Z5/Z6, Z7/Z8 and Z9/Z10) against
the same sequence numbers. These come from ``cdb_lsstcam.ccdvisit1_quicklook``
(``z4`` ... ``z11``, in microns) for the corner detectors, as in the nightly
report, and are shown by default in microns.

An optional "correction lag" panel under the rotator angle shows, for each
visit, how many visits old the AOS correction applied during it was. As in
the nightly report, the applied correction is the most recent
``lsst.sal.MTAOS.logevent_degreeOfFreedom`` event in the EFD before the
visit started, and its ``visitId`` is the visit the correction came from.

Example
-------
>>> from plot_aos_night_timeline import fetch_night_timeline, plot_night_timeline
>>> df = fetch_night_timeline(20261206)
>>> fig, axes = plot_night_timeline(df)
>>> fig.savefig("aos_night_timeline.pdf", bbox_inches="tight")
"""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from plot_aos_vs_donut_blur import (
    _OTHER_STYLE,
    BAND_STYLE,
    _band_order,
    make_consdb_client,
)

__all__ = ["fetch_night_timeline", "add_correction_lag", "plot_night_timeline"]

# Two FWHM series: distinct hue and marker so they separate in grayscale too.
AOS_STYLE = dict(color="#2F6B8A", marker="o", label="AOS FWHM")
BLUR_STYLE = dict(color="#C8613A", marker="s", label="Atmospheric Blur")
ZENITH_STYLE = dict(color="#4E9B7A", marker="^", label="PSF FWHM (zenith, 500 nm)")

SIG2FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))
PIXEL_SCALE = 0.2  # arcsec / pixel, LSSTCam
# Single-series pointing panels stay neutral.
POINTING_COLOR = "0.25"

# Corner wavefront sensor detectors, as queried by the nightly report.
CORNER_DETECTORS = (191, 192, 195, 196, 199, 200, 203, 204)
ZERNIKE_NOLL = tuple(range(4, 12))
# Pairs plotted together in the Zernike column; first is drawn like AOS_STYLE
# and second like BLUR_STYLE (hue + marker).
ZERNIKE_GROUPS = ((4, 11), (5, 6), (7, 8), (9, 10))

_NUMERIC_COLUMNS = (
    "aos_fwhm", "donut_blur_fwhm", "elevation", "azimuth", "rotation_angle",
    "airmass", "psf_sigma_median",
)


def fetch_night_timeline(
    day_obs: int,
    seq_min: int = 0,
    seq_max: int = 99999,
    img_types: tuple[str, ...] = ("science", "acq", "engtest"),
    consdb_url: str | None = None,
    token: str | None = None,
    include_zernikes: bool = True,
    zernike_detectors: tuple[int, ...] = CORNER_DETECTORS,
    include_correction_lag: bool = False,
    efd_client=None,
) -> pd.DataFrame:
    """Fetch per-visit FWHM and pointing for one night from ConsDB.

    Parameters
    ----------
    day_obs : `int`
        Observing day, ``YYYYMMDD``.
    seq_min, seq_max : `int`, optional
        Inclusive range of sequence numbers to fetch.
    img_types : `tuple` of `str`, optional
        Exposure ``img_type`` values to keep. Defaults to the same set as the
        nightly report.
    consdb_url, token : `str`, optional
        Passed to `plot_aos_vs_donut_blur.make_consdb_client`.
    include_zernikes : `bool`, optional
        Also fetch ``z4`` ... ``z11`` for ``zernike_detectors`` and add their
        per-visit median (NaN-skipping) as columns ``z4`` ... ``z11``
        (microns), plus ``n_zk_detectors``, the number of detectors with a
        Zernike estimate.
    zernike_detectors : `tuple` of `int`, optional
        Detector ids to take the median over. Defaults to the corner
        wavefront sensors.
    include_correction_lag : `bool`, optional
        Also look up the AOS correction applied during each visit in the EFD
        and add ``seq_num_corr`` and ``correction_lag`` (see
        `add_correction_lag`).
    efd_client : `lsst_efd_client.EfdClient`, optional
        EFD client for the correction lag. Defaults to
        `lsst.summit.utils.efdUtils.makeEfdClient()`.

    Returns
    -------
    df : `pandas.DataFrame`
        One row per visit, sorted by ``seq``, with columns ``day_obs``,
        ``seq``, ``visit_id``, ``band``, ``img_type``, ``obs_start``,
        ``airmass``, ``elevation``, ``azimuth``, ``rotation_angle`` (deg) and
        ``aos_fwhm``, ``donut_blur_fwhm``, ``psf_fwhm`` and
        ``fwhm_zenith_500nm`` (arcsec). ``psf_fwhm`` is the median PSF FWHM
        over the focal plane and ``fwhm_zenith_500nm`` is it corrected to
        zenith and 500 nm, as in the nightly report. Visits without FWHM
        values are kept (NaN) so the pointing panels show every visit. With
        ``include_zernikes`` the Zernike columns above are added, and with
        ``include_correction_lag`` the correction-lag columns.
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
            e.obs_start AS obs_start,
            e.airmass AS airmass,
            e.altitude AS elevation,
            e.azimuth AS azimuth,
            q.physical_rotator_angle AS rotation_angle,
            q.aos_fwhm AS aos_fwhm,
            q.donut_blur_fwhm AS donut_blur_fwhm,
            q.psf_sigma_median AS psf_sigma_median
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
    client = make_consdb_client(consdb_url, token)
    df = client.query(query).to_pandas()

    for col in _NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    band = df["band"].astype("string")
    fallback = df["physical_filter"].astype("string").str.split("_").str[0]
    df["band"] = band.fillna(fallback)
    df["psf_fwhm"] = df["psf_sigma_median"] * SIG2FWHM * PIXEL_SCALE
    df["fwhm_zenith_500nm"] = _fwhm_zenith_500nm(
        df["psf_fwhm"], df["airmass"], df["physical_filter"]
    )

    if include_zernikes:
        df = df.merge(
            _fetch_median_zernikes(client, day_obs, seq_min, seq_max,
                                   img_type_list, zernike_detectors),
            on="visit_id", how="left",
        )
    df = df.sort_values("seq").reset_index(drop=True)
    if include_correction_lag:
        df = add_correction_lag(df, efd_client=efd_client)
    return df


def add_correction_lag(
    df: pd.DataFrame,
    efd_client=None,
    lookback_hours: float = 12.0,
) -> pd.DataFrame:
    """Add the AOS correction lag for each visit, from the EFD.

    Follows the nightly report: the correction applied during a visit is the
    most recent ``lsst.sal.MTAOS.logevent_degreeOfFreedom`` event before the
    visit's ``obs_start``. Rather than one EFD query per visit, this fetches
    all events for the night in one query and matches them to the visits
    with a backward time join.

    Parameters
    ----------
    df : `pandas.DataFrame`
        Needs ``day_obs``, ``seq`` and ``obs_start`` (TAI, as stored in
        ConsDB), e.g. from `fetch_night_timeline`.
    efd_client : `lsst_efd_client.EfdClient`, optional
        Defaults to `lsst.summit.utils.efdUtils.makeEfdClient()`.
    lookback_hours : `float`, optional
        How far before the first visit to search for the correction in
        effect at the start of the night.

    Returns
    -------
    df : `pandas.DataFrame`
        A copy of ``df`` with ``seq_num_corr`` (the sequence number the
        applied correction came from) and ``correction_lag`` (``seq -
        seq_num_corr``, in visits). A correction from an earlier ``day_obs``
        gives a large lag, as in the nightly report; visits with no
        correction found are NaN.
    """
    from astropy.time import Time, TimeDelta
    from lsst.summit.utils.efdUtils import getEfdData, makeEfdClient

    if efd_client is None:
        efd_client = makeEfdClient()
    df = df.copy()
    df["seq_num_corr"] = np.nan
    df["correction_lag"] = np.nan
    valid = df["obs_start"].notna()
    if not valid.any():
        return df

    # ConsDB times are TAI; the EFD index is UTC.
    start = Time(pd.to_datetime(df.loc[valid, "obs_start"]).to_numpy(),
                 scale="tai").utc
    events = getEfdData(
        efd_client, "lsst.sal.MTAOS.logevent_degreeOfFreedom",
        columns=["visitId"],
        begin=start.min() - TimeDelta(lookback_hours * 3600, format="sec"),
        end=start.max(), warn=False,
    )
    if len(events) == 0:
        return df

    visits = pd.DataFrame({
        "row": df.index[valid],
        "time": pd.to_datetime(start.isot, utc=True),
    }).sort_values("time")
    events = (events[["visitId"]].rename_axis("time").reset_index()
              .sort_values("time"))
    events["time"] = pd.to_datetime(events["time"], utc=True)
    # "Before" the visit started, so exact matches are excluded.
    matched = pd.merge_asof(visits, events, on="time", direction="backward",
                            allow_exact_matches=False).set_index("row")

    visit_id = matched["visitId"].astype(float)
    day_obs = df.loc[matched.index, "day_obs"].astype(float)
    # visitId is either a bare sequence number or YYYYMMDD * 1e5 + seq.
    seq_corr = np.where(visit_id < 10000, visit_id, visit_id - 1e5 * day_obs)
    df.loc[matched.index, "seq_num_corr"] = seq_corr
    df["correction_lag"] = df["seq"] - df["seq_num_corr"]
    return df


def _fwhm_zenith_500nm(psf_fwhm: pd.Series, airmass: pd.Series,
                       physical_filter: pd.Series) -> np.ndarray:
    """PSF FWHM corrected to zenith and 500 nm, as in the nightly report.

    Airmass is clipped to [1, 3] as in the report. Filters unknown to
    `lsst.summit.utils.getBandpassSeeingCorrection` give NaN.
    """
    from lsst.summit.utils import (
        getAirmassSeeingCorrection,
        getBandpassSeeingCorrection,
    )

    out = np.full(len(psf_fwhm), np.nan)
    for i, (fwhm, am, filt) in enumerate(zip(psf_fwhm, np.clip(airmass, 1.0, 3.0),
                                             physical_filter)):
        if not (np.isfinite(fwhm) and np.isfinite(am)):
            continue
        try:
            out[i] = (fwhm * getAirmassSeeingCorrection(float(am))
                      * getBandpassSeeingCorrection(str(filt)))
        except ValueError:
            pass
    return out


def _fetch_median_zernikes(client, day_obs: int, seq_min: int, seq_max: int,
                           img_type_list: str,
                           detectors: tuple[int, ...]) -> pd.DataFrame:
    """Per-visit median of z4..z11 over ``detectors`` (microns)."""
    zk_cols = ",\n            ".join(f"cq.z{j} AS z{j}" for j in ZERNIKE_NOLL)
    det_list = ", ".join(str(int(d)) for d in detectors)
    query = f"""
        SELECT
            c.visit_id AS visit_id,
            c.detector AS detector,
            {zk_cols}
        FROM
            cdb_lsstcam.ccdvisit1 AS c,
            cdb_lsstcam.ccdvisit1_quicklook AS cq,
            cdb_lsstcam.exposure AS e
        WHERE
            c.ccdvisit_id = cq.ccdvisit_id
            AND c.visit_id = e.exposure_id
            AND c.detector IN ({det_list})
            AND e.img_type IN ({img_type_list})
            AND e.day_obs = {int(day_obs)}
            AND (e.seq_num BETWEEN {int(seq_min)} AND {int(seq_max)})
    """
    zk = client.query(query).to_pandas()
    cols = [f"z{j}" for j in ZERNIKE_NOLL]
    for col in cols:
        zk[col] = pd.to_numeric(zk[col], errors="coerce")
    grouped = zk.groupby("visit_id")
    out = grouped[cols].median()
    # Detectors with any Zernike estimate (rows that are all NaN don't count).
    out["n_zk_detectors"] = grouped[cols].apply(
        lambda g: int(g.notna().any(axis=1).sum())
    )
    return out.reset_index()


def _band_runs(seq: np.ndarray, bands: np.ndarray) -> list[tuple[str, float, float]]:
    """Split the night into runs of constant band.

    Each run spans from halfway after the previous band's last visit to
    halfway before the next band's first visit, so the bar is solid across
    gaps in sequence number. The ends extend half a sequence number past the
    first and last visits.

    Returns
    -------
    runs : `list` of `tuple`
        ``(band, x_start, x_end)`` for each run, in order.
    """
    runs = []
    start = seq[0] - 0.5
    for i in range(1, len(seq)):
        if bands[i] != bands[i - 1]:
            edge = 0.5 * (seq[i - 1] + seq[i])
            runs.append((bands[i - 1], start, edge))
            start = edge
    runs.append((bands[-1], start, seq[-1] + 0.5))
    return runs


def _band_color(band: str) -> str:
    return BAND_STYLE.get(band, _OTHER_STYLE)["color"]


def _shade_filters(ax: plt.Axes, runs: list[tuple[str, float, float]],
                   alpha: float) -> None:
    """Shade the background of ``ax`` with a light tint of each filter."""
    for band, x0, x1 in runs:
        ax.axvspan(x0, x1, color=_band_color(band), alpha=alpha, lw=0,
                   zorder=0)


def _draw_filter_bar(ax: plt.Axes, runs: list[tuple[str, float, float]],
                     min_label_frac: float = 0.025) -> None:
    """Draw the filter bar, labelling runs wide enough to hold a letter."""
    span = runs[-1][2] - runs[0][1]
    for band, x0, x1 in runs:
        color = _band_color(band)
        ax.axvspan(x0, x1, color=color, lw=0)
        if (x1 - x0) / span >= min_label_frac:
            # Black or white text, whichever reads on this fill.
            r, g, b = mcolors.to_rgb(color)
            light = 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.4
            ax.text(0.5 * (x0 + x1), 0.5, band, ha="center", va="center",
                    fontsize="x-small", fontweight="bold",
                    color="black" if light else "white",
                    transform=ax.get_xaxis_transform())
    ax.set_yticks([])
    ax.set_ylim(0, 1)


def _style_filter_row(ax: plt.Axes, runs: list[tuple[str, float, float]],
                      bands: np.ndarray, label: bool, legend: str | None) -> None:
    """Draw one filter bar, with optional "Filter" label and legend."""
    _draw_filter_bar(ax, runs)
    if label:
        ax.set_ylabel("Filter", rotation=0, ha="right", va="center")
    if legend is None:
        return
    order = _band_order(bands)
    handles = [Patch(facecolor=_band_color(b), label=b) for b in order]
    if legend == "left":
        # One column just left of the bar, vertically centered on it.
        ax.legend(handles=handles, loc="center right",
                  bbox_to_anchor=(-0.005, 0.5), ncols=1, fontsize="x-small",
                  frameon=False, borderaxespad=0.0, borderpad=0.0,
                  labelspacing=0.15, handlelength=0.9, handleheight=0.8,
                  handletextpad=0.3)
    elif legend == "below":
        # Centered under this axes' x label (not the figure); the pad drops
        # it below the tick and axis labels.
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, 0.0), borderaxespad=3.6,
                  ncols=len(order), fontsize="small", frameon=False,
                  handlelength=1.2, columnspacing=1.2)
    else:
        raise ValueError(f"Unknown filter_legend_loc={legend!r}.")


def _robust_ylim(values: np.ndarray, percentile: tuple[float, float],
                 pad: float = 0.25) -> tuple[float, float] | None:
    """Percentile range of ``values`` padded by ``pad`` of its width.

    Always includes zero so the sign of each coefficient is visible.
    """
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    lo, hi = np.percentile(values, percentile)
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    width = (hi - lo) or 1.0
    return lo - pad * width, hi + pad * width


def plot_night_timeline(
    df: pd.DataFrame,
    figsize: tuple[float, float] | None = None,
    fwhm_ylim: tuple[float, float] | None = None,
    markersize: float = 3.0,
    title: str | None = None,
    height_ratios: tuple[float, ...] = (2.0, 1.0, 1.0, 1.0),
    show_filter_bar: bool = True,
    filter_bar_height: float | None = None,
    show_filter_legend: bool = True,
    filter_legend_loc: str = "left",
    shade_filters: bool = True,
    shade_alpha: float = 0.12,
    show_zernikes: bool = False,
    zernike_units: str = "um",
    zernike_ylims: dict[tuple[int, int], tuple[float, float]] | None = None,
    zernike_percentile: tuple[float, float] = (1.0, 99.0),
    width_ratios: tuple[float, float] = (1.0, 1.0),
    show_fwhm_zenith: bool = True,
    show_correction_lag: bool = False,
    correction_lag_height: float = 1.0,
    max_correction_lag: int = 10,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot FWHM and pointing against sequence number for one night.

    Parameters
    ----------
    df : `pandas.DataFrame`
        Output of `fetch_night_timeline`.
    figsize : `tuple` of `float`, optional
        Figure size in inches. Defaults to a full page width (7 x 6.5 in), or
        12 in wide with the Zernike column; 7.5 in tall with the correction
        lag panel.
    show_fwhm_zenith : `bool`, optional
        Also plot ``fwhm_zenith_500nm`` (the measured PSF FWHM corrected to
        zenith and 500 nm) in the FWHM panel, when the column is present.
    fwhm_ylim : `tuple` of `float`, optional
        y range of the FWHM panel in arcsec. Defaults to zero up to just above
        the largest value.
    markersize : `float`, optional
        Marker size (points).
    title : `str`, optional
        Figure title, e.g. the ``day_obs``.
    height_ratios : `tuple` of `float`, optional
        Relative heights of the FWHM, elevation, azimuth and rotation panels.
        The Zernike panels split the same total height equally.
    show_filter_bar : `bool`, optional
        Add a solid bar along the bottom colored by the filter in use, with
        the band letter on runs wide enough to hold it. Needs a ``band``
        column.
    filter_bar_height : `float`, optional
        Height of the filter bar relative to ``height_ratios``. Defaults to
        0.55 with the left legend (tall enough to hold it) and 0.25
        otherwise.
    show_filter_legend : `bool`, optional
        Add a legend of the filters used. Only drawn when the filter bar or
        the shading is on.
    filter_legend_loc : {"left", "below"}, optional
        ``"left"`` puts a one-column legend between the "Filter" label and
        the filter bar. ``"below"`` puts a one-row legend centered under the
        x axis label. Without the filter bar the legend always goes below.
    shade_filters : `bool`, optional
        Shade the background of the data panels with a light tint of the
        filter in use.
    shade_alpha : `float`, optional
        Opacity of the background shading.
    show_zernikes : `bool`, optional
        Add a second column on the right with the median Zernikes over the
        corner wavefront sensors, in pairs Z4/Z11, Z5/Z6, Z7/Z8 and Z9/Z10.
        Needs the ``z4`` ... ``z11`` columns from `fetch_night_timeline`.
    zernike_units : {"um", "arcsec"}, optional
        ``"um"`` (default) shows the coefficients in microns; ``"arcsec"``
        shows each coefficient's (signed) contribution to the PSF FWHM, as in
        the nightly report.
    zernike_ylims : `dict`, optional
        Explicit y range per Zernike pair, keyed like ``(4, 11)``, in
        ``zernike_units``. Pairs not given use ``zernike_percentile``.
    zernike_percentile : `tuple` of `float`, optional
        Percentiles (of both coefficients in a pair) used for the automatic y
        range, padded by 25% and always including zero. Points outside the
        range are not drawn.
    width_ratios : `tuple` of `float`, optional
        Relative widths of the left and Zernike columns.
    show_correction_lag : `bool`, optional
        Add a panel under the rotator angle with the AOS correction lag (in
        visits), as in the nightly report. Needs ``correction_lag`` from
        `fetch_night_timeline` with ``include_correction_lag=True`` or
        `add_correction_lag`.
    correction_lag_height : `float`, optional
        Height of the correction lag panel relative to ``height_ratios``.
    max_correction_lag : `int`, optional
        Lags are clipped to ``[0, max_correction_lag]``; clipped points are
        drawn as open triangles at the limit.

    Returns
    -------
    fig : `matplotlib.figure.Figure`
    axes : `numpy.ndarray` of `matplotlib.axes.Axes`
        Without the Zernike column, a 1D array ``[ax_fwhm, ax_elevation,
        ax_azimuth, ax_rotation]``, then ``ax_lag`` when
        ``show_correction_lag`` is set and ``ax_filter`` when
        ``show_filter_bar`` is set. With it, a 2D array of shape
        ``(n_rows, 2)`` whose second column is ``[ax_z4_11, ax_z5_6,
        ax_z7_8, ax_z9_10]`` (plus its own filter bar), with `None` in the
        correction-lag row.
    """
    if len(df) == 0:
        raise ValueError("No visits to plot.")
    if zernike_units not in ("arcsec", "um"):
        raise ValueError(f"Unknown zernike_units={zernike_units!r}.")
    if show_zernikes:
        missing = [f"z{j}" for j in ZERNIKE_NOLL if f"z{j}" not in df]
        if missing:
            raise ValueError(f"show_zernikes needs columns {missing}; fetch "
                             "with include_zernikes=True.")
    if show_correction_lag and "correction_lag" not in df:
        raise ValueError("show_correction_lag needs a 'correction_lag' "
                         "column; fetch with include_correction_lag=True or "
                         "use add_correction_lag.")

    df = df.sort_values("seq")
    use_bands = show_filter_bar or shade_filters
    if use_bands and "band" not in df:
        raise ValueError("show_filter_bar and shade_filters need a 'band' "
                         "column.")
    if not show_filter_bar:
        # Nothing to sit beside, so the legend goes below.
        filter_legend_loc = "below"
    if filter_bar_height is None:
        left = show_filter_legend and filter_legend_loc == "left"
        filter_bar_height = 0.55 if left else 0.25
    bar = (filter_bar_height,) if show_filter_bar else ()
    data_ratios = tuple(height_ratios)
    if show_correction_lag:
        data_ratios += (correction_lag_height,)
    n_data = len(data_ratios)
    left_ratios = data_ratios + bar
    n_rows = len(left_ratios)

    if figsize is None:
        height = 7.5 if show_correction_lag else 6.5
        figsize = (12.0 if show_zernikes else 7.0, height)
    fig = plt.figure(figsize=figsize, layout="constrained")
    if show_zernikes:
        sub_left, sub_right = fig.subfigures(1, 2, width_ratios=width_ratios,
                                             wspace=0.02)
    else:
        sub_left, sub_right = fig, None
    left_axes = sub_left.subplots(
        n_rows, 1, sharex=True, gridspec_kw=dict(height_ratios=left_ratios),
    )
    ax_fwhm, ax_el, ax_az, ax_rot = left_axes[:4]
    seq = df["seq"].to_numpy()
    common = dict(ls="none", ms=markersize, mew=0)

    # FWHM panel: all quantities share arcsec units, so one y axis.
    fwhm_series = [("aos_fwhm", AOS_STYLE), ("donut_blur_fwhm", BLUR_STYLE)]
    if show_fwhm_zenith and "fwhm_zenith_500nm" in df:
        fwhm_series.append(("fwhm_zenith_500nm", ZENITH_STYLE))
    for col, style in fwhm_series:
        ax_fwhm.plot(seq, df[col].to_numpy(dtype=float), **style, **common)
    if fwhm_ylim is None:
        vals = df[[col for col, _ in fwhm_series]].to_numpy(dtype=float)
        if np.isfinite(vals).any():
            fwhm_ylim = (0.0, float(np.ceil(np.nanmax(vals) * 1.05 / 0.1) * 0.1))
    if fwhm_ylim is not None:
        ax_fwhm.set_ylim(fwhm_ylim)
    ax_fwhm.set_ylabel("FWHM\n[arcsec]")
    ax_fwhm.legend(loc="upper left", fontsize="x-small", frameon=False,
                   ncols=len(fwhm_series), markerscale=1.5, handletextpad=0.2,
                   columnspacing=1.0)

    # Pointing panels.
    for ax, col, label in (
        (ax_el, "elevation", "Elevation\n[deg]"),
        (ax_az, "azimuth", "Azimuth\n[deg]"),
        (ax_rot, "rotation_angle", "Rotator angle\n[deg]"),
    ):
        ax.plot(seq, df[col].to_numpy(dtype=float), color=POINTING_COLOR,
                marker="o", **common)
        ax.set_ylabel(label)

    if show_correction_lag:
        ax_lag = left_axes[4]
        lag = df["correction_lag"].to_numpy(dtype=float)
        clipped = lag > max_correction_lag
        ax_lag.plot(seq[~clipped], np.clip(lag[~clipped], 0, None),
                    color=POINTING_COLOR, marker="o", **common)
        if clipped.any():
            ax_lag.plot(seq[clipped], np.full(clipped.sum(), max_correction_lag),
                        ls="none", marker="^", ms=markersize + 1, mew=0.6,
                        mfc="none", mec=POINTING_COLOR)
        ax_lag.set_ylim(-0.5, max_correction_lag + 0.5)
        ax_lag.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        ax_lag.set_ylabel("Corr. lag\n[visits]")

    columns = [left_axes]
    data_axes = list(left_axes[:n_data])

    # Zernike column: equal-height panels over the same total height, sharing
    # the left column's sequence-number axis.
    if show_zernikes:
        zk_panel = float(sum(data_ratios)) / len(ZERNIKE_GROUPS)
        right_ratios = (zk_panel,) * len(ZERNIKE_GROUPS) + bar
        right_axes = sub_right.subplots(
            len(right_ratios), 1, gridspec_kw=dict(height_ratios=right_ratios),
        )
        for ax in right_axes:
            ax.sharex(ax_fwhm)
        for ax in right_axes[:-1]:
            ax.tick_params(labelbottom=False)
        if zernike_units == "arcsec":
            from lsst.ts.wep.utils import getPsfGradPerZernike

            grad = getPsfGradPerZernike(jmin=ZERNIKE_NOLL[0],
                                        jmax=ZERNIKE_NOLL[-1])
            scale = dict(zip(ZERNIKE_NOLL, grad))
            unit_label = "arcsec"
        else:
            scale = dict.fromkeys(ZERNIKE_NOLL, 1.0)
            unit_label = "µm"
        for ax, group in zip(right_axes, ZERNIKE_GROUPS):
            pair_vals = []
            for j, style in zip(group, (AOS_STYLE, BLUR_STYLE)):
                vals = df[f"z{j}"].to_numpy(dtype=float) * scale[j]
                pair_vals.append(vals)
                ax.plot(seq, vals, **{**style, "label": f"Z{j}"}, **common)
            ax.axhline(0.0, color="0.6", lw=0.6, zorder=1)
            ylim = (zernike_ylims or {}).get(tuple(group))
            if ylim is None:
                ylim = _robust_ylim(np.concatenate(pair_vals),
                                    zernike_percentile)
            if ylim is not None:
                ax.set_ylim(ylim)
            ax.set_ylabel(f"Z{group[0]} / Z{group[1]}\n[{unit_label}]")
            ax.legend(loc="upper right", fontsize="x-small", frameon=False,
                      ncols=2, markerscale=1.5, handletextpad=0.2)
        columns.append(right_axes)
        data_axes += list(right_axes[:4])

    if use_bands:
        bands = df["band"].astype(str).to_numpy()
        runs = _band_runs(seq, bands)
        if shade_filters:
            for ax in data_axes:
                _shade_filters(ax, runs, shade_alpha)
        legend = filter_legend_loc if show_filter_legend else None
        if show_filter_bar:
            for i, col_axes in enumerate(columns):
                # Label and legend only on the left bar.
                _style_filter_row(col_axes[-1], runs, bands, label=i == 0,
                                  legend=legend if i == 0 else None)
        elif legend is not None:
            # No bar: put the legend under the left column's x label.
            order = _band_order(bands)
            handles = [Patch(facecolor=_band_color(b), label=b) for b in order]
            left_axes[-1].legend(handles=handles, loc="upper center",
                                 bbox_to_anchor=(0.5, 0.0), borderaxespad=3.6,
                                 ncols=len(order), fontsize="small",
                                 frameon=False, handlelength=1.2,
                                 columnspacing=1.2)

    subfigs = [sub_left, sub_right] if show_zernikes else [sub_left]
    for sub, col_axes in zip(subfigs, columns):
        for ax in col_axes:
            ax.tick_params(direction="in", top=True, right=True)
        n_col = n_data if col_axes is left_axes else len(ZERNIKE_GROUPS)
        # Place each data panel's y label just clear of the widest tick
        # labels in its column, and line them up.
        sub.align_ylabels(list(col_axes[:n_col]))
        if show_filter_bar:
            # The filter bar has no ticks; its label sits beside the legend.
            col_axes[-1].yaxis.set_label_coords(-0.07, 0.5)
        col_axes[-1].set_xlabel("Sequence number")
    left_axes[-1].set_xlim(seq.min() - 5, seq.max() + 5)

    if title is not None:
        fig.suptitle(title, fontsize="medium")
    if show_zernikes:
        # The right column has no correction-lag row; pad it with None so the
        # filter bars stay in the last row.
        right = list(right_axes[:len(ZERNIKE_GROUPS)])
        right += [None] * (n_data - len(right)) + list(right_axes[len(right):])
        out = np.empty((len(left_axes), 2), dtype=object)
        out[:, 0] = list(left_axes)
        out[:, 1] = right
        return fig, out
    return fig, left_axes
