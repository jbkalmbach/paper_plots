#!/usr/bin/env python
# This file is part of donut_viz.
#
# Developed for the Vera C. Rubin Observatory Telescope and Site Systems.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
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

"""Paper-quality figure of a single paired intra/extra-focal donut.

This is a standalone helper (not a PipelineTask) that loads one donut pair
from the butler and draws a compact, publication-ready figure:

    * a 2x3 image grid -- intra-focal (top row) and extra-focal (bottom row),
      with columns data stamp / danish model / residual (data - model), and
    * a Zernike bar panel below, using the same color coding as
      ``PlotDonutFitsTask``.

The donut model is generated with the *exact* logic used by
`lsst.donut.viz.plot_donut_fits_task.PlotDonutFitsTask`, so the figure matches
what the production donut-fits plot would show for the same pair. The task is
reused directly (constructed without its EFD client, which this script does not
need).

Example
-------
>>> from lsst.daf.butler import Butler
>>> from plot_donut_pair_paper import plot_donut_pair
>>> butler = Butler("/repo/main", collections=["u/me/aos_run"])
>>> fig = plot_donut_pair(butler, visit=2024110800123, detector="R00")
>>> fig.savefig("donut_pair.pdf", dpi=300, bbox_inches="tight")
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import danish
import numpy as np
import yaml
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from packaging import version as pkg_version

from lsst.ts.wep.estimation import DanishAlgorithm
from lsst.ts.wep.utils import WfAlgorithmName, getTaskInstrument

from lsst.donut.viz.plot_donut_fits_task import (
    PlotDonutFitsTask,
    PlotDonutFitsTaskConfig,
)

__all__ = ["plot_donut_pair", "build_donut_pair_modeler"]


# Dataset type names, matching PlotDonutFitsTaskConnections.
AOS_RAW_DATASET = "aggregateAOSVisitTableRaw"
INTRA_DATASET = "donutStampsIntraVisit"
EXTRA_DATASET = "donutStampsExtraVisit"


def build_donut_pair_modeler(
    donut_stamps_extra: Any,
    ai_donut_model_flux: float = 1.0e6,
    zk_ymin: float = -1.0,
    zk_ymax: float = 1.0,
) -> PlotDonutFitsTask:
    """Build a `PlotDonutFitsTask` wired up for model generation only.

    The task is created without running its ``__init__`` (which constructs an
    EFD client we do not need). Everything ``getModel`` relies on -- the ts_wep
    instrument, the danish algorithm, the mask parameters, the danish factory
    and the config -- is set up here, reproducing the setup in
    ``PlotDonutFitsTask.run``.

    Parameters
    ----------
    donut_stamps_extra : `DonutStamps`
        The extra-focal stamps for the visit. Only their metadata is used, to
        recover the spider (rotator) angle for the danish factory, exactly as
        the production task does.
    ai_donut_model_flux : `float`, optional
        Placeholder flux used when drawing aiDonut models (see
        `PlotDonutFitsTaskConfig.aiDonutModelFlux`).
    zk_ymin, zk_ymax : `float`, optional
        Zernike plot limits stored on the config and used by the Zernike panel.

    Returns
    -------
    task : `PlotDonutFitsTask`
        A task instance with ``factory``, ``instrument``, ``danish_algo`` and
        ``config`` populated, ready for ``getModel``.
    """
    task = PlotDonutFitsTask.__new__(PlotDonutFitsTask)
    task.log = logging.getLogger("plotDonutPairPaper")

    config = PlotDonutFitsTaskConfig()
    config.aiDonutModelFlux = ai_donut_model_flux
    config.zkYmin = zk_ymin
    config.zkYmax = zk_ymax
    task.config = config

    task.danish_algo = DanishAlgorithm()
    task.danish_model_keys = [
        "fit_success",
        "fwhm",
        "model_bkg",
        "model_dx",
        "model_dy",
        "model_flux",
    ]

    mask_params_fn = Path(danish.datadir) / "RubinObsc.yaml"
    with open(mask_params_fn) as f:
        task.mask_params = yaml.safe_load(f)

    task.instrument = getTaskInstrument("LSSTCam", "R00_SW0", None)

    # Build the danish factory exactly as PlotDonutFitsTask.run does.
    obsc = task.instrument.obscuration
    focal_length = task.instrument.focalLength
    r_outer = task.instrument.radius
    pixel_scale = task.instrument.pixelSize
    rtp = PlotDonutFitsTask._get_rtp(donut_stamps_extra)

    danish_version = pkg_version.parse(danish.__version__)
    if danish_version >= pkg_version.parse("1.2"):
        factory_class = danish.DonutTriangleFactory
    else:
        factory_class = danish.DonutFactory
    task.factory = factory_class(
        R_outer=r_outer,
        R_inner=r_outer * obsc,
        mask_params=task.mask_params,
        focal_length=focal_length,
        pixel_scale=pixel_scale,
        spider_angle=rtp.deg,
    )
    return task


def _select_pair(aos_raw, donut_stamps_intra, donut_stamps_extra, detector, donut_index):
    """Select one donut pair and return its catalog row and the two stamps."""
    raft = detector[:3]
    detname = f"{raft}_SW0"

    selected_rows = aos_raw["detector"] == detname
    rows = aos_raw[selected_rows]
    if len(rows) == 0:
        raise ValueError(f"No rows in {AOS_RAW_DATASET} for detector {detname!r}.")
    if donut_index < 0 or donut_index >= len(rows):
        raise IndexError(
            f"donut_index {donut_index} out of range for {detname!r} "
            f"(has {len(rows)} pairs)."
        )
    row = rows[donut_index]

    idx_intra = np.array(donut_stamps_intra.metadata.getArray("DET_NAME")) == f"{raft}_SW1"
    intra_sel = np.array(donut_stamps_intra)[idx_intra]
    intra_ids = np.array([stamp.donut_id for stamp in intra_sel])

    idx_extra = np.array(donut_stamps_extra.metadata.getArray("DET_NAME")) == f"{raft}_SW0"
    extra_sel = np.array(donut_stamps_extra)[idx_extra]
    extra_ids = np.array([stamp.donut_id for stamp in extra_sel])

    intra_match = np.where(intra_ids == row["intra_donut_id"])[0]
    extra_match = np.where(extra_ids == row["extra_donut_id"])[0]
    if len(intra_match) == 0 or len(extra_match) == 0:
        raise ValueError(
            f"Could not find stamps matching donut ids intra={row['intra_donut_id']!r}, "
            f"extra={row['extra_donut_id']!r} on {raft}."
        )

    intra_stamp = intra_sel[intra_match[0]]
    extra_stamp = extra_sel[extra_match[0]]

    # Per-donut danish metadata for the selected corner, indexed to this pair.
    raft_meta = {
        key: np.array(value)[selected_rows]
        for key, value in aos_raw.meta["estimatorInfo"].items()
        if isinstance(value, (list, tuple, np.ndarray))
    }
    danish_meta = {key: value[donut_index] for key, value in raft_meta.items()}

    return row, intra_stamp, extra_stamp, danish_meta


def _compute_pair_images(task, aos_raw, row, danish_meta, intra_stamp, extra_stamp):
    """Return (data, model) image lists ordered [extra, intra], normalized.

    This mirrors the per-donut branch of ``PlotDonutFitsTask.run``: it uses a
    precomputed model image when one is present in the metadata, otherwise
    regenerates the model with ``getModel``, then clamps negatives and
    normalizes both data and model images to unit sum (so residuals are
    meaningful and comparable).
    """
    noll_indices = aos_raw.meta["nollIndices"]

    if np.isnan(row["zk_deviation_CCS"]).any() or np.isnan(row["zk_intrinsic_CCS"]).any():
        raise ValueError("NaN values in zk_deviation_CCS/zk_intrinsic_CCS for this pair.")

    # aiDonut records only the fwhm; synthesize the remaining danish params.
    if str(danish_meta.get("algo", "")) == WfAlgorithmName.AiDonut.value:
        danish_meta = task._fillAiDonutModelMeta(danish_meta)

    necessary_keys = set(task.danish_model_keys)
    missing = necessary_keys - set(danish_meta.keys())
    if missing:
        raise ValueError(
            f"Required danish metadata missing from {AOS_RAW_DATASET}: {sorted(missing)}."
        )

    if "model_img" in danish_meta.keys():
        task.log.info("Using precomputed model images for this pair.")
        if "binning" in aos_raw.meta["estimatorInfo"].keys():
            binning = int(danish_meta["binning"])
        else:
            binning = int(extra_stamp.wep_im.image.shape[0] / danish_meta["model_img"][0].shape[0])
        task.danish_algo.binning = binning

        img_extra, _ = task.danish_algo.prepImage(
            image=extra_stamp.wep_im,
            zkStart=row["zk_intrinsic_CCS"] * 1e-6,
            instrument=task.instrument,
        )
        img_intra, _ = task.danish_algo.prepImage(
            image=intra_stamp.wep_im,
            zkStart=row["zk_intrinsic_CCS"] * 1e-6,
            instrument=task.instrument,
        )
        imgs = [img_extra, img_intra]
        model_imgs = [danish_meta["model_img"][0], danish_meta["model_img"][1]]
    else:
        task.log.info("Computing model images for this pair.")
        imgs, model_imgs = task.getModel(
            row["zk_deviation_CCS"],
            row["zk_intrinsic_CCS"],
            noll_indices,
            danish_meta,
            extra_stamp,
            intra_stamp,
        )

    for img in imgs:
        img[np.where(img < 0)] = 0

    extra_img, intra_img = imgs[0], imgs[1]
    extra_model, intra_model = model_imgs[0], model_imgs[1]

    for arr in (intra_img, intra_model, extra_img, extra_model):
        total = np.sum(arr)
        if total > 0:
            arr /= total

    # Return ordered [extra, intra] to match the plotting helper below.
    return [extra_img, intra_img], [extra_model, intra_model]


def _zernike_color_panel(ax, zk, noll_indices, used=None, zk_ymin=-1.0, zk_ymax=1.0):
    """Draw the Zernike bar panel using the donut-fits color coding.

    Reproduces the colored symmetry bands and symmetry-class markers from
    ``PlotDonutFitsTask.plotResults`` (``axs[6]``). Markers are anchored just
    above the top spine (axes fraction in y, data coords in x) so they are
    always visible regardless of the y-range.
    """
    ax.bar(noll_indices, zk, color="k")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylim(zk_ymin, zk_ymax)
    ax.set_xlim(3.5, 26.5)

    # Symmetry-class markers, placed in a header strip above the axis.
    trans = ax.get_xaxis_transform()
    ytop = 1.04
    marker_kw = dict(s=12, lw=0.5, clip_on=False, transform=trans)
    # Open circle (unfilled); c="none" draws the edge only, as in the task.
    ax.scatter([4, 11, 22], [ytop] * 3, marker="o", ec="k", c="none", **marker_kw)
    marker_kw["c"] = "k"
    ax.scatter([7, 17], [ytop] * 2, marker="$↑$", **marker_kw)
    ax.scatter([8, 16], [ytop] * 2, marker="$→$", **marker_kw)
    ax.scatter([5, 13, 23], [ytop] * 3, marker=(2, 2, 45), **marker_kw)
    ax.scatter([6, 12, 24], [ytop] * 3, marker=(2, 2, 90), **marker_kw)
    ax.scatter([9, 19], [ytop] * 2, marker=(3, 2, 60), **marker_kw)
    ax.scatter([10, 18], [ytop] * 2, marker=(3, 2, 30), **marker_kw)
    ax.scatter([14, 26], [ytop] * 2, marker=(4, 2), **marker_kw)
    ax.scatter([15, 25], [ytop] * 2, marker=(4, 2, 22.5), **marker_kw)
    ax.scatter([20], [ytop], marker=(5, 2, -18), **marker_kw)
    ax.scatter([21], [ytop], marker=(5, 2), **marker_kw)
    # ax.scatter([27], [ytop], marker=(6, 2, 15), **marker_kw)
    # ax.scatter([28], [ytop], marker=(6, 2), **marker_kw)

    # Colored symmetry bands (the "color coding" the donut-fits plots use).
    for j in [4, 11, 22]:
        ax.axvspan(j - 0.5, j + 0.5, color="red", alpha=0.2, ec="none")
    for j in [5, 12, 23]:
        ax.axvspan(j - 0.5, j + 1.5, color="orange", alpha=0.2, ec="none")
    for j in [7, 16]:
        ax.axvspan(j - 0.5, j + 1.5, color="yellow", alpha=0.2, ec="none")
    for j in [9, 18]:
        ax.axvspan(j - 0.5, j + 1.5, color="green", alpha=0.2, ec="none")
    for j in [14, 25]:
        ax.axvspan(j - 0.5, j + 1.5, color="blue", alpha=0.2, ec="none")
    ax.axvspan(19.5, 21.5, color="indigo", alpha=0.2, ec="none")
    # ax.axvspan(26.5, 28.5, color="violet", alpha=0.2, ec="none")

    # Color the right spine by whether this pair was used (if known).
    # if used is not None:
    #     ax.spines["right"].set_edgecolor("green" if used else "red")
    #     ax.spines["right"].set_linewidth(3)

    ax.set_xlabel("Noll index")
    ax.set_ylabel("Zernike coeff. (microns)")
    ax.set_xticks([n for n in noll_indices if 4 <= n <= 28])


def plot_donut_pair(
    butler: Any,
    visit: int,
    detector: str,
    donut_index: int = 0,
    collections: Any = None,
    instrument: str = "LSSTCam",
    zk_ymin: float = -1.0,
    zk_ymax: float = 1.0,
    ai_donut_model_flux: float = 1.0e6,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Draw a paper-quality figure for a single paired intra/extra donut.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        Butler to load the datasets from.
    visit : `int`
        Visit id.
    detector : `str`
        Corner raft, e.g. ``"R00"`` (``"R00_SW0"`` is also accepted; only the
        raft prefix is used).
    donut_index : `int`, optional
        Which donut pair within the corner to plot (0-based). Default 0.
    collections : optional
        Collections to query. Defaults to the butler's own collections.
    instrument : `str`, optional
        Instrument name for the butler query (default ``"LSSTCam"``).
    zk_ymin, zk_ymax : `float`, optional
        Y limits for the Zernike panel in microns.
    ai_donut_model_flux : `float`, optional
        Placeholder flux for aiDonut models (see `build_donut_pair_modeler`).
    figsize : `tuple` of `float`, optional
        Figure size in inches. Defaults to ``(7.5, 6.8)``.

    Returns
    -------
    fig : `matplotlib.figure.Figure`
        The assembled figure.
    """
    import matplotlib.pyplot as plt

    data_id = {"visit": visit, "instrument": instrument}
    kw = {} if collections is None else {"collections": collections}
    aos_raw = butler.get(AOS_RAW_DATASET, dataId=data_id, **kw)
    donut_stamps_intra = butler.get(INTRA_DATASET, dataId=data_id, **kw)
    donut_stamps_extra = butler.get(EXTRA_DATASET, dataId=data_id, **kw)

    task = build_donut_pair_modeler(
        donut_stamps_extra,
        ai_donut_model_flux=ai_donut_model_flux,
        zk_ymin=zk_ymin,
        zk_ymax=zk_ymax,
    )

    row, intra_stamp, extra_stamp, danish_meta = _select_pair(
        aos_raw, donut_stamps_intra, donut_stamps_extra, detector, donut_index
    )
    imgs, models = _compute_pair_images(task, aos_raw, row, danish_meta, intra_stamp, extra_stamp)
    extra_img, intra_img = imgs
    extra_model, intra_model = models

    # --- Color maps and scales, matching PlotDonutFitsTask.plotResults ---
    colors = [(0.0, 0.0, 1.0), (1.0, 1.0, 1.0), (1.0, 0.0, 0.0)]
    positions = [0.0, 1 / 11, 1.0]
    cmap = LinearSegmentedColormap.from_list("blue_white_red", list(zip(positions, colors)))

    vmax = np.nanquantile([intra_img, extra_img], 0.99)
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    img_kw = dict(cmap=cmap, vmin=-vmax / 10, vmax=vmax, origin="lower")
    res_vmax = vmax / 3
    res_kw = dict(cmap="bwr", vmin=-res_vmax, vmax=res_vmax, origin="lower")

    # --- Figure layout: 2x3 image grid on top, Zernike panel below ---
    fig = plt.figure(figsize=figsize or (7.5, 6.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.0, 1.0], hspace=0.32)
    # thin outer columns hold the two colorbars (image scale, residual scale)
    gs_img = gs[0].subgridspec(
        2, 5, width_ratios=[0.07, 1, 1, 1, 0.07], wspace=0.08, hspace=0.06
    )
    cax_img = fig.add_subplot(gs_img[:, 0])
    cax_res = fig.add_subplot(gs_img[:, 4])
    img_axes = [[fig.add_subplot(gs_img[r, c]) for c in (1, 2, 3)] for r in range(2)]
    ax_zk = fig.add_subplot(gs[1])

    rows_data = [
        ("Intra-focal", intra_img, intra_model, row["intra_donut_id"]),
        ("Extra-focal", extra_img, extra_model, row["extra_donut_id"]),
    ]
    im_handle = None
    res_handle = None
    for r, (label, data, model, donut_id) in enumerate(rows_data):
        ax_d, ax_m, ax_r = img_axes[r]
        im_handle = ax_d.imshow(data, **img_kw)
        ax_m.imshow(model, **img_kw)
        res_handle = ax_r.imshow(data - model, **res_kw)

        _, _, tot_res = task.computeResidualStats(data, model)
        ax_r.text(
            0.05, 0.05, f"res {tot_res:.3f}", transform=ax_r.transAxes,
            fontsize="x-small", va="bottom", ha="left",
        )
        ax_d.text(
            0.05, 0.05, f"id {str(donut_id)[-3:]}", transform=ax_d.transAxes,
            fontsize="x-small", va="bottom", ha="left",
        )
        for ax in (ax_d, ax_m, ax_r):
            ax.set_xticks([])
            ax.set_yticks([])
        ax_d.set_ylabel(label, fontsize="medium")

    img_axes[0][0].set_title("Data", fontsize="medium")
    img_axes[0][1].set_title("Model", fontsize="medium")
    img_axes[0][2].set_title("Residual", fontsize="medium")

    # Colorbars: shared data/model scale on the left, residual scale on right.
    cb_img = fig.colorbar(im_handle, cax=cax_img)
    cax_img.yaxis.set_ticks_position("left")
    cax_img.yaxis.set_label_position("left")
    cb_img.set_label("normalized flux", fontsize="small")
    cb_img.ax.tick_params(labelsize="x-small")

    cb_res = fig.colorbar(res_handle, cax=cax_res)
    cb_res.set_label("residual", fontsize="small")
    cb_res.ax.tick_params(labelsize="x-small")

    # --- Zernike panel ---
    noll_indices = np.asarray(aos_raw.meta["nollIndices"])
    if "zk_CCS" in aos_raw.colnames:
        zk = np.asarray(row["zk_CCS"])
    else:
        zk = np.asarray(row["zk_deviation_CCS"])
    used = bool(row["used"]) if "used" in aos_raw.colnames else None
    _zernike_color_panel(
        ax_zk, zk, noll_indices, used=used, zk_ymin=zk_ymin, zk_ymax=zk_ymax
    )

    fwhm = np.ravel(danish_meta.get("fwhm", [np.nan]))[0] if "fwhm" in danish_meta else np.nan
    fig.suptitle(
        f"visit {visit}  {detector[:3]}  pair {donut_index}  (fwhm {fwhm:.3f})",
        fontsize="large",
    )
    return fig


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Butler repository path or alias.")
    parser.add_argument("visit", type=int, help="Visit id.")
    parser.add_argument("detector", help="Corner raft, e.g. R00.")
    parser.add_argument("-c", "--collections", nargs="+", required=True, help="Butler collections.")
    parser.add_argument("-i", "--donut-index", type=int, default=0, help="Pair index within corner.")
    parser.add_argument("--instrument", default="LSSTCam")
    parser.add_argument("--zk-ymin", type=float, default=-1.0)
    parser.add_argument("--zk-ymax", type=float, default=1.0)
    parser.add_argument("-o", "--output", default="donut_pair.pdf", help="Output figure path.")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    from lsst.daf.butler import Butler

    butler = Butler(args.repo, collections=args.collections)
    fig = plot_donut_pair(
        butler,
        visit=args.visit,
        detector=args.detector,
        donut_index=args.donut_index,
        instrument=args.instrument,
        zk_ymin=args.zk_ymin,
        zk_ymax=args.zk_ymax,
    )
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    logging.getLogger("plotDonutPairPaper").info("Wrote %s", args.output)


if __name__ == "__main__":
    _main()
