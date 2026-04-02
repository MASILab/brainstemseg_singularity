#!/usr/bin/env python3
"""
QA rendering of tractography (.tck files) with glass-brain overlay.

For each .tck file, renders sagittal, coronal, and axial projections of
the streamlines on top of a glass-brain outline computed from the brain mask.

Streamlines are colored with standard DEC (Directional Encoding Color):
  Red   = Left-Right      (X)
  Green = Anterior-Posterior (Y)
  Blue  = Superior-Inferior  (Z)

Empty .tck files (0 streamlines) render just the glass brain.
"""

import argparse
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.ndimage import zoom, gaussian_filter, binary_dilation


# ── Glass-brain shell (same logic as bundle_qa.py) ───────────────────

def _compute_shell(binary_data, vox_sizes, target_vox=0.5, stdev_mm=2.0,
                   dilate_passes=2):
    zoom_factors = vox_sizes / target_vox
    data_up = zoom(binary_data.astype(float), zoom_factors, order=1)
    stdev_vox = stdev_mm / target_vox
    data_smooth = gaussian_filter(data_up, sigma=stdev_vox)
    data_thres = (data_smooth >= 0.5).astype(np.uint8)
    data_dilated = binary_dilation(data_thres, iterations=dilate_passes).astype(np.uint8)
    shell = (data_dilated - data_thres).astype(np.uint8)
    return shell, zoom_factors


def compute_glass_brain(mask_path, target_vox=0.5, stdev_mm=2.0,
                        dilate_passes=2):
    img = nib.load(mask_path)
    affine = img.affine
    vox_sizes = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    binary_data = img.get_fdata() > 0
    shell, zoom_factors = _compute_shell(
        binary_data, vox_sizes, target_vox, stdev_mm, dilate_passes,
    )
    return shell, zoom_factors


# ── Projection helpers ────────────────────────────────────────────────

def _orient_projection(proj, axis):
    proj = proj.T[::-1, :]
    return proj


def project_glass_brain(shell, axis):
    proj = shell.astype(float).sum(axis=axis)
    return _orient_projection(proj, axis)


# ── Streamline loading with DEC colors ───────────────────────────────

def load_streamlines(tck_path, mask_img):
    """Load .tck, convert to voxel space, compute per-segment DEC colors
    from mm-space tangent vectors.

    Returns (vox_streamlines, dec_colors, n_streamlines) where
    dec_colors[i] has shape (N_i - 1, 3) with RGB in [0, 1].
    """
    tck_file = nib.streamlines.load(tck_path)
    streamlines_mm = tck_file.tractogram.streamlines
    n_sl = len(streamlines_mm)
    if n_sl == 0:
        return [], [], 0

    inv_affine = np.linalg.inv(mask_img.affine)
    vox_sls = []
    dec_colors = []

    for sl_mm in streamlines_mm:
        vox_sls.append(nib.affines.apply_affine(inv_affine, sl_mm))
        if len(sl_mm) >= 2:
            tangents = np.diff(sl_mm, axis=0)  # (N-1, 3)
            norms = np.linalg.norm(tangents, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            dec = np.abs(tangents / norms)  # standard DEC: |t_x|, |t_y|, |t_z|
            dec_colors.append(dec)
        else:
            dec_colors.append(np.zeros((0, 3)))

    return vox_sls, dec_colors, n_sl


def streamlines_to_segments(streamlines_vox, dec_colors, zoom_factors,
                            axis, shell_shape):
    """Project streamlines to 2D line segments with per-segment DEC colors.

    Returns (segments, colors) where segments has shape (M, 2, 2) and
    colors has shape (M, 3).
    """
    keep = [a for a in range(3) if a != axis]
    n_rows = shell_shape[keep[1]]

    seg_list = []
    col_list = []

    for sl, colors in zip(streamlines_vox, dec_colors):
        if len(sl) < 2:
            continue
        pts_up = sl * zoom_factors
        col = pts_up[:, keep[0]]
        row = (n_rows - 1) - pts_up[:, keep[1]]
        pts_2d = np.column_stack([col, row])  # (N, 2)
        # Consecutive point pairs -> (N-1, 2, 2)
        segments = np.stack([pts_2d[:-1], pts_2d[1:]], axis=1)
        seg_list.append(segments)
        col_list.append(colors)

    if not seg_list:
        return np.empty((0, 2, 2)), np.empty((0, 3))

    return np.concatenate(seg_list), np.concatenate(col_list)


# ── Main rendering ────────────────────────────────────────────────────

def render_tract_qa(mask_path, tck_path, out_png, title=None,
                    target_vox=0.5, glass_alpha=0.4,
                    tract_alpha=0.6, tract_lw=0.3,
                    precomputed_shell=None, precomputed_zoom=None,
                    precomputed_mask_img=None):
    """Render sagittal / coronal / axial views of one tract on glass brain
    with standard DEC coloring."""

    if precomputed_shell is not None and precomputed_zoom is not None:
        shell = precomputed_shell
        zoom_factors = precomputed_zoom
    else:
        shell, zoom_factors = compute_glass_brain(mask_path,
                                                  target_vox=target_vox)

    mask_img = precomputed_mask_img if precomputed_mask_img is not None \
        else nib.load(mask_path)

    streamlines_vox, dec_colors, n_sl = load_streamlines(tck_path, mask_img)

    if title is None:
        title = Path(tck_path).name.replace(".tck", "")

    view_labels = ["Sagittal", "Coronal", "Axial"]
    proj_axes = [0, 1, 2]

    fig, axs = plt.subplots(1, 3, figsize=(15, 5), facecolor="white")
    fig.suptitle(f"{title}  ({n_sl} streamlines)",
                 color="black", fontsize=16, fontweight="bold")

    for ax, proj_axis, vlabel in zip(axs, proj_axes, view_labels):
        gb_proj = project_glass_brain(shell, proj_axis)
        gb_max = gb_proj.max()
        if gb_max > 0:
            gb_proj = gb_proj / gb_max

        ax.imshow(gb_proj, cmap="gray_r", vmin=0, vmax=1,
                  alpha=glass_alpha, aspect="equal")

        if n_sl > 0:
            segs, colors = streamlines_to_segments(
                streamlines_vox, dec_colors, zoom_factors,
                proj_axis, shell.shape)
            if len(segs) > 0:
                lc = LineCollection(segs, colors=colors,
                                    alpha=tract_alpha, linewidths=tract_lw)
                lc.set_rasterized(True)
                ax.add_collection(lc)

        ax.set_title(vlabel, color="black", fontsize=11)
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_png}")


# ── Batch mode ────────────────────────────────────────────────────────

def render_all_tracts(mask_path, tract_dir, out_dir, target_vox=0.5,
                      glass_alpha=0.4, tract_alpha=0.6, tract_lw=0.3):
    """Render QA PNGs for every .tck in *tract_dir*."""
    tract_dir = Path(tract_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tcks = sorted(tract_dir.glob("*.tck"))
    if not tcks:
        print(f"WARNING: no .tck files found in {tract_dir}")
        return

    print(f"Computing glass brain from {mask_path} ...")
    shell, zoom_factors = compute_glass_brain(mask_path,
                                              target_vox=target_vox)
    mask_img = nib.load(mask_path)
    print(f"Glass brain shell shape: {shell.shape}")

    for tck in tcks:
        stem = tck.name.replace(".tck", "")
        out_png = out_dir / f"{stem}.png"
        print(f"Rendering {stem} ...")
        render_tract_qa(
            mask_path=mask_path,
            tck_path=str(tck),
            out_png=str(out_png),
            title=stem,
            target_vox=target_vox,
            glass_alpha=glass_alpha,
            tract_alpha=tract_alpha,
            tract_lw=tract_lw,
            precomputed_shell=shell,
            precomputed_zoom=zoom_factors,
            precomputed_mask_img=mask_img,
        )

    print(f"All tract QA PNGs saved to: {out_dir}")


# ── CLI ───────────────────────────────────────────────────────────────

def _build_argparser():
    p = argparse.ArgumentParser(
        description="Render sagittal/coronal/axial QA views of tracts "
                    "with glass-brain overlay (DEC coloring).",
    )
    p.add_argument("--mask", required=True,
                   help="Brain mask NIfTI (binary).")
    p.add_argument("--tck", default=None,
                   help="Single .tck file (mutually exclusive with --tract_dir).")
    p.add_argument("--out", default=None,
                   help="Output PNG path (single-tract mode).")
    p.add_argument("--tract_dir", default=None,
                   help="Directory of .tck files (batch mode).")
    p.add_argument("--out_dir", default=None,
                   help="Output directory for PNGs (batch mode).")
    p.add_argument("--title", default=None,
                   help="Title (single-tract mode; defaults to filename).")
    p.add_argument("--target_vox", type=float, default=0.5,
                   help="Glass-brain resolution in mm (default 0.5).")
    p.add_argument("--glass_alpha", type=float, default=0.4,
                   help="Glass-brain opacity (default 0.4).")
    p.add_argument("--tract_alpha", type=float, default=0.6,
                   help="Tract line opacity (default 0.6).")
    p.add_argument("--tract_lw", type=float, default=0.3,
                   help="Tract line width (default 0.3).")
    return p


def main():
    args = _build_argparser().parse_args()

    if args.tract_dir:
        if not args.out_dir:
            print("ERROR: --out_dir is required in batch mode")
            raise SystemExit(2)
        render_all_tracts(
            mask_path=args.mask,
            tract_dir=args.tract_dir,
            out_dir=args.out_dir,
            target_vox=args.target_vox,
            glass_alpha=args.glass_alpha,
            tract_alpha=args.tract_alpha,
            tract_lw=args.tract_lw,
        )
    elif args.tck:
        out = args.out or "tract_qa.png"
        render_tract_qa(
            mask_path=args.mask,
            tck_path=args.tck,
            out_png=out,
            title=args.title,
            target_vox=args.target_vox,
            glass_alpha=args.glass_alpha,
            tract_alpha=args.tract_alpha,
            tract_lw=args.tract_lw,
        )
    else:
        print("ERROR: provide either --tck (single) or --tract_dir (batch)")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
