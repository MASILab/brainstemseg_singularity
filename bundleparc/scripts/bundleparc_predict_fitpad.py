#!/usr/bin/env python
"""
BundleParc: inference with FIT+PAD pre-processing (preserve aspect ratio).

What this does:
- Loads a cropped fODF (X,Y,Z,C).
- Uniformly rescales it so the *largest* spatial dimension fits inside `--volume_size`.
  (This preserves aspect ratio; no axis-wise stretching.)
- Zero-pads to a cube of shape (S,S,S,C) where S = --volume_size.
- Runs BundleParc/LabelSeg prediction on the cube.
- Unpads back to the rescaled (fit) shape, then resamples predictions back to the
  *original input grid* using nearest neighbor.
- Writes one NIfTI per bundle as: <out_folder>/<out_prefix><bundle>.nii.gz

This script is intended to match your v3 training preprocessing (crop + fit+pad).
"""

import argparse
import logging
import os

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from argparse import RawTextHelpFormatter

from scilpy.io.utils import (
    assert_inputs_exist, assert_output_dirs_exist_and_empty,
    add_overwrite_arg, add_verbose_arg
)
from scilpy.image.volume_operations import resample_volume
from scilpy.ml.utils import get_device, IMPORT_ERROR_MSG
from scilpy import SCILPY_HOME

from BundleParc.predict import predict
from BundleParc.models.utils import get_model

DEFAULT_CKPT = os.path.join(SCILPY_HOME, "checkpoints", "bundleparc.ckpt")
N_COEFS = 45  # SH order 8


def compute_fit_shape(xyz, target_size: int) -> tuple[list[int], float]:
    """
    Uniformly scale xyz so that max(x,y,z) -> target_size (or just under),
    preserving aspect ratio.
    """
    x, y, z = xyz
    m = max(x, y, z)
    if m <= 0:
        raise ValueError(f"Bad spatial shape: {xyz}")

    scale = float(target_size) / float(m)

    # Use round, then clamp to [1, target_size]
    new_x = int(round(x * scale))
    new_y = int(round(y * scale))
    new_z = int(round(z * scale))

    new_x = max(1, min(target_size, new_x))
    new_y = max(1, min(target_size, new_y))
    new_z = max(1, min(target_size, new_z))

    # Ensure we never exceed target_size due to rounding oddities
    new_x = min(new_x, target_size)
    new_y = min(new_y, target_size)
    new_z = min(new_z, target_size)

    return [new_x, new_y, new_z], scale


def pad_to_cube(arr: np.ndarray, target_size: int) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """
    Center-pad a 4D array (X,Y,Z,C) to (S,S,S,C) with zeros.

    Returns:
      padded, (ox,oy,oz), (sx,sy,sz)
    where (ox,oy,oz) is the insertion offset and (sx,sy,sz) is the original spatial shape.
    """
    sx, sy, sz, c = arr.shape
    S = target_size
    if sx > S or sy > S or sz > S:
        raise ValueError(f"Cannot pad: input {sx,sy,sz} larger than target cube {S}")

    ox = (S - sx) // 2
    oy = (S - sy) // 2
    oz = (S - sz) // 2

    padded = np.zeros((S, S, S, c), dtype=arr.dtype)
    padded[ox:ox + sx, oy:oy + sy, oz:oz + sz, :] = arr
    return padded, (ox, oy, oz), (sx, sy, sz)


def unpad_from_cube(arr: np.ndarray, offset: tuple[int, int, int], shape_xyz: tuple[int, int, int]) -> np.ndarray:
    """
    Undo pad_to_cube for a 3D array (S,S,S) -> (sx,sy,sz).
    """
    ox, oy, oz = offset
    sx, sy, sz = shape_xyz
    return arr[ox:ox + sx, oy:oy + sy, oz:oz + sz]


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="BundleParc inference with fit+pad\n" + IMPORT_ERROR_MSG,
        formatter_class=RawTextHelpFormatter
    )

    parser.add_argument("in_fodf", help="Input fODF NIfTI (cropped). Shape (X,Y,Z,C).")
    parser.add_argument("--out_prefix", default="", help="Output filename prefix.")
    parser.add_argument("--out_folder", default="bundleparc", help="Output directory.")
    parser.add_argument("--volume_size", type=int, default=176,
                        help="Cube size S for fit+pad (default: 176).")
    parser.add_argument("--half_precision", action="store_true", help="Use float16 inference.")
    parser.add_argument("--nb_pts", type=int, default=10,
                        help="Number of divisions per bundle (C). Default: 10.")
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT, required=True,
                        help="Lightning .ckpt with weights and bundle list.")

    blob_group = parser.add_mutually_exclusive_group()
    blob_group.add_argument("--min_blob_size", type=int, default=50,
                            help="Remove blobs smaller than this (voxels). Default: 50.")
    blob_group.add_argument("--keep_biggest_blob", action="store_true",
                            help="Keep only the largest blob (overrides min_blob_size).")

    add_overwrite_arg(parser)  # adds -f
    add_verbose_arg(parser)
    return parser


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()

    assert_inputs_exist(parser, [args.in_fodf], [])
    assert_output_dirs_exist_and_empty(parser, args, args.out_folder, create_dir=True)

    logging.getLogger().setLevel(logging.getLevelName(args.verbose))
    verbose = logging.getLogger().getEffectiveLevel() < logging.WARNING

    device = get_device()

    model, bundles = get_model(args.checkpoint, {"pretrained": True})
    model.to(device)

    fodf_in = nib.load(args.in_fodf)
    in_shape = fodf_in.shape
    if len(in_shape) != 4:
        raise ValueError(f"Expected 4D fODF (X,Y,Z,C). Got shape={in_shape}")

    X, Y, Z, C = in_shape
    if C < N_COEFS:
        logging.warning(f"Input has fewer than {N_COEFS} coeffs (C={C}); accuracy may be reduced.")
    if C > N_COEFS:
        logging.warning(f"Input has more than {N_COEFS} coeffs (C={C}); using first {N_COEFS} only.")

    # --- FIT: uniform resample so max dim fits into S ---
    S = int(args.volume_size)
    fit_shape, scale = compute_fit_shape((X, Y, Z), S)

    if verbose:
        logging.info(f"Input shape: {(X, Y, Z)}; fit_shape={fit_shape}; scale={scale:.4f}; cube={S}")

    # Resample fODF to fit_shape (linear). Keep 4D (enforce_dimensions=False).
    fodf_fit_img = resample_volume(
        fodf_in, ref_img=None, volume_shape=fit_shape,
        iso_min=False, voxel_res=None, interp="lin", enforce_dimensions=False
    )

    fodf_fit = fodf_fit_img.get_fdata(dtype=np.float32)
    # trim to N_COEFS after resampling (avoids forcing full load pre-resample)
    if fodf_fit.shape[3] > N_COEFS:
        fodf_fit = fodf_fit[..., :N_COEFS]

    # --- PAD to cube ---
    pad_dtype = np.float16 if args.half_precision else np.float32
    fodf_fit = fodf_fit.astype(pad_dtype, copy=False)

    fodf_cube, offset, fit_xyz = pad_to_cube(fodf_fit, S)

    # blob logic: if keep_biggest_blob, don't also prune by min_blob_size
    min_blob = 0 if args.keep_biggest_blob else int(args.min_blob_size)

    # --- Predict ---
    gen = predict(
        model,
        fodf_cube,
        N_COEFS,
        nb_labels=int(args.nb_pts),
        bundles=bundles,
        min_blob_size=min_blob,
        keep_biggest_blob=bool(args.keep_biggest_blob),
        half_precision=bool(args.half_precision),
        verbose=verbose,
    )

    # --- Save each bundle ---
    for y_hat_label, b_name in gen:
        y_hat = np.asarray(y_hat_label)

        # sanitize to integer labels 0..C, store uint8
        y_hat = np.clip(y_hat, 0, int(args.nb_pts))
        y_hat = np.rint(y_hat).astype(np.uint8)

        # unpad back to fit grid
        y_fit = unpad_from_cube(y_hat, offset=offset, shape_xyz=fit_xyz)

        # put into NIfTI with the fit-grid affine
        y_fit_img = nib.Nifti1Image(y_fit, fodf_fit_img.affine)

        # resample back to ORIGINAL input grid (nearest neighbor)
        y_orig_img = resample_from_to(y_fit_img, (fodf_in.shape[:3], fodf_in.affine), order=0)

        # ensure uint8 on disk
        y_orig = np.rint(y_orig_img.get_fdata(dtype=np.float32)).astype(np.uint8)
        y_orig_img = nib.Nifti1Image(y_orig, fodf_in.affine, fodf_in.header)
        y_orig_img.set_data_dtype(np.uint8)

        out_path = os.path.join(args.out_folder, f"{args.out_prefix}{b_name}.nii.gz")
        nib.save(y_orig_img, out_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
