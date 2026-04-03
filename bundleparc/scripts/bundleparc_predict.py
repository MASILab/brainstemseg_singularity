#!/usr/bin/env python
"""
BundleParc: inference script (patched to pass bundles & nb_labels by keyword).
"""

import argparse
import logging
import nibabel as nib
import numpy as np
import os

from argparse import RawTextHelpFormatter

from scilpy.io.utils import (
    assert_inputs_exist, assert_output_dirs_exist_and_empty,
    add_overwrite_arg, add_verbose_arg)
from scilpy.image.volume_operations import resample_volume
from scilpy.ml.utils import get_device, IMPORT_ERROR_MSG
from scilpy import SCILPY_HOME

from BundleParc.predict import predict
from BundleParc.models.utils import get_model

from dipy.utils.optpkg import optional_package
torch, have_torch, _ = optional_package('torch', trip_msg=IMPORT_ERROR_MSG)

DEFAULT_CKPT = os.path.join(SCILPY_HOME, 'checkpoints', 'bundleparc.ckpt')

def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description='BundleParc inference\n' + IMPORT_ERROR_MSG,
        formatter_class=RawTextHelpFormatter)

    parser.add_argument('in_fodf', help='Input fODF NIfTI (SH order 8 preferred).')
    parser.add_argument('--out_prefix', default='', help='Output filename prefix.')
    parser.add_argument('--out_folder', default='bundleparc', help='Output directory.')
    parser.add_argument('--volume_size', type=int, default=128, help='Resampled cube size (default: 128).')
    parser.add_argument('--half_precision', action='store_true', help='Use float16 inference.')
    parser.add_argument('--nb_pts', type=int, default=20,
                        help='Number of divisions per bundle. '
                             'Default is [%(default)s].')
    parser.add_argument('--checkpoint', default=DEFAULT_CKPT, required=True,
                        help='Lightning .ckpt with weights and bundle list.')

    blob_group = parser.add_mutually_exclusive_group()
    blob_group.add_argument('--min_blob_size', type=int, default=50,
                            help='Remove blobs smaller than this (voxels).')
    blob_group.add_argument('--keep_biggest_blob', action='store_true',
                            help='Keep only the largest blob.')

    add_overwrite_arg(parser)
    add_verbose_arg(parser)
    return parser

def main():
    parser = _build_arg_parser()
    args = parser.parse_args()

    # IO checks
    assert_inputs_exist(parser, [args.in_fodf], [])
    assert_output_dirs_exist_and_empty(parser, args, args.out_folder, create_dir=True)

    # Logging
    logging.getLogger().setLevel(logging.getLevelName(args.verbose))
    is_verbose = logging.getLogger().getEffectiveLevel() < logging.WARNING

    # Device & model
    device = get_device()
    model, bundles = get_model(args.checkpoint, {'pretrained': True})
    model.to(device)

    # Load input FODF (X,Y,Z,C)
    fodf_in = nib.load(args.in_fodf)
    X, Y, Z, C = fodf_in.get_fdata(dtype=np.float32).shape

    # Expected coeffs
    n_coefs = 45   # SH=8
    if C < n_coefs:
        logging.warning('Input has fewer than 45 coeffs; accuracy may be reduced.')
    if C > n_coefs:
        logging.warning('Input has more than 45 coeffs; using first 45 only.')

    # Resample to model grid
    resampled_img = resample_volume(
        fodf_in, ref_img=None, volume_shape=[args.volume_size],
        iso_min=False, voxel_res=None, interp='lin', enforce_dimensions=False
    )

    # Call predict: pass everything by keyword (including nb_labels & bundles)
    gen = predict(
        model,
        resampled_img.get_fdata(dtype=np.float32),
        n_coefs,
        nb_labels=args.nb_pts,
        bundles=bundles,
        min_blob_size=args.min_blob_size,
        keep_biggest_blob=args.keep_biggest_blob,
        half_precision=args.half_precision,
        verbose=is_verbose,
    )

    # Save each bundle
    for y_hat_label, b_name in gen:
        y_hat_label = y_hat_label.astype(np.uint8)
        label_img = nib.Nifti1Image(
            y_hat_label, resampled_img.affine, resampled_img.header,
            dtype=y_hat_label.dtype
        )
        resampled_label = resample_volume(
            label_img, ref_img=None, volume_shape=[X, Y, Z],
            iso_min=False, voxel_res=None, interp='nn', enforce_dimensions=False
        )
        nib.save(resampled_label, os.path.join(
            args.out_folder, f'{args.out_prefix}{b_name}.nii.gz'
        ))

if __name__ == '__main__':
    main()
