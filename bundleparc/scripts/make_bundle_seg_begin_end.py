#!/usr/bin/env python3
"""
Generate binary bundle segmentations + endpoint masks from continuous label maps.

For each subject folder under BRAINSTEM_ROOT, for each label directory:
  bundles_labels_norm
  bundles_labels_norm_cropped

Creates:
  <label_dir>_segmentations/
      <BUNDLE>_segmentation.nii.gz
      <BUNDLE>_beginning05.nii.gz
      <BUNDLE>_beginning10.nii.gz
      <BUNDLE>_end05.nii.gz
      <BUNDLE>_end10.nii.gz

Also writes a QC CSV with voxel counts + label stats.

Hole filling: uses scipy.ndimage.binary_fill_holes (fills enclosed cavities only; no dilation/closing).
Endpoints are always gated by seg0=(label>0) to avoid including background zeros.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import nibabel as nib
from scipy.ndimage import binary_fill_holes


LABEL_DIRS_DEFAULT = ("bundles_labels_norm", "bundles_labels_norm_cropped")


def save_uint8_mask(mask: np.ndarray, ref_img: nib.Nifti1Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(np.uint8)
    out = nib.Nifti1Image(mask.astype(np.uint8), ref_img.affine, hdr)
    nib.save(out, str(out_path))


def compute_label_stats(vals: np.ndarray) -> dict[str, float]:
    # vals is 1D and non-empty
    return {
        "label_min": float(np.min(vals)),
        "label_p01": float(np.percentile(vals, 1)),
        "label_p05": float(np.percentile(vals, 5)),
        "label_p10": float(np.percentile(vals, 10)),
        "label_mean": float(np.mean(vals)),
        "label_p90": float(np.percentile(vals, 90)),
        "label_p95": float(np.percentile(vals, 95)),
        "label_p99": float(np.percentile(vals, 99)),
        "label_max": float(np.max(vals)),
    }


def process_bundle_file(bundle_path: Path, out_dir: Path, fill_holes: bool, skip_existing: bool) -> dict[str, object]:
    stem = bundle_path.name
    if stem.endswith(".nii.gz"):
        stem = stem[:-7]
    elif stem.endswith(".nii"):
        stem = stem[:-4]

    out_files = {
        "seg": out_dir / f"{stem}_segmentation.nii.gz",
        "b05": out_dir / f"{stem}_beginning05.nii.gz",
        "b10": out_dir / f"{stem}_beginning10.nii.gz",
        "e05": out_dir / f"{stem}_end05.nii.gz",
        "e10": out_dir / f"{stem}_end10.nii.gz",
    }

    if skip_existing and all(p.exists() for p in out_files.values()):
        return {
            "bundle_file": bundle_path.name,
            "skipped": True,
        }

    img = nib.load(str(bundle_path))
    data = img.get_fdata(dtype=np.float32)

    if data.ndim != 3:
        raise ValueError(f"Expected 3D label map, got shape {data.shape}")

    # Base segmentation: label > 0 (eps not needed unless you find numerical junk)
    seg0 = data > 0.0

    # Fill holes only (no dilation/closing)
    seg = binary_fill_holes(seg0) if fill_holes else seg0

    # Endpoints: ALWAYS gate by seg0 so background zeros don't become "beginning"
    beg05 = seg0 & (data <= 0.05)
    beg10 = seg0 & (data <= 0.10)
    end05 = seg0 & (data >= 0.95)
    end10 = seg0 & (data >= 0.90)

    if fill_holes:
        beg05 = binary_fill_holes(beg05)
        beg10 = binary_fill_holes(beg10)
        end05 = binary_fill_holes(end05)
        end10 = binary_fill_holes(end10)

    # Write outputs
    save_uint8_mask(seg,  img, out_files["seg"])
    save_uint8_mask(beg05, img, out_files["b05"])
    save_uint8_mask(beg10, img, out_files["b10"])
    save_uint8_mask(end05, img, out_files["e05"])
    save_uint8_mask(end10, img, out_files["e10"])

    # QC stats
    seg0_n = int(seg0.sum())
    seg_n = int(seg.sum())
    filled_delta = int(seg_n - seg0_n)

    stats: dict[str, object] = {
        "bundle_file": bundle_path.name,
        "skipped": False,
        "shape_x": int(data.shape[0]),
        "shape_y": int(data.shape[1]),
        "shape_z": int(data.shape[2]),
        "seg_voxels_raw": seg0_n,
        "seg_voxels_filled": seg_n,
        "seg_holes_filled_voxels": filled_delta,
        "beg05_voxels": int(beg05.sum()),
        "beg10_voxels": int(beg10.sum()),
        "end05_voxels": int(end05.sum()),
        "end10_voxels": int(end10.sum()),
        "label_min_all": float(np.min(data)),
        "label_max_all": float(np.max(data)),
    }

    # Label distribution INSIDE seg0 (reflects the actual continuous label content, not hole-filled seg)
    vals = data[seg0]
    if vals.size > 0:
        stats.update(compute_label_stats(vals))
    else:
        # if empty, keep NaNs so CSV stays parseable
        stats.update({
            "label_min": np.nan, "label_p01": np.nan, "label_p05": np.nan, "label_p10": np.nan,
            "label_mean": np.nan, "label_p90": np.nan, "label_p95": np.nan, "label_p99": np.nan,
            "label_max": np.nan,
        })

    return stats


def iter_subject_dirs(brainstem_root: Path) -> Iterable[Path]:
    for p in sorted(brainstem_root.iterdir()):
        if p.is_dir():
            yield p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brainstem_root", type=Path, default=Path("/valiant02/masi/schillkg/BRAINSTEM"))
    ap.add_argument("--label_dirs", nargs="+", default=list(LABEL_DIRS_DEFAULT))
    ap.add_argument("--qc_csv", type=Path, default=Path("qc_bundle_masks.csv"))
    ap.add_argument("--no_fill_holes", action="store_true", help="Disable hole filling (debug)")
    ap.add_argument("--skip_existing", action="store_true",
                    help="If all 5 output files exist for a bundle, skip reprocessing it.")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    fill_holes = not args.no_fill_holes

    rows: list[dict[str, object]] = []
    n_subjects_seen = 0
    n_subjects_processed = 0

    for subj_dir in iter_subject_dirs(args.brainstem_root):
        n_subjects_seen += 1
        subj = subj_dir.name

        # Process only if at least one label dir exists
        has_any = any((subj_dir / ld).exists() for ld in args.label_dirs)
        if not has_any:
            continue

        n_subjects_processed += 1
        if args.verbose:
            print(f"[SUBJECT] {subj}")

        for ld in args.label_dirs:
            in_dir = subj_dir / ld
            if not in_dir.exists():
                continue

            out_dir = subj_dir / f"{ld}_segmentations"
            out_dir.mkdir(parents=True, exist_ok=True)

            for bundle_path in sorted(in_dir.glob("*.nii*")):
                try:
                    stats = process_bundle_file(bundle_path, out_dir, fill_holes, args.skip_existing)
                    stats["subject"] = subj
                    stats["label_dir"] = ld
                    rows.append(stats)
                except Exception as e:
                    rows.append({
                        "subject": subj,
                        "label_dir": ld,
                        "bundle_file": bundle_path.name,
                        "error": repr(e),
                    })

    # Write QC CSV
    args.qc_csv.parent.mkdir(parents=True, exist_ok=True)
    all_keys = sorted({k for r in rows for k in r.keys()})
    with args.qc_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"[OK] Subjects seen: {n_subjects_seen}")
    print(f"[OK] Subjects processed (had label dirs): {n_subjects_processed}")
    print(f"[OK] Wrote QC CSV: {args.qc_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

