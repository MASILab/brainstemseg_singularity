#!/usr/bin/env python3
"""
Compile per-bundle QA PNGs into a multi-page PDF report.

Layout: 8 rows x 2 columns per page.
  Column 0 (left):  Left-hemisphere bundle QA image
  Column 1 (right): Right-hemisphere bundle QA image

Each row is a different bundle type.  Bundles without a left/right
counterpart (e.g. CA, CC_*, MCP) are placed in the left column with
the right column left empty.
"""

import argparse
import os
from collections import OrderedDict
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROWS_PER_PAGE = 8


# ── Helpers ────────────────────────────────────────────────────────────

def parse_bundle_name(filename):
    """Split a QA PNG filename into (base_name, side).

    Examples:
        "AF_left.png"  -> ("AF", "left")
        "AF-left.png"  -> ("AF", "left")
        "CC_1.png"     -> ("CC_1", None)
        "MCP.png"      -> ("MCP", None)
    """
    stem = Path(filename).stem
    for sep in ["_", "-"]:
        if stem.endswith(f"{sep}left"):
            return stem[:-(len(sep) + 4)], "left"
        if stem.endswith(f"{sep}right"):
            return stem[:-(len(sep) + 5)], "right"
    return stem, None


def collect_bundle_pairs(qa_dir):
    """Scan *qa_dir* for PNGs and group them into
    OrderedDict[base_name -> {"left": path|None, "right": path|None}].
    """
    pairs = OrderedDict()
    pngs = sorted(Path(qa_dir).glob("*.png"))
    for p in pngs:
        base, side = parse_bundle_name(p.name)
        if base not in pairs:
            pairs[base] = {"left": None, "right": None}
        if side == "left":
            pairs[base]["left"] = str(p)
        elif side == "right":
            pairs[base]["right"] = str(p)
        else:
            # Solo bundle (no left/right suffix)
            pairs[base]["left"] = str(p)
    return pairs


# ── PDF compilation ────────────────────────────────────────────────────

def compile_pdf(qa_dir, pdf_path, rows_per_page=ROWS_PER_PAGE):
    """Create a multi-page PDF from QA PNGs.

    Each page has *rows_per_page* rows and 2 image columns (left / right).
    A text label for the bundle name is drawn at the left edge of each row.
    """
    pairs = collect_bundle_pairs(qa_dir)
    if not pairs:
        print(f"WARNING: no QA PNGs found in {qa_dir}")
        return

    bundle_names = list(pairs.keys())
    n_bundles = len(bundle_names)
    n_pages = (n_bundles + rows_per_page - 1) // rows_per_page

    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)

    with PdfPages(pdf_path) as pdf:
        for page_idx in range(n_pages):
            start = page_idx * rows_per_page
            end = min(start + rows_per_page, n_bundles)
            page_bundles = bundle_names[start:end]
            n_rows = len(page_bundles)

            # 3 gridspec columns: narrow label | left image | right image
            fig = plt.figure(figsize=(18, 2.8 * n_rows), facecolor="white")
            gs = fig.add_gridspec(n_rows, 3, width_ratios=[0.12, 0.44, 0.44],
                                  hspace=0.15, wspace=0.05)

            for row_idx, bname in enumerate(page_bundles):
                pair = pairs[bname]

                # ── Label column ──
                ax_label = fig.add_subplot(gs[row_idx, 0])
                ax_label.text(
                    0.5, 0.5, bname, ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    transform=ax_label.transAxes,
                )
                ax_label.axis("off")

                # ── Left column ──
                ax_left = fig.add_subplot(gs[row_idx, 1])
                left_path = pair["left"]
                if left_path and os.path.isfile(left_path):
                    img = mpimg.imread(left_path)
                    ax_left.imshow(img)
                if row_idx == 0:
                    ax_left.set_title("Left", fontsize=11, fontweight="bold")
                ax_left.axis("off")

                # ── Right column ──
                ax_right = fig.add_subplot(gs[row_idx, 2])
                right_path = pair["right"]
                if right_path and os.path.isfile(right_path):
                    img = mpimg.imread(right_path)
                    ax_right.imshow(img)
                if row_idx == 0:
                    ax_right.set_title("Right", fontsize=11, fontweight="bold")
                ax_right.axis("off")

            pdf.savefig(fig, dpi=150, bbox_inches="tight")
            plt.close(fig)

    print(f"Saved PDF: {pdf_path}")


# ── CLI ────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Compile per-bundle QA PNGs into a multi-page PDF.",
    )
    p.add_argument("--qa_dir", required=True,
                   help="Directory containing QA PNGs.")
    p.add_argument("--out_pdf", required=True,
                   help="Output PDF path.")
    p.add_argument("--rows_per_page", type=int, default=ROWS_PER_PAGE,
                   help="Bundle rows per page (default 8).")
    args = p.parse_args()
    compile_pdf(args.qa_dir, args.out_pdf, args.rows_per_page)


if __name__ == "__main__":
    main()
