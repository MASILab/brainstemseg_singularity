#!/usr/bin/env bash
set -euo pipefail

# Generate tractography from label volumes and an fODF image using MRtrix3.
#
# Assumes each label volume encodes endpoints either as:
# - discrete: integer labels (start=min nonzero label, end=max nonzero label)
# - continuous: values in [0,1] (or similar), binned into 1..NBINS
#
# Writes one .tck per label file into OUT_DIR.

die() { echo "ERROR: $*" >&2; exit 2; }
to_lower() { tr '[:upper:]' '[:lower:]' <<<"${1:-}"; }
need() { command -v "$1" >/dev/null 2>&1 || die "Missing required command: $1"; }

METHOD="ifod2"              # ifod2 | sd_stream
ENDPOINTS="simple"          # simple | periphery
DILATE=0                    # 0 | 1
STOP=0                      # 0 | 1  (OFF by default)
LABEL_MODE="auto"           # auto | continuous | discrete
NBINS=10                    # only used when continuous -> bins 1..NBINS
LABEL_THR="0.0"             # mask threshold for continuous predictions
CUTOFF="0.05"
MAXLENGTH="250"
MINLENGTH="0"
SELECT_N="2000"
KEEP_LARGEST=0              # keep largest CC of mask
SAVE_ROIS=1                 # save QC ROIs into OUT/rois
KEEP_INTERMEDIATE=1         # if 1, keep .mif intermediates in OUT/intermediate/<bundle>/
THREADS="4"                 # set --threads auto to let MRtrix decide

LABELS_DIR=""
FOD_IMG=""
OUT_DIR=""

usage() 
  cat <<EOF
Usage:
  $(basename "$0") --labels_dir DIR --fod FOD.(nii|nii.gz|mif|mif.gz) --out_dir OUT
    [--method ifod2|sd_stream]
    [--endpoints simple|periphery]
    [--dilate 0|1]
    [--stop 0|1]
    [--label_mode auto|continuous|discrete]
    [--nbins N]
    [--label_thr T]
    [--cutoff C]
    [--maxlength L]
    [--minlength L]
    [--select N]
    [--keep_largest 0|1]
    [--save_rois 0|1]
    [--keep_intermediate 0|1]
    [--threads N|auto]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --labels_dir)        LABELS_DIR="${2:-}"; shift 2;;
    --fod)               FOD_IMG="${2:-}"; shift 2;;
    --out_dir)           OUT_DIR="${2:-}"; shift 2;;

    --method)            METHOD="${2:-}"; shift 2;;
    --endpoints)         ENDPOINTS="${2:-}"; shift 2;;
    --dilate)            DILATE="${2:-}"; shift 2;;
    --stop)              STOP="${2:-}"; shift 2;;

    --label_mode)        LABEL_MODE="${2:-}"; shift 2;;
    --nbins)             NBINS="${2:-}"; shift 2;;
    --label_thr)         LABEL_THR="${2:-}"; shift 2;;

    --cutoff)            CUTOFF="${2:-}"; shift 2;;
    --maxlength)         MAXLENGTH="${2:-}"; shift 2;;
    --minlength)         MINLENGTH="${2:-}"; shift 2;;
    --select)            SELECT_N="${2:-}"; shift 2;;

    --keep_largest)      KEEP_LARGEST="${2:-}"; shift 2;;
    --save_rois)         SAVE_ROIS="${2:-}"; shift 2;;
    --keep_intermediate) KEEP_INTERMEDIATE="${2:-}"; shift 2;;
    --threads)           THREADS="${2:-}"; shift 2;;

    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1";;
  esac
done

[[ -n "$LABELS_DIR" ]] || die "--labels_dir is required"
[[ -n "$FOD_IMG" ]]    || die "--fod is required"
[[ -n "$OUT_DIR" ]]    || die "--out_dir is required"

[[ "$DILATE" == "0" || "$DILATE" == "1" ]] || die "--dilate must be 0 or 1"
[[ "$STOP"   == "0" || "$STOP"   == "1" ]] || die "--stop must be 0 or 1"

if [[ "$(to_lower "$THREADS")" == "auto" ]]; then
  THREADS=""
fi

method_lc="$(to_lower "$METHOD")"
case "$method_lc" in
  ifod2|ifod_2|ifod-2|ifod) ALGO="iFOD2" ;;
  sd_stream|sdstream|sd-stream) ALGO="SD_STREAM" ;;
  *) die "--method must be ifod2 or sd_stream (got: $METHOD)" ;;
esac

endpoints_lc="$(to_lower "$ENDPOINTS")"
case "$endpoints_lc" in
  simple|periphery) ENDPOINTS="$endpoints_lc" ;;
  *) die "--endpoints must be simple or periphery (got: $ENDPOINTS)" ;;
esac

label_mode_lc="$(to_lower "$LABEL_MODE")"
case "$label_mode_lc" in
  auto|continuous|discrete) ;;
  *) die "--label_mode must be auto|continuous|discrete (got: $LABEL_MODE)" ;;
esac

need mrconvert
need mrtransform
need mrstats
need mrcalc
need maskfilter
need tckgen

mkdir -p "$OUT_DIR" || die "Cannot create OUT_DIR='$OUT_DIR' (pick a writable location)"
[[ "$SAVE_ROIS" == "1" ]] && mkdir -p "$OUT_DIR/rois"
[[ "$KEEP_INTERMEDIATE" == "1" ]] && mkdir -p "$OUT_DIR/intermediate"

WORKDIR="$(mktemp -d)"
cleanup() { rm -rf "$WORKDIR"; }
trap cleanup EXIT

case "$FOD_IMG" in
  *.mif|*.mif.gz)
    FOD_SRC="$FOD_IMG"
    ;;
  *)
    FOD_SRC="$WORKDIR/fod.mif"
    mrconvert "$FOD_IMG" "$FOD_SRC" -force >/dev/null
    ;;
esac

shopt -s nullglob
LABEL_FILES=( "$LABELS_DIR"/*.nii.gz "$LABELS_DIR"/*.nii "$LABELS_DIR"/*.mif "$LABELS_DIR"/*.mif.gz )
[[ ${#LABEL_FILES[@]} -gt 0 ]] || die "No label files found in $LABELS_DIR"

SKIPPED_BUNDLES=()

for LABEL_PATH in "${LABEL_FILES[@]}"; do
  fname="$(basename "$LABEL_PATH")"
  base="$fname"
  base="${base%.nii.gz}"; base="${base%.nii}"; base="${base%.mif.gz}"; base="${base%.mif}"

  echo "==> Bundle: $base"

  # Run each bundle in a subshell so that failures (empty masks, mrstats errors,
  # tckgen crashes) skip this bundle instead of aborting the entire pipeline.
  if ! (
    set -euo pipefail

    TMP="$WORKDIR/$base"
    mkdir -p "$TMP"

    LABEL_IN="$TMP/label_in.mif"
    LABEL="$TMP/label_on_fodgrid.mif"

    mrconvert "$LABEL_PATH" "$LABEL_IN" -force >/dev/null

    mode="$label_mode_lc"
    maxVal="$(mrstats "$LABEL_IN" -output max)"
    if [[ "$mode" == "auto" ]]; then
      is_cont="$(awk -v m="$maxVal" 'BEGIN{print (m<=1.5)?1:0}')"
      [[ "$is_cont" == "1" ]] && mode="continuous" || mode="discrete"
    fi

    interp="nearest"
    [[ "$mode" == "continuous" ]] && interp="linear"
    mrtransform "$LABEL_IN" -template "$FOD_SRC" -interp "$interp" "$LABEL" -force >/dev/null

    SEG="$TMP/seg.mif"
    MASK="$TMP/mask.mif"

    if [[ "$mode" == "continuous" ]]; then
      mrcalc "$LABEL" "$LABEL_THR" -gt "$TMP/mask_raw.mif" -force >/dev/null
      mrcalc "$LABEL" "$NBINS" -mult -ceil "$TMP/mask_raw.mif" -mult "$SEG" -force >/dev/null
      mrcalc "$SEG" 0 -gt "$MASK" -force >/dev/null
    else
      mrcalc "$LABEL" -round "$SEG" -force >/dev/null
      mrcalc "$SEG" 0 -gt "$MASK" -force >/dev/null
    fi

    if [[ "$KEEP_LARGEST" == "1" ]]; then
      maskfilter "$MASK" connect "$TMP/mask_cc.mif" -largest -force >/dev/null
      mrcalc "$SEG" "$TMP/mask_cc.mif" -mult "$TMP/seg_cc.mif" -force >/dev/null
      mv "$TMP/mask_cc.mif" "$MASK"
      mv "$TMP/seg_cc.mif" "$SEG"
    fi

    minSeg="$(mrstats "$SEG" -mask "$MASK" -output min)"
    maxSeg="$(mrstats "$SEG" -mask "$MASK" -output max)"

    if ! awk -v a="$minSeg" -v b="$maxSeg" 'BEGIN{exit !(a>=1 && b>a)}'; then
      echo "    [WARN] $base: minSeg=$minSeg maxSeg=$maxSeg -> endpoints ill-defined; skipping."
      exit 1
    fi

    START_RAW="$TMP/start_raw.mif"
    END_RAW="$TMP/end_raw.mif"
    mrcalc "$SEG" "$minSeg" -eq "$START_RAW" -force >/dev/null
    mrcalc "$SEG" "$maxSeg" -eq "$END_RAW"   -force >/dev/null

    START="$START_RAW"
    END="$END_RAW"

    if [[ "$ENDPOINTS" == "periphery" ]]; then
      maskfilter "$MASK" erode "$TMP/mask_erode1.mif" -npass 1 -force >/dev/null
      mrcalc "$MASK" "$TMP/mask_erode1.mif" -subtract "$TMP/mask_boundary.mif" -force >/dev/null

      mrcalc "$START_RAW" "$TMP/mask_boundary.mif" -mult "$TMP/start_periph.mif" -force >/dev/null
      mrcalc "$END_RAW"   "$TMP/mask_boundary.mif" -mult "$TMP/end_periph.mif"   -force >/dev/null

      c1="$(mrstats "$TMP/start_periph.mif" -output count -ignorezero)"
      c2="$(mrstats "$TMP/end_periph.mif"   -output count -ignorezero)"
      [[ "$c1" != "0" ]] && START="$TMP/start_periph.mif"
      [[ "$c2" != "0" ]] && END="$TMP/end_periph.mif"
    fi

    if [[ "$DILATE" == "1" ]]; then
      maskfilter "$START" dilate "$TMP/start_dil1.mif" -npass 1 -force >/dev/null
      maskfilter "$END"   dilate "$TMP/end_dil1.mif"   -npass 1 -force >/dev/null
      START="$TMP/start_dil1.mif"
      END="$TMP/end_dil1.mif"
    fi

    OUT_TCK="$OUT_DIR/${base}.tck"

    TCK_ARGS=(
      "$FOD_SRC" "$OUT_TCK"
      -algorithm "$ALGO"
      -seed_image "$MASK"
      -mask "$MASK"
      -include "$START"
      -include "$END"
      -cutoff "$CUTOFF"
      -maxlength "$MAXLENGTH"
      -minlength "$MINLENGTH"
      -select "$SELECT_N"
    )
    [[ -n "$THREADS" ]] && TCK_ARGS+=( -nthreads "$THREADS" )
    [[ "$STOP" == "1" ]] && TCK_ARGS+=( -stop )

    tckgen "${TCK_ARGS[@]}" -force

    if [[ "$SAVE_ROIS" == "1" ]]; then
      mrconvert "$MASK"  "$OUT_DIR/rois/${base}__mask.nii.gz"  -force >/dev/null
      mrconvert "$START" "$OUT_DIR/rois/${base}__start.nii.gz" -force >/dev/null
      mrconvert "$END"   "$OUT_DIR/rois/${base}__end.nii.gz"   -force >/dev/null
      mrconvert "$SEG"   "$OUT_DIR/rois/${base}__seg.nii.gz"   -force >/dev/null
    fi

    if [[ "$KEEP_INTERMEDIATE" == "1" ]]; then
      BINT="$OUT_DIR/intermediate/$base"
      mkdir -p "$BINT"
      cp -f "$LABEL_IN" "$BINT/" 2>/dev/null || true
      cp -f "$LABEL"    "$BINT/" 2>/dev/null || true
      cp -f "$SEG"      "$BINT/" 2>/dev/null || true
      cp -f "$MASK"     "$BINT/" 2>/dev/null || true
      cp -f "$START"    "$BINT/" 2>/dev/null || true
      cp -f "$END"      "$BINT/" 2>/dev/null || true
    fi
  ); then
    echo "    [SKIP] $base: failed during processing (see warnings above)."
    SKIPPED_BUNDLES+=("$base")
  fi
done

echo "Done."
echo "  TCKs:  $OUT_DIR/*.tck"
echo "  ROIs:  $OUT_DIR/rois/ (if enabled)"
echo "  INT:   $OUT_DIR/intermediate/ (if enabled)"

if [[ ${#SKIPPED_BUNDLES[@]} -gt 0 ]]; then
  echo ""
  echo "  [WARN] Skipped ${#SKIPPED_BUNDLES[@]} bundle(s) due to errors:"
  for sb in "${SKIPPED_BUNDLES[@]}"; do
    echo "    - $sb"
  done
fi

