 singularity run -e -c \
  -B /home-local/rudravg/projects/masi_50_work/Freesurfer_8.1_sing/input_dir:/INPUT \
  -B /home-local/rudravg/projects/masi_50_work/Freesurfer_8.1_sing/output_dir:/OUTPUT \
  -B /home-local/rudravg/projects/masi_50_work/Freesurfer_8.1_sing/tmp_dir:/tmp \
  --home /home-local/rudravg/projects/masi_50_work/Freesurfer_8.1_sing/test_dir/tmp_dir:/tmp \
  brainstemseg_v4.sif --tact_qa

