#!/bin/bash
# Entry points of the replication (see the header of the Dockerfile).
#   run_demo.sh results   recompute the paper's tables from the authors' tracked and historical csv files (CPU)
#   run_demo.sh sample    README commands on the authors' sample set (GPU)
#   run_demo.sh full      Table I, day-night Brisbane, on the complete sunset1 -> night pair (GPU)
#   run_demo.sh full-<step>, step = prepare | recon-cpu | recon-gpu | features | evaluate | upstream
#   run_demo.sh colour    after full: the coloured frames again as step 1 of the README saves them (GPU)
#   run_demo.sh full-<step>, step = colour-recon | colour-features | colour-compare
# The upstream scripts write next to themselves, so they run in a copy of the repository under $WORK_DIR.
set -euo pipefail
APP_DIR=${APP_DIR:-/opt/ensemble_event_vpr_bench}
WORK_DIR=${WORK_DIR:-/work}
DATA_DIR=${DATA_DIR:-/data}
export HOME=$WORK_DIR/home TORCH_HOME=${TORCH_HOME:-$WORK_DIR/torch} HF_HOME=${HF_HOME:-$WORK_DIR/hf}
mode=${1:-results}

make_tree() {  # name
  tree=$WORK_DIR/$1
  if [ ! -d "$tree" ]; then
    mkdir -p "$WORK_DIR" "$HOME"
    cp -r "$APP_DIR" "$tree.tmp"
    # README, "Download Datasets", step 1: set the data path (the tracked Brisbane path is the authors' own)
    sed -i 's#/work/qvpr/data/processed/BrisbaneEvent-ensemble_bench#./datasample_for_ensem_event_bench/Brisbane#' \
      "$tree.tmp/parser_config.py"
    mkdir -p "$tree.tmp/datasample_for_ensem_event_bench/Brisbane" "$tree.tmp/datasample_for_ensem_event_bench/NSAVP"
    mv "$tree.tmp" "$tree"
  fi
  cd "$tree"
}

run_sample() {
  make_tree sample_tree
  ln -sfn "$DATA_DIR/sample/NSAVP/h5_data" datasample_for_ensem_event_bench/NSAVP/h5_data
  echo "== README step 2: single method (without --dataset_path, which vpr_methods_evaluation/parse.py rejects)"
  python testing.py --method mixvpr --dataset_type NSAVP --reconstruct_method_name e2vid --seq_len 10 \
    --ref_seq_idx 9 --qry_seq_idx 10
  echo "== README step 3: ensemble"
  python ablate_ensembles.py --dataset_name NSAVP --ref_seq R0_RA0 --qry_seq R0_RN0 --ensemble_over "recon,time" \
    --vpr_methods "mixvpr" --recon_methods "eventCount,timeSurface" --time_strs "0.1,1.0" --seq_len 10 --auto_generate
  # The Brisbane pieces of the sample set are not used here. They need load_and_save.py (step 1 of the README) before
  # testing.py: only its loader accepts a piece without a loop, like the short night piece.
  test "$(wc -l < results/ablate_ensemble_combination.csv)" -ge 2
  cat results/ablate_ensemble_combination.csv
  echo "[demo] RESULT: PASS (the pipeline runs on the sample set; these are not numbers of the paper)"
}

run_full() {  # step
  if [ "$1" = prepare ]; then
    python "$APP_DIR/docker/prepare_full.py" "$DATA_DIR/full" "$WORK_DIR/full_data"
    return
  fi
  make_tree full_tree
  ln -sfn "$WORK_DIR/full_data/paraquet_data" datasample_for_ensem_event_bench/Brisbane/paraquet_data
  case "$1" in
    recon-cpu) python "$APP_DIR/docker/full_pair.py" reconstruct eventCount eventCount_noPolarity timeSurface ;;
    recon-gpu) python "$APP_DIR/docker/full_pair.py" reconstruct e2vid ;;
    features)  python "$APP_DIR/docker/full_pair.py" features mixvpr cosplace netvlad megaloc ;;
    evaluate)  python "$APP_DIR/docker/evaluate_full.py" ;;
    colour-recon) mkdir -p datasample_for_ensem_event_bench/Brisbane_step1
      ln -sfn "$WORK_DIR/full_data/paraquet_data" datasample_for_ensem_event_bench/Brisbane_step1/paraquet_data
      FRAMES=step1 python "$APP_DIR/docker/full_pair.py" reconstruct eventCount timeSurface ;;
    colour-features)
      FRAMES=step1 python "$APP_DIR/docker/full_pair.py" features mixvpr cosplace netvlad megaloc --recons eventCount,timeSurface ;;
    colour-compare) python "$APP_DIR/docker/colour_order.py" ;;
    upstream)
      for length in 10 20 30; do
        python ablate_ensembles.py --dataset_name Brisbane --ref_seq sunset1 --qry_seq night --ensemble_over all \
          --vpr_methods "mixvpr,megaloc,cosplace,netvlad" --time_strs "0.1,0.25,0.5,1.0" --seq_len "$length" \
          --recon_methods "e2vid,eventCount,eventCount_noPolarity,timeSurface"
      done ;;
    *) echo "unknown step $1" >&2; exit 2 ;;
  esac
}

case "$mode" in
  results) python "$APP_DIR/docker/check_results.py" ;;
  sample) run_sample ;;
  full)
    for step in prepare recon-cpu recon-gpu features; do bash "$0" full-$step; done
    status=0
    bash "$0" full-evaluate || status=$?  # 1 if the criterion is not met; the authors' script still runs
    bash "$0" full-upstream
    exit $status ;;
  colour) for step in recon features compare; do bash "$0" full-colour-$step; done ;;
  full-*) run_full "${mode#full-}" ;;
  *) echo "usage: $0 results|sample|full|full-<step>|colour" >&2; exit 2 ;;
esac
