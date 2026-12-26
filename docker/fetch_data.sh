#!/bin/bash
# Download the data used by run_demo.sh (resumable).
#   docker/fetch_data.sh sample <data>   sample pieces of R0_RA0, R0_RS0, R0_RN0 (NSAVP, 0.5 GB)
#   docker/fetch_data.sh full   <data>   complete sunset1 and night sequences of Brisbane-Event-VPR (7.1 GB)
set -euo pipefail
what=${1:?sample or full}
data=${2:?target directory}
hf=https://huggingface.co/datasets
sample=$hf/theresejoseph/datasample_for_ensem_event_bench/resolve/main
full=$hf/TobiasRobotics/brisbane-event-vpr/resolve/main

get() {  # url, target
  [ -s "$2" ] && [ ! -e "$2.part" ] && return 0
  mkdir -p "$(dirname "$2")"
  touch "$2.part"
  curl -fL -C - --retry 10 --retry-delay 5 -o "$2.part" "$1"
  mv "$2.part" "$2"
}

case "$what" in
  sample)
    for s in RA0 RS0 RN0; do
      for f in applanix dvxplorer_left; do
        get "$sample/NSAVP/h5_data/R0_${s}_$f.h5" "$data/sample/NSAVP/h5_data/R0_${s}_$f.h5"
      done
    done ;;
  full)
    get "$full/dvs_vpr_2020-04-21-17-03-03.hdf5" "$data/full/sunset1.hdf5"
    get "$full/dvs_vpr_2020-04-27-18-13-29.hdf5" "$data/full/night.hdf5"
    get "$full/dvs_vpr_2020-04-21-17-03-03_hot_pixels.txt" "$data/full/sunset1_hot_pixels.txt"
    get "$full/dvs_vpr_2020-04-27-18-13-29_hot_pixels.txt" "$data/full/night_hot_pixels.txt"
    for s in sunset1 night; do
      get "$sample/Brisbane/paraquet_data/gps_processed/${s}_gps.txt" "$data/full/gps_processed/${s}_gps.txt"
    done ;;
  *) echo "usage: $0 sample|full <data>" >&2; exit 2 ;;
esac
echo "done: $data/$what"
