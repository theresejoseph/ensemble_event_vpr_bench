---
venue: RAL
year: 2026
repo: theresejoseph__ensemble_event_vpr_bench
url: https://github.com/theresejoseph/ensemble_event_vpr_bench
commit: ef4fbe6
paper: "Ensemble-Based Event Camera Place Recognition Under Varying Illumination"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/fetch_data.sh, docker/check_results.py, docker/prepare_full.py, docker/full_pair.py, docker/evaluate_full.py, docker/colour_order.py
base_image: "python:3.10-slim-bookworm"
gpu_required: "yes"
data: "downloaded: complete sunset1 and night sequences of Brisbane-Event-VPR (hdf5, 7.1 GB), NSAVP pieces of the authors' sample set (0.5 GB), weights of CosPlace, MegaLoc and NetVLAD (1.7 GB)"
demo: "Table I, day-night Brisbane: 64 ensemble members on the complete sunset1 -> night pair, own recall script and the authors' ablate_ensembles.py; also the authors' csv files against the paper"
run_command: "docker build -t eventvpr:demo . && docker/fetch_data.sh full <data> && docker run --rm --init --gpus all --shm-size=1g --user $(id -u):$(id -g) -v <data>:/data -v <work>:/work eventvpr:demo docker/run_demo.sh full"
result: partial
result_detail: "sunset1 -> night, AR@1: combined 65.66 (paper 66.39), temporal 38.19 (37.41), reconstruction 41.89 (42.06), extractor 44.73 (44.16); gain 71.9 % (paper 77.48 %). Own criterion FAIL: single methods differ by 2.18 points on average but up to 19.7 (limit 10). One of the paper's ten pairs was run"
fixes: "PyTorch 2.5.1 cu118 for a Pascal GPU; huggingface_hub and safetensors added for MegaLoc; Brisbane path set in a copy of parser_config.py; hdf5 to memory-mapped columns (upstream loader needs over 30 GB of RAM); testing.py --dataset_path left out (argparse error, confirmed by a run)"
image_size: 7.0 GB
build_minutes: 9
work_minutes: 282
date: "2026-12-25"
---

## Summary

The method averages sequence-matched similarity matrices of several event-to-frame reconstructions, VPR networks and
time resolutions. The headline "up to 77 %" is one reference-query pair, sunset1 -> night of Brisbane-Event-VPR
(66.39 / 37.41 in Table I). That complete pair was run with the authors' reconstruction code and released weights.
Table I is reproduced within 0.8 points and the relative gain is 71.9 %. The criterion written before the first run
is nevertheless **not met**: 2 of 96 single-method values are more than 10 points away from the authors' csv.
The other nine pairs were not run, so the result is `partial`. No network was trained.
A later test shows the cause: with the frames saved as step 1 of the README does, all 96 values are within 2.1 points and the gain
is 77.3 % (see "The colour order of the frames").

## Repository

`load_and_save.py` makes frames, `testing.py` evaluates one method, `ablate_ensembles.py` fuses, `evaluate.ipynb` makes
the tables. The per-ensemble results behind Table I (`hpc/ablate_ensemble_combination_additionalResults.csv`) were
removed from the tree in January 2026 but are in the git history (commit 605d820); the notebook still reads that path.

## Steps

1. **Criterion, before any run on data:** C0 frame counts equal to the authors'; C1 single methods at 1.0 s and 0.5 s,
   lengths 10/20/30, mean absolute difference <= 3 points and none above 10; C2 the four AR@1 of Table I within 5 points
   and the gain between 60 and 95 %; C3 combined better than the mean member. It was not changed. It was written after
   reading the paper and some of the csv files.
2. **Authors' files** (`docker/run_demo.sh results`): all 48 checked numbers are recomputed: Table I (16), Table II (6),
   the single-method means of Section V-D and the notebook (16), and the bars "Best Individual Member" of Fig. 3 (10).
3. **Pair:** sunset1 -> night is the only day-night Brisbane pair, and night is the smallest file.
4. **Data check:** 536,715,651 and 372,078,651 events, that is 5368 and 3721 bins of 100,000, as in the authors' csv.
   Frame counts at 1.0, 0.5, 0.25 and 0.1 s are the authors' too (639/595 at 1.0 s).
5. **Reconstruction** of all frames with the authors' `load_save_data()`; only the event loader is replaced (memory maps).
6. **Descriptors** with the authors' model wrappers, batch 8. At 0.25 s and 0.1 s only the frames that
   `ablate_ensembles.py` keeps (one per second) were described; the other entries are zero and never read.
   The classical CosPlace members were computed on the CPU, all others on the GPU.
7. **Evaluation:** own ground truth, sequence matching and recall (`docker/evaluate_full.py`), then the authors'
   `ablate_ensembles.py` with 64 members on the same matrices.
8. **README commands on the sample set.** Steps 2 and 3 run for NSAVP. Problems found:
   - `testing.py --dataset_path`, as in the README, ends with `error: unrecognized arguments: --dataset_path` (exit code 2,
     run on 2026-12-26): `vpr_methods_evaluation/parse.py` parses the same command line and does not define it. The option
     was left out; the path of `parser_config.py` is then used.
   - The Brisbane night piece stops `testing.py` if it has to make the frames itself: `TypeError: unsupported operand
     type(s) for +: 'NoneType' and 'int'` (`datasets/brisbane_events.py:395`, no loop in the short piece). In the order
     of the README there is no error: `load_and_save.py` (step 1) uses the whole piece if it finds no loop, and
     `testing.py` then finds the frames. The demo uses only the NSAVP pieces.
   - If the NetVLAD download fails (HTTP 429 here), an empty file stays and the next run tries to load it.

## Result

AR@1 in percent, mean of sequence lengths 10, 20, 30, at 1 Hz (595 queries, 639 references):

| Ensemble | Paper, Table I | Ours |
| --- | --- | --- |
| Temporal windows (baseline) | 37.41 | 38.19 |
| Reconstruction | 42.06 | 41.89 |
| Feature extractor | 44.16 | 44.73 |
| Combined, 64 members | 66.39 | 65.66 |
| Gain, combined over temporal | 77.48 % | 71.9 % |

Combined ensemble per length:

| Length | Authors' csv | Own script | Authors' script on our matrices | Our mean member | Our best member |
| --- | --- | --- | --- | --- | --- |
| 10 | 51.76 | 49.75 | 49.75 | 11.76 | 26.22 |
| 20 | 72.77 | 72.44 | 72.44 | 26.36 | 58.32 |
| 30 | 74.62 | 74.79 | 74.79 | 36.18 | 68.57 |

```
C1 values: mean abs 2.18 points, max abs 19.66 points
  C0 frame counts: ok
  C1 single methods: NOT met
  C2 Table I: ok
  C3 above the mean member: ok
[demo] RESULT: FAIL
```

**Where the single methods differ** (64 members x 3 lengths at 1 Hz, against the authors' member values):

| Reconstruction | Channels | Mean abs. difference | Largest |
| --- | --- | --- | --- |
| eventCount_noPolarity | one | 0.16 | 0.7 |
| e2vid | one | 0.69 | 2.9 |
| timeSurface | two colours | 4.05 | 18.7 |
| eventCount | two colours | 4.21 | 19.7 |

Only the coloured frames differ. The cause is the colour order of the saved frames, see the next section.

## The colour order of the frames (test of 2026-12-26)

`eventCount` and `timeSurface` make RGB arrays with an empty blue channel. The repository has two functions that save them:

- `load_save_data()`, called by `testing.py` and used for the results above, converts RGB to BGR before `cv2.imwrite`: the
  files are red and green. The conversion was added on 2026-01-15 (commit 796b59f); the versions of July to December 2025 save
  without it.
- `process_and_save_sequence()`, called by `python load_and_save.py` (step 1 of the README), does not convert: the files are blue
  and green, as in Section III-B, Fig. 2 and the animations of the README.

The rule was written before the first frame of the test was made (but after reading the paper, the git history and the README):
"explained" if the 32 coloured members x 3 lengths at 1 Hz, made with the frames of step 1, are within 1.0 point on average and
3.0 points at most of the authors' member values. **Result: explained.**

| Frames saved by | Coloured members, mean abs. / largest difference | All single methods of C1 | Combined AR@1 | Gain |
| --- | --- | --- | --- | --- |
| `load_save_data()` | 4.12 / 19.66 | 2.16 / 19.66 | 65.60 | 72.0 % |
| `process_and_save_sequence()` | 0.15 / 0.67 | 0.20 / 2.02 | 66.22 | 77.3 % |
| Paper | | | 66.39 | 77.48 % |

With the frames of step 1 the other rows of Table I are 37.35 (paper 37.41), 42.07 (42.06) and 44.01 (44.16), and the combined
ensemble gives 51.60, 72.61 and 74.45 at lengths 10, 20 and 30 (authors' csv 51.76, 72.77 and 74.62). So the published numbers belong to
frames saved without the conversion. This is information: the criterion was set for the run above, and its result stays FAIL.

The first run of `docker/colour_order.py` stopped at a check of our own, which wanted the same positions in the file names of both
functions. At 0.1 s they differ for sunset1: four bins have no events, and `process_sequence()` removes these bins but not their
positions, so the later positions are up to four bins (6.6 m) off. `process_sequence_by_name()` removes both. The check now prints
the shift. It has no influence on the test, which takes the positions of the 1.0 s frames. For the 48 single members at 0.1 s
(1 Hz, three lengths) it changes the recall by -0.29 points on average and 1.68 at most.

## How to reproduce

```
git clone -b osrr-docker https://github.com/OpenSourceRoboticsRepos/theresejoseph__ensemble_event_vpr_bench.git
cd theresejoseph__ensemble_event_vpr_bench
docker build -t eventvpr:demo .
docker run --rm eventvpr:demo          # authors' csv files, CPU
docker/fetch_data.sh full <data>                                           # 7.1 GB; "sample" for the NSAVP pieces
mkdir -p <work>
docker run --rm --init --gpus all --shm-size=1g --user "$(id -u):$(id -g)" -v <data>:/data -v <work>:/work \
  eventvpr:demo docker/run_demo.sh full
# then, with the same options: docker/run_demo.sh colour                    # the test of the colour order
```

`<work>` needs about 20 GB, 25 GB with `colour`. `full` ends with exit code 1, because the criterion is not met. The steps also run one by one (`full-prepare`, `full-recon-cpu`, `full-recon-gpu`,
`full-features`, `full-evaluate`, `full-upstream`); the results of the first computer were computed that way, not with one `full` command.

## Limitations / notes

- **What the 77 % compares:** one fusion of 64 members against the average of 16 temporal ensembles of 4 members, on one
  pair. In the authors' csv the best of those 16 reaches 74.96 at length 30, above the combined 74.62; in our run
  76.30 against 74.79. Picking the best needs the test labels, so this is an upper bound, not a usable baseline.
- **"Best individual member" in Fig. 3** is the best of the four members of each single-strategy ensemble, averaged over the
  144 ensembles of a pair: all ten bars are recomputed this way from the authors' csv. This is the calculation of the
  notebook of October 2025 (commit 64570b8, `apply(max)`). The present cell of `evaluate.ipynb` takes `np.mean` and the
  median, and its output (mean 0.4708) belongs to another plot, `0_ensemble_vs_individual_max_per_pair.pdf`. The first
  version of this log wrongly said that Fig. 3 shows the mean member.
- Against the best of all 64 members, chosen for each pair and length with the test labels, the combined ensemble wins in 17
  of 30 cases (11 of 15 day-night, 6 of 15 day-day). Against the single method that is best over all pairs it wins in 27 of 30.
- **Table II:** the caption says paired t-test; the published p-values are those of the unpaired Welch test in the notebook
  (`ttest_ind`, `equal_var=False`). The conclusion for lengths 20 and 30 becomes stronger with a paired test: p = 7e-73 and
  6e-118 over the 800 cases, 6e-5 and 4e-6 over the means of the ten traverse pairs. At length 10 the difference is small
  (-0.63 points): p = 0.004 over the 800 cases, in favour of SeqSLAM, and 0.50 over the ten pairs.
- **Points checked in the code:** 25 m threshold, hard-coded (the 10 m of `parser_config.py` is not used); shorter
  windows at the start of the query and reference; z-scored scores before an equal-weight mean; the combined ensemble
  uses the full product of options, so its members were not selected on the test pair.
- LENS, the other nine pairs, and the runtime table were not run.
- `work_minutes` is wall-clock time and includes a pause of over two hours, slow downloads and waits for a shared GPU.
- The Python packages were installed from a local copy of the PyPI wheels (checksums verified) because PyPI was slow.
- Review: the evaluation step was run again on the saved matrices (identical values, same FAIL); the four averages and both gains come out the same with separate code.

## Test of this branch

2026-12-26, on another computer (RTX 3090, 3 CPU cores and 24 GB of memory for the container, PyTorch 2.5.1 for CUDA 11.8), data
downloaded again:

| | First computer | This one, step by step | Final test, `full` |
| --- | --- | --- | --- |
| Temporal / reconstruction / extractor, AR@1 | 38.19 / 41.89 / 44.73 | 38.14 / 41.82 / 44.59 | 38.13 / 41.81 / 44.61 |
| Combined AR@1, gain | 65.66, 71.9 % | 65.60, 72.0 % | 65.55, 71.9 % |
| C1, mean / largest difference | 2.18 / 19.66 | 2.16 / 19.66 | 2.18 / 19.66 |
| Result | FAIL (C1) | FAIL (C1) | FAIL (C1) |

| Test of the colour order, frames of step 1 | Step by step | Final test, `colour` |
| --- | --- | --- |
| Coloured members, mean / largest difference | 0.15 / 0.67 | 0.15 / 0.84 |
| Temporal / reconstruction / extractor, AR@1 | 37.35 / 42.07 / 44.01 | 37.34 / 42.12 / 44.02 |
| Combined AR@1, gain | 66.22, 77.3 % | 66.22, 77.3 % |
| Rule | explained | explained |

- In this run the two values above 10 points are MixVPR at 1.0 s with `eventCount` (length 30) and with `timeSurface` (length 20).
- `ablate_ensembles.py` on our matrices gives the same three combined values as our own script (49.75, 72.27, 74.79).
- For the step-by-step test of the colour order, the MixVPR and CosPlace descriptors of the step 1 frames were computed on the CPU, because the
  GPU was busy; all other descriptors, and all of the final test, on the GPU.
- `docker/check_results.py` now also recomputes the blue bars of Fig. 3 and the paired tests: 48 of 48 numbers.
- Final test in an empty work folder: the frames of the classical methods were made first with `full-recon-cpu` and
  `full-colour-recon`, then the commands `full` (27 minutes) and `colour` (10 minutes) did the rest. `full` ran in an image that differs
  from the committed files only in comments and in this log; the evaluation and `colour` were run with the image built from a clone.
- The `sample` mode passes (NSAVP pieces). README step 2 was also run word for word: exit code 2, `--dataset_path` not recognised. On
  the Brisbane pieces, `testing.py` alone stops with the `TypeError`, and after `load_and_save.py` it runs to the end.
