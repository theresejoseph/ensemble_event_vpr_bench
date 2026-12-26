"""Which of the two functions that save the frames gives the numbers of the authors' csv files?

The coloured reconstructions (eventCount, timeSurface) are RGB arrays with an empty blue channel.
 * load_save_data(), called by testing.py, converts RGB to BGR before cv2.imwrite: the file is red and green.
 * process_and_save_sequence(), called by "python load_and_save.py" (step 1 of the README), does not: the file is blue
   and green, as in Section III-B and Fig. 2 of the paper.
run_demo.sh full uses the first one. This script needs the frames and descriptors of both (run_demo.sh colour).

The rule below was written before the first frame of this test was made. The test is information: it does not change
the criterion C0 to C3 of evaluate_full.py or its result.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import evaluate_full as ev

COLOURED = ["eventCount", "timeSurface"]
ROOT = Path("datasample_for_ensem_event_bench")
RULE = """Rule: 32 coloured members x 3 lengths at 1 Hz against the authors' member values, frames of step 1 of the README
  EXPLAINED      mean abs. difference <= 1.0 point and largest <= 3.0 points
  PARTLY         otherwise, but the mean abs. difference is at most half of that with load_save_data()
  NOT EXPLAINED  otherwise"""


def frames(top, part):
    paths = sorted((ROOT / top / part).glob("*.jpg"), key=lambda p: int(p.name.split("@")[3].split("_")[1]))
    return paths, np.array([[float(v) for v in p.name.split("@")[1:3]] for p in paths])


def check_frames():
    """Same number of frames, and pixels that differ only in the order of the channels, up to JPEG losses.

    The positions in the file names may differ at 0.1 s: process_sequence() leaves out the empty bins of the events but not
    their positions, process_sequence_by_name() leaves out both. The evaluation takes all positions from the 1.0 s frames.
    """
    for recon in COLOURED:
        for time_res in ev.TIMES:
            for sequence in ("sunset1", "night"):
                part = Path("image_reconstructions") / f"fixed_timebins_{time_res}" / recon / sequence
                (first, there), (second, here) = (frames(top, part) for top in ("Brisbane", "Brisbane_step1"))
                assert len(first) == len(second) > 0, f"different number of frames in {part}"
                shift = np.linalg.norm(there - here, axis=1).max()
                assert shift == 0 or time_res != "1.0", f"different positions in {part}"
                gap = []
                for one, other in list(zip(first, second))[:: max(1, len(first) // 20)]:
                    one, other = cv2.imread(str(one)).astype(int), cv2.imread(str(other)).astype(int)
                    gap.append((np.abs(one - other).mean(), np.abs(one[:, :, ::-1] - other).mean()))
                print(f"  {recon:12s} {time_res:4s} {sequence:8s} {len(first):5d} frames, mean pixel difference {np.mean(gap, 0)[0]:5.1f} as "
                      f"saved, {np.mean(gap, 0)[1]:4.1f} with red and blue swapped; positions differ by up to {shift:.1f} m")


def load(folder):
    def read(method, recon, time_res):
        logs = folder if recon in COLOURED else "logs"
        return np.load(f"{logs}/fixed_timebins_{time_res}/sunset1_vs_night_{method}_l2_reconstruct_{recon}_{time_res}_frame.npy")
    return read


def main():
    print("Frames of both functions:")
    check_frames()
    gaps, summary = {}, []
    for label, folder, suffix in (("load_save_data()", "logs", ""), ("process_and_save_sequence()", "logs_step1", "_step1")):
        print(f"\n===== coloured frames saved by {label}")
        ev.load = load(folder)
        _, tracked_mean, tracked_max = ev.compare_tracked(suffix)
        table, members = ev.ensembles(suffix)
        members["gap"] = 100 * (members.ours - members.authors)
        print((members.groupby("recon").gap.agg(mean_abs=lambda g: g.abs().mean(), largest=lambda g: g.abs().max(), signed="mean")).round(2))
        gaps[label] = members[members.recon.isin(COLOURED)].gap.abs()
        means = 100 * table.groupby("kind").ours.mean()
        summary.append(f"  {label:29s} coloured members {gaps[label].mean():5.2f} / {gaps[label].max():5.2f}   single methods of C1 "
                       f"{tracked_mean:5.2f} / {tracked_max:5.2f}   Table I " + "  ".join(f"{k} {means[k]:.2f} ({v})" for k, v in ev.PAPER.items())
                       + f"   gain {100 * (means['all'] / means['time'] - 1):.1f} % (77.48)")
    print("\nDifferences from the authors' csv in points (mean abs. / largest), and AR@1 (paper):")
    print("\n".join(summary))
    print(RULE)
    first, second = gaps.values()
    if second.mean() <= 1.0 and second.max() <= 3.0:
        verdict = "EXPLAINED"
    elif second.mean() <= first.mean() / 2:
        verdict = "PARTLY"
    else:
        verdict = "NOT EXPLAINED"
    print(f"[colour test] {verdict} (information only: the criterion and the result of 'run_demo.sh full' stay as they are)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
