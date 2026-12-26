"""Recompute numbers of the paper from the authors' result files (no data, no GPU)."""
import ast
import os
import sys

import pandas as pd
from scipy.stats import ttest_1samp, ttest_ind, ttest_rel

APP = os.environ.get("APP_DIR", ".")
HISTORY = os.environ.get("ENSEMBLE_CSV", "/opt/history/ensembles.csv")
RECONS = ["e2vid", "eventCount", "eventCount_noPolarity", "timeSurface"]
METHODS = ["mixvpr", "megaloc", "cosplace", "netvlad"]
# Table I of the paper: AR@1 in percent
TABLE1 = {
    ("Brisbane", "day-day"): {"time": 82.24, "recon": 82.98, "vpr": 83.16, "all": 84.72},
    ("Brisbane", "day-night"): {"time": 37.41, "recon": 42.06, "vpr": 44.16, "all": 66.39},
    ("NSAVP", "day-day"): {"time": 56.88, "recon": 58.09, "vpr": 58.31, "all": 61.79},
    ("NSAVP", "day-night"): {"time": 28.40, "recon": 30.47, "vpr": 32.18, "all": 42.55},
}
# Section V-D and the stored output of evaluate.ipynb: mean Recall@1 without sequence matching (day, night)
SINGLE = {
    "e2vid": (0.6326, 0.0855), "eventCount": (0.5218, 0.1180), "eventCount_noPolarity": (0.4536, 0.1102),
    "timeSurface": (0.5566, 0.1102), "mixvpr": (0.6534, 0.1119), "megaloc": (0.6696, 0.1689),
    "cosplace": (0.4166, 0.0694), "netvlad": (0.4250, 0.0737),
}
TABLE2 = {("seqslam", 10): 0.3473, ("seqslam", 20): 0.4301, ("seqslam", 30): 0.4593,
          ("modified", 10): 0.3410, ("modified", 20): 0.4613, ("modified", 30): 0.4996}
# Fig. 3, blue bars ("Best Individual Member"), read from the figure
FIG3 = {"FA0>FS0": 0.54, "sunset1>daytime": 0.70, "sunset1>morning": 0.81, "sunset1>sunrise": 0.80, "sunset1>sunset2": 0.93,
        "FA0>FN0": 0.28, "FN0>FS0": 0.28, "RA0>RN0": 0.19, "RS0>RN0": 0.31, "sunset1>night": 0.33}


def is_night(name):
    return "night" in name or "N0" in name


def check(label, got, paper, tolerance):
    ok = abs(got - paper) <= tolerance
    print(f"  {label:44s} recomputed {got:8.4f}   paper {paper:8.4f}   {'ok' if ok else 'DIFFERENT'}")
    return ok


def single_methods():
    frames = [pd.read_csv(f"{APP}/results/vpr_results_{d}_fixed_timebins_{t}.csv")
              for d in ("Brisbane", "NSAVP") for t in ("0.1", "0.2", "0.25", "0.5", "1.0")]
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "runtime"])
    df = df[(df.seq_len == 1) & (df.patch_or_frame == "frame") & (df.bin_type == "timebin")]
    df["night"] = [is_night(r) or is_night(q) for r, q in zip(df.ref_seq, df.qry_seq)]
    df = df[df.reconstruction_name.isin(RECONS) & df.vpr_method.isin(METHODS)]
    print("Mean Recall@1 of single methods, no sequence matching (Figs. 7 and 8, Section V-D)")
    ok = []
    for name, paper in SINGLE.items():
        column = "vpr_method" if name in METHODS else "reconstruction_name"
        means = df[df[column] == name].groupby(["night", "ref_seq", "qry_seq"]).recall_at_1.mean().groupby("night").mean()
        ok += [check(f"{name} day", means[False], paper[0], 0.00006), check(f"{name} night", means[True], paper[1], 0.00006)]
    return ok


def sequence_matching():
    print("Sequence matching (Table II)")
    df = pd.read_csv(f"{APP}/results/seqMatch_vs_modified_results_fixed_timebins.csv")
    case = ["ref_seq", "qry_seq", "reconstruction_name", "vpr_method", "time_res"]
    df = df.drop_duplicates(subset=[*case, "seq_len", "seq_match_type"])
    means = df.groupby(["seq_match_type", "seq_len"]).recall_at_1.mean()
    for length, part in df.groupby("seq_len"):
        wide = part.pivot(index=case, columns="seq_match_type", values="recall_at_1")
        pairs = (wide.modified - wide.seqslam).groupby(level=[0, 1]).mean()
        print(f"  length {length}: p = {ttest_ind(wide.seqslam, wide.modified, equal_var=False).pvalue:.4f} unpaired Welch test (the notebook), "
              f"{ttest_rel(wide.seqslam, wide.modified).pvalue:.1e} paired over {len(wide)} cases, "
              f"{ttest_1samp(pairs, 0).pvalue:.1e} paired over the means of {len(pairs)} traverse pairs; "
              f"mean difference {100 * pairs.mean():+.2f} points, positive in {(pairs > 0).sum()} pairs")
    return [check(f"{kind}, length {length}", means[kind, length], paper, 0.00006)
            for (kind, length), paper in TABLE2.items()]


def ensembles():
    df = pd.read_csv(HISTORY)
    df = df[df.seqLen.isin([10, 20, 30])].copy()
    members = df["recall@1_individual"].apply(ast.literal_eval)
    df["mean_member"] = members.apply(lambda v: sum(v) / len(v))
    df["best_member"] = members.apply(max)
    df["dataset"] = ["NSAVP" if r.startswith("R0") else "Brisbane" for r in df.ref_name]
    df["condition"] = ["day-night" if is_night(r) != is_night(q) else "day-day"
                       for r, q in zip(df.ref_name, df.qry_name)]
    print("Ensembles (Table I), from the csv in the git history (commit 605d820)")
    ok = []
    for key, block in TABLE1.items():
        part = df[(df.dataset == key[0]) & (df.condition == key[1])]
        for kind, paper in block.items():
            got = 100 * part[part.ensemble_over == kind]["recall@1_mean"].mean()
            ok.append(check(f"{key[0]} {key[1]} {kind}", got, paper, 0.011))
    print("Best individual member (Fig. 3): best of the 4 members of each single-strategy ensemble, mean over 144 ensembles per pair")
    single = df[df.ensemble_over != "all"]
    bars = single.groupby((single.ref_name + ">" + single.qry_name).str.replace("R0_", "", regex=False)).best_member.mean()
    ok += [check(pair, bars[pair], paper, 0.0051) for pair, paper in FIG3.items()]
    print("Combined ensemble against its members, and against the single-strategy ensembles")
    print("  dataset   condition  length  combined  mean member  best member  mean temporal  best temporal")
    for (dataset, condition, length), part in df.groupby(["dataset", "condition", "seqLen"]):
        combined = part[part.ensemble_over == "all"]
        temporal = part[part.ensemble_over == "time"].groupby(["ref_name", "qry_name"])["recall@1_mean"]
        print(f"  {dataset:9s} {condition:10s} {length:5d} {combined['recall@1_mean'].mean():10.4f}"
              f" {combined.mean_member.mean():11.4f} {combined.best_member.mean():12.4f}"
              f" {temporal.mean().mean():14.4f} {temporal.max().mean():14.4f}")
    combined = df[df.ensemble_over == "all"]
    wins = int((combined["recall@1_mean"] > combined.best_member).sum())
    print(f"  the combined ensemble beats its best member in {wins} of {len(combined)} pair and length cases")
    return ok


def main():
    ok = single_methods() + sequence_matching() + ensembles()
    print(f"{sum(ok)} of {len(ok)} published numbers recomputed from the authors' files")
    print(f"[demo] RESULT: {'PASS' if all(ok) else 'FAIL'} (consistency of the authors' files only, no method was run)")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
