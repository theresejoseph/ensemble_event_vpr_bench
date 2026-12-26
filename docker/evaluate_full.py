"""Recall@1 of the 64 members and of all ensembles of the sunset1 -> night pair, from the saved similarity matrices.

Independent of the upstream evaluation: own ground truth (positions in the file names, 25 m), own sequence matching
(Section III-D of the paper, vectorised) and own recall. Compared with Table I and with the authors' csv files.
"""
import ast
import csv
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

APP = os.environ.get("APP_DIR", ".")
HISTORY = os.environ.get("ENSEMBLE_CSV", "/opt/history/ensembles.csv")
RECONS = ["e2vid", "eventCount", "eventCount_noPolarity", "timeSurface"]
METHODS = ["mixvpr", "megaloc", "cosplace", "netvlad"]
TIMES = ["0.1", "0.25", "0.5", "1.0"]
LENGTHS = [10, 20, 30]
PAPER = {"time": 37.41, "recon": 42.06, "vpr": 44.16, "all": 66.39}
IMAGES = Path("datasample_for_ensem_event_bench/Brisbane/image_reconstructions")


def positions(folder):
    rows = [p.name.split("@") for p in Path(folder).glob("*.jpg")]
    rows.sort(key=lambda r: int(r[3].split("_")[1]))
    return np.array([[float(r[1]), float(r[2])] for r in rows])


def truth(recon, time_res, step):
    folder = IMAGES / f"fixed_timebins_{time_res}" / recon
    ref, qry = positions(folder / "sunset1")[::step], positions(folder / "night")[::step]
    return np.linalg.norm(qry[:, None] - ref[None], axis=2) <= 25.0


def sequence_match(sim, length):
    """Equation 6: z-score per column, then per row, in the window of the last `length` queries; sum on the diagonal."""
    out = np.zeros(sim.shape)
    for q in range(sim.shape[0]):
        window = sim[max(0, q - length + 1):q + 1].astype(np.float64)
        spread = window.std(axis=0)
        spread[spread < 1e-4] = 1.0
        window = (window - window.mean(axis=0)) / spread
        window = (window - window.mean(axis=1, keepdims=True)) / (window.std(axis=1, keepdims=True) + 1e-8)
        n = len(window)
        for back in range(n):
            out[q, back:] += window[n - 1 - back, :window.shape[1] - back]
    return out


def recall(sim, correct):
    has_match = correct.any(axis=1)
    hits = correct[np.arange(len(sim)), sim.argmax(axis=1)]
    return hits[has_match].mean()


def load(method, recon, time_res):
    return np.load(f"logs/fixed_timebins_{time_res}/sunset1_vs_night_{method}_l2_reconstruct_{recon}_{time_res}_frame.npy")


def compare_tracked(suffix=""):
    """Full resolution members at 1.0 s and 0.5 s against the authors' tracked csv files."""
    rows = []
    for time_res in ("1.0", "0.5"):
        frames = [pd.read_csv(f"{APP}/results/vpr_results_Brisbane_fixed_timebins_{time_res}.csv"),
                  pd.read_csv(f"{APP}/results/seqMatch_vs_modified_results_fixed_timebins.csv")]
        for source, table in zip(("vpr_results", "seqMatch"), frames):
            table = table[(table.ref_seq == "sunset1") & (table.qry_seq == "night") & (table.patch_or_frame == "frame")
                          & (table.time_res.astype(float) == float(time_res)) & (table.seq_match_type == "modified")]
            for recon, method in product(RECONS, METHODS):
                part = table[(table.reconstruction_name == recon) & (table.vpr_method == method)]
                if part.empty:
                    continue
                sim, correct = load(method, recon, time_res), truth(recon, time_res, 1)
                for row in part.drop_duplicates("seq_len").itertuples():
                    ours = recall(sequence_match(sim, int(row.seq_len)) if row.seq_len > 1 else sim, correct)
                    rows.append((source, time_res, recon, method, int(row.seq_len), row.recall_at_1, ours,
                                 row.num_qry_frames, sim.shape[0], row.num_ref_frames, sim.shape[1]))
    table = pd.DataFrame(rows, columns=["file", "time_res", "recon", "method", "length", "authors", "ours",
                                        "queries_authors", "queries", "refs_authors", "refs"])
    table.to_csv(f"results/ours_vs_tracked{suffix}.csv", index=False)
    print("Frames (authors, ours):", table[["time_res", "queries_authors", "queries", "refs_authors", "refs"]]
          .drop_duplicates().to_string(index=False))
    table["difference"] = 100 * (table.ours - table.authors)
    print(table.groupby(["file", "length"]).agg(members=("ours", "size"), authors=("authors", "mean"), ours=("ours", "mean"),
          mean_abs_points=("difference", lambda d: d.abs().mean()), max_abs_points=("difference", lambda d: d.abs().max())))
    frames_ok = ((table.queries - table.queries_authors).abs().max() <= 1) and ((table.refs - table.refs_authors).abs().max() <= 1)
    long = table[table.length >= 10]
    return frames_ok, long.difference.abs().mean(), long.difference.abs().max()


def ensembles(suffix=""):
    history = pd.read_csv(HISTORY)
    history = history[(history.ref_name == "sunset1") & (history.qry_name == "night")]
    norm = {}
    for row in history.itertuples():
        key = (row.ensemble_over, *(tuple(sorted(str(v).split(","))) for v in (row.vpr_methods, row.recon_methods, row.time_strs)),
               row.seqLen)
        norm[key] = (row[8], ast.literal_eval(row[11]))
    raw = {}
    shapes = []
    for method, recon, time_res in product(METHODS, RECONS, TIMES):
        step = int(1 / float(time_res))
        raw[method, recon, time_res] = load(method, recon, time_res)[::step, ::step]
        shapes.append(raw[method, recon, time_res].shape)
    rows, cols = min(s[0] for s in shapes), min(s[1] for s in shapes)
    correct = truth(RECONS[0], "1.0", 1)[:rows, :cols]
    print(f"Common 1 Hz matrix: {rows} queries x {cols} references, {int(correct.any(axis=1).sum())} queries with a match")
    records, members = [], []
    for length in LENGTHS:
        scores = {k: sequence_match(v[:rows, :cols], length) for k, v in raw.items()}
        single = {k: recall(v, correct) for k, v in scores.items()}
        groups = [("all", METHODS, RECONS, TIMES)]
        groups += [("time", [m], [r], TIMES) for m, r in product(METHODS, RECONS)]
        groups += [("recon", [m], RECONS, [t]) for m, t in product(METHODS, TIMES)]
        groups += [("vpr", METHODS, [r], [t]) for r, t in product(RECONS, TIMES)]
        for kind, m, r, t in groups:
            keys = list(product(m, r, t))
            fused = recall(np.mean([scores[k] for k in keys], axis=0), correct)
            authors, authors_members = norm.get((kind, tuple(sorted(m)), tuple(sorted(r)), tuple(sorted(t)), length), (np.nan, None))
            values = [single[k] for k in keys]
            records.append((kind, length, "+".join(m), "+".join(r), "+".join(t), fused, authors, np.mean(values), max(values)))
            if kind == "all" and authors_members:
                members += [(length, *k, single[k], a) for k, a in zip(keys, authors_members)]
    table = pd.DataFrame(records, columns=["kind", "length", "methods", "recons", "times", "ours", "authors", "mean_member", "best_member"])
    table.to_csv(f"results/ours_ensembles{suffix}.csv", index=False)
    member_table = pd.DataFrame(members, columns=["length", "method", "recon", "time_res", "ours", "authors"])
    member_table.to_csv(f"results/ours_members{suffix}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    return table, member_table


def main():
    frames_ok, mean_abs, max_abs = compare_tracked()
    table, members = ensembles()
    gap = 100 * (members.ours - members.authors)
    print(f"64 members x 3 lengths at 1 Hz against the authors' history csv: mean abs {gap.abs().mean():.2f}, "
          f"max abs {gap.abs().max():.2f}, mean signed {gap.mean():+.2f} points")
    means = 100 * table.groupby("kind")[["ours", "authors", "mean_member", "best_member"]].mean()
    means["paper"] = pd.Series(PAPER)
    print(means.loc[["time", "recon", "vpr", "all"]].round(2))
    print((100 * table.groupby(["length", "kind"])[["ours", "authors", "mean_member", "best_member"]].mean()).round(2))
    top = 100 * table[table.kind != "all"].groupby(["length", "kind"])[["ours", "authors"]].max()
    print("Best single-strategy ensemble (chosen on this pair):", top.round(2), sep="\n")
    gain = 100 * (means.ours["all"] / means.ours["time"] - 1)
    print(f"Relative gain, combined over temporal: ours {gain:.1f} %, paper 77.48 %")
    checks = {
        "C0 frame counts": frames_ok,
        "C1 single methods": mean_abs <= 3 and max_abs <= 10,
        "C2 Table I": all(abs(means.ours[k] - v) <= 5 for k, v in PAPER.items()) and 60 <= gain <= 95,
        "C3 above the mean member": bool((table[table.kind == "all"].ours > table[table.kind == "all"].mean_member).all()),
    }
    print(f"C1 values: mean abs {mean_abs:.2f} points, max abs {max_abs:.2f} points")
    for name, passed in checks.items():
        print(f"  {name}: {'ok' if passed else 'NOT met'}")
    print(f"[demo] RESULT: {'PASS' if all(checks.values()) else 'FAIL'}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
