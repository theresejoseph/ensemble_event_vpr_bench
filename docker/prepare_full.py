"""Lay out the complete sunset1 and night sequences for the upstream loader: hdf5 events -> one .npy per column.

usage: prepare_full.py <folder with the hdf5 files> <output folder>
"""
import csv
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

CHUNK = 20_000_000


def tracked_count_bins(sequence):
    """Number of 100000-event bins of the sequence in the authors' csv, a check that the events are the same."""
    column = "num_ref_frames" if sequence == "sunset1" else "num_qry_frames"
    path = Path(os.environ.get("APP_DIR", ".")) / "results/vpr_results_Brisbane_fixed_countbins_100000.csv"
    with open(path, newline="") as handle:
        return sorted({int(r[column]) for r in csv.DictReader(handle) if r["ref_seq"] == "sunset1" and r["qry_seq"] == "night"})


def main():
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    for sequence in ("night", "sunset1"):
        folder = target / "paraquet_data" / sequence
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(source / "gps_processed" / f"{sequence}_gps.txt", folder / f"{sequence}_gps.txt")
        shutil.copy(source / f"{sequence}_hot_pixels.txt", folder / "hot_pixels.txt")
        with h5py.File(source / f"{sequence}.hdf5", "r") as handle:
            events = handle["events"]
            total = events["t"].shape[0]
            types = {"t": np.float64, "x": np.int16, "y": np.int16, "p": np.int8}
            columns = {k: np.lib.format.open_memmap(folder / f"events_{k}.npy", "w+", dtype=v, shape=(total,))
                       for k, v in types.items()}
            previous, backwards = -np.inf, 0
            for start in range(0, total, CHUNK):
                part = slice(start, min(start + CHUNK, total))
                times = events["t"][part] * 1e-9
                backwards += int(np.sum(np.diff(times, prepend=previous) < 0))
                previous = times[-1]
                columns["t"][part] = times
                for name in "xyp":
                    columns[name][part] = events[name][part]
            for column in columns.values():
                column.flush()
            print(f"{sequence}: {total} events, {columns['t'][0]:.3f} to {columns['t'][-1]:.3f} s, "
                  f"{backwards} steps back in time, {-(-total // 100000)} bins of 100000 events "
                  f"(authors' csv: {tracked_count_bins(sequence)})", flush=True)


if __name__ == "__main__":
    main()
