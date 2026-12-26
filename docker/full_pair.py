"""Reconstruction and descriptors for the complete sunset1 -> night pair, with the authors' functions.

Run inside a copy of the repository (run_demo.sh makes it). Two things differ from the upstream scripts,
neither changes a result:
 * the events are read from memory-mapped columns; the upstream loader builds a 32 byte record per event in
   memory, twice, which is more than 30 GB for sunset1;
 * at 0.25 s and 0.1 s only every 4th / 10th frame gets a descriptor: ablate_ensembles.py keeps only
   rows and columns [::int(1 / time_res)] of each similarity matrix. The other entries are stored as zero.

FRAMES=testing (default) saves the frames with load_save_data(), the function that testing.py calls.
FRAMES=step1 saves them with process_and_save_sequence(), the function of "python load_and_save.py" (step 1 of the
README), in a folder of its own. The two differ in the colour order of the saved file, see colour_order.py.
"""
import argparse
import fcntl
import os
import sys
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "vpr_methods_evaluation"))

from datasets.brisbane_events import BrisbaneEventDataset  # noqa: E402
from load_and_save import args_for_load_save, load_save_data, process_and_save_sequence  # noqa: E402
from vpr_methods_evaluation import parse  # noqa: E402
from vpr_methods_evaluation.test_dataset import TestDataset  # noqa: E402
from vpr_methods_evaluation.vpr_models import get_model  # noqa: E402

SEQUENCES = ["night", "morning", "sunrise", "sunset1", "sunset2", "daytime"]
REF, QRY = 3, 0
RECONS = ["e2vid", "eventCount", "eventCount_noPolarity", "timeSurface"]
TIMES = [1.0, 0.5, 0.25, 0.1]
DEVICE = os.environ.get("FEATURE_DEVICE", "cuda")  # "cpu" works too, about 0.1 to 1 s per image
STEP1 = {"testing": False, "step1": True}[os.environ.get("FRAMES", "testing")]
ROOT = Path("datasample_for_ensem_event_bench") / ("Brisbane_step1" if STEP1 else "Brisbane")
LOGS = Path("logs_step1" if STEP1 else "logs")


def load_events_mapped(self, sequence_name):
    folder = Path(self.base_path) / "paraquet_data" / sequence_name
    return {c: np.load(folder / f"events_{c}.npy", mmap_mode="r") for c in "txyp"}


class GpuTurn:
    """Optional file lock (GPU_LOCK) for a GPU shared between jobs, given back between two steps after GPU_TURN seconds."""

    def __init__(self):
        self.path = os.environ.get("GPU_LOCK")
        self.limit = float(os.environ.get("GPU_TURN", "420"))
        self.handle, self.since = None, 0.0

    def take(self):
        if self.path and self.handle is None and DEVICE == "cuda":
            self.handle = open(self.path)
            fcntl.flock(self.handle, fcntl.LOCK_EX)
            self.since = time.time()
            print(f"[gpu] turn starts {time.strftime('%H:%M:%S')}", flush=True)

    def due(self):
        return self.handle is not None and time.time() - self.since > self.limit

    def give(self):
        if self.handle is not None:
            torch.cuda.empty_cache()
            self.handle.close()
            self.handle = None
            print(f"[gpu] turn ends {time.strftime('%H:%M:%S')}", flush=True)
            time.sleep(5)


TURN = GpuTurn()


def reconstruct_one(task):
    name, time_res, part = task
    BrisbaneEventDataset.load_events = load_events_mapped
    cli = SimpleNamespace(dataset_type="Brisbane", dataset_path=str(ROOT), time_res=time_res,
                          count_bin=0, adaptive_bin=0, sequences=SEQUENCES)
    args, dataset, reconstructor = args_for_load_save(cli, name)
    args.ref_seq_idx, args.qry_seq_idx, args.save_frames_video = REF, QRY, 0
    if name == "e2vid":
        TURN.take()
    start = time.time()
    if STEP1:
        process_and_save_sequence(dataset, reconstructor, args, SEQUENCES[REF if part == "ref" else QRY])
    else:
        load_save_data(dataset, reconstructor, args, part, return_data=False)
    count = len(list(Path(args.save_images_dir).glob("*.jpg")))
    print(f"[recon] {name} {time_res} {part}: {count} frames in {time.time() - start:.0f} s", flush=True)
    if TURN.due():
        TURN.give()


def reconstruct(names):
    tasks = list(product(names, TIMES, ("ref", "qry")))
    if "e2vid" in names:
        for task in tasks:
            reconstruct_one(task)
    else:
        with Pool(2, maxtasksperchild=1) as pool:
            pool.map(reconstruct_one, tasks, chunksize=1)


def describe(model, dataset, indices, size, batch):
    out = np.zeros((len(dataset), size), dtype=np.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=batch, num_workers=2)
    with torch.inference_mode():
        for images, index in loader:
            out[index.numpy()] = model(images.to(DEVICE)).cpu().numpy()
    return out


def features(methods, recons):
    for method in methods:
        sys.argv = sys.argv[:1]
        size, backbone = (lambda a: (a.descriptors_dimension, a.backbone))(parse.parse_arguments(method))
        TURN.take()  # the MixVPR checkpoint is loaded straight to the GPU by the upstream code
        model = get_model(method, backbone, size).eval()
        for time_res in TIMES:
            for recon in recons:
                target = LOGS / f"fixed_timebins_{time_res}" / (f"sunset1_vs_night_{method}_l2_reconstruct_{recon}_{time_res}_frame.npy")
                if target.exists():
                    continue
                folder = ROOT / "image_reconstructions" / f"fixed_timebins_{time_res}" / recon
                data = TestDataset(str(folder / "sunset1"), str(folder / "night"), positive_dist_threshold=25)
                step = 1 if time_res >= 0.5 else int(1 / time_res)
                refs = np.arange(0, data.num_database, step)
                queries = np.arange(0, data.num_queries, step)
                TURN.take()
                start = time.time()
                model.to(DEVICE)
                desc = describe(model, data, np.concatenate([refs, data.num_database + queries]).tolist(), size, 8)
                seconds = time.time() - start
                if TURN.due():
                    model.to("cpu")
                    TURN.give()
                ref, qry = desc[:data.num_database][refs], desc[data.num_database:][queries]
                # negative squared L2 distance, as compute_similarity_matrices() in vpr_methods_evaluation/main.py
                sim = 2 * (qry @ ref.T) - np.sum(qry ** 2, 1, keepdims=True) - np.sum(ref ** 2, 1, keepdims=True).T
                full = np.zeros((data.num_queries, data.num_database), dtype=np.float32)
                full[np.ix_(queries, refs)] = sim
                target.parent.mkdir(parents=True, exist_ok=True)
                np.save(target, full)
                print(f"[features] {method} {recon} {time_res}: {len(refs)} + {len(queries)} images of "
                      f"{data.num_database} + {data.num_queries} in {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["reconstruct", "features"])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--recons", default=",".join(RECONS), help="for the features step")
    options = parser.parse_args()
    if options.step == "reconstruct":
        reconstruct(options.names)
    else:
        features(options.names, options.recons.split(","))
