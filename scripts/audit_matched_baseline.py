"""Read local NB-002/003/005 artifacts; emit compact audit evidence, without training."""
from pathlib import Path
import hashlib
import json
import pickle
import sys

import pandas as pd
import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split


def differences(a, b, prefix=""):
    out = {}
    for key in a.keys() | b.keys():
        x, y = a.get(key), b.get(key)
        if isinstance(x, dict) and isinstance(y, dict):
            out.update(differences(x, y, prefix + key + "."))
        elif x != y:
            out[prefix + key] = [x, y]
    return out


def main():
    root = Path(__file__).resolve().parents[2]
    runs = []
    configs = []
    for name, suffix in [("NB-002", "be64beec"), ("NB-003", "d6370101"), ("NB-005", "64887def")]:
        folder = next((root / "results/neuralbench.main.Experiment.run,1").glob("*" + suffix))
        config = yaml.safe_load((folder / "config.yaml").read_text())
        configs.append(config)
        ckpt = torch.load(folder / "best.ckpt", map_location="cpu", weights_only=True)
        # Only load our existing local experiment cache, never an untrusted pickle.
        job = pickle.loads((folder / "job.pkl").read_bytes())
        status, metrics = job._result
        runs.append(dict(experiment=name, artifact=str(folder), status=status,
                         epoch=ckpt["epoch"], global_step=ckpt["global_step"],
                         checkpoint_keys=list(ckpt),
                         sha256=hashlib.sha256((folder / "best.ckpt").read_bytes()).hexdigest(),
                         train_batches=ckpt["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"]["completed"],
                         validation_batches=ckpt["loops"]["fit_loop"]["epoch_loop.val_loop.batch_progress"]["current"]["completed"],
                         metrics=metrics))
    source = root / "cache/name=Xu2025Alljoined-b7782d64/cache/data/__exca_no_input__-3a94afcb.parquet"
    events = pd.read_parquet(source)
    steps = configs[0]["data"]["study"]["steps"]
    events = events.query(steps["filter_stimuli"]["query"]).copy()
    split = steps["split"]
    # Equivalent to the inspected PredefinedSplit._run implementation, using
    # isin rather than its expensive per-string replacement on 1.6M rows.
    assert split["event_type"] is None and split["col_name"] == "split"
    events["split"] = "train"
    events.loc[events.query(split["test_split_query"]).index, "split"] = "test"
    groups = np.asarray(events.loc[events.split == "train", split["valid_split_by"]].dropna().unique())
    _, valid = train_test_split(groups, test_size=split["valid_split_ratio"], random_state=split["valid_random_state"])
    events.loc[(events.split == "train") & events[split["valid_split_by"]].isin(valid), "split"] = "val"
    images = events[events.type == "Image"]
    summary = images.groupby("split").agg(events=("type", "size"), subjects=("subject", "nunique"),
                                           timelines=("timeline", "nunique"), images=("filepath", "nunique"))
    overlap = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap[a + "/" + b] = {col: len(set(images[images.split == a][col]) & set(images[images.split == b][col]))
                                  for col in ["subject", "timeline", "filepath"]}
    n = int(summary.loc["train", "events"])
    seen = runs[0]["global_step"] * configs[0]["data"]["batch_size"]
    result = dict(runs=runs, config_differences={runs[i]["experiment"]: differences(configs[0], configs[i]) for i in [1, 2]},
                  metadata_source=str(source), metadata_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  split_counts=summary.to_dict(orient="index"), overlaps=overlap,
                  exposure=dict(presentations=seen, dataset_pass_equivalents=seen/n,
                                expected_unique_fraction=1-(1-3648/n)**40),
                  caveat="Split counts reconstructed from cached source metadata and installed split implementation; not a saved run-time segment manifest.")
    target = Path(sys.argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
