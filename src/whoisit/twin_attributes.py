"""Do the look-alikes share more CelebA attributes than random people? (#110)

For every run we embed all test photos once, like error_analysis.py. The twin of a photo is
the most similar photo of another person (cosine similarity). We count the share of the 40
attributes (male, young, eyeglasses, ...) that the photo and its twin have in common, and the
same for a random photo of another person (fixed seed, the same for every run).

Example (in the container):
  python -m whoisit.twin_attributes
  python -m whoisit.twin_attributes --runs-dir results/tuning/m0.5_ep10 \
      --out-runs results/tables/twin_attributes_runs_arcface_own.csv --out results/tables/twin_attributes_arcface_own.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from whoisit.attributes import ATTR_FILE, load_attributes, load_test_sources, photo_attributes
from whoisit.data.images import FaceDataset
from whoisit.error_analysis import check_runs, embed, save_csv
from whoisit.final_eval import ALIGNED_DIR, CHECKPOINT, load_model
from whoisit.summarize import RESULT_FILE, RUNS_DIR, load_runs, percent

OUT_RUNS = Path("results/tables/twin_attributes_runs.csv")
OUT_MEAN = Path("results/tables/twin_attributes.csv")
RANDOM_SEED = 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--attr-file", type=Path, default=ATTR_FILE)
    parser.add_argument("--aligned-dir", type=Path, default=ALIGNED_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out-runs", type=Path, default=OUT_RUNS)
    parser.add_argument("--out", type=Path, default=OUT_MEAN)
    return parser.parse_args(argv)


def twin_index(embeddings, labels):
    # the most similar photo of another person; photos of the same person are left out
    labels = np.asarray(labels)
    normed = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarity = normed @ normed.T
    similarity[labels[:, None] == labels[None, :]] = -np.inf
    return similarity.argmax(axis=1)


def random_index(labels, seed=RANDOM_SEED):
    # a random photo of another person for every photo; draw again until the person differs
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    index = rng.integers(len(labels), size=len(labels))
    same = labels[index] == labels
    while same.any():
        index[same] = rng.integers(len(labels), size=int(same.sum()))
        same = labels[index] == labels
    return index


def shared_attributes(has, index):
    # share of photo pairs with the same value, over all attributes ("all") and per attribute
    values = has.to_numpy()
    same = values == values[index]
    return {"all": float(same.mean()), **{name: float(same[:, i].mean()) for i, name in enumerate(has.columns)}}


def sort_rows(table, columns, attributes):
    # n as a number (2 before 10), "all" first, then the attributes in the order of the file
    order = {name: i for i, name in enumerate(attributes)}
    table = table.assign(order=table["attribute"].map(order))
    return table.sort_values([*columns, "order"]).drop(columns="order").reset_index(drop=True)


def mean_table(rows, attributes):
    rows = pd.DataFrame(rows)
    rows["difference"] = rows["twin"] - rows["random"]
    table = []
    for (loss, n, attribute), group in rows.groupby(["loss", "n", "attribute"], sort=False):
        table.append({
            "loss": loss, "n": n, "attribute": attribute, "seeds": len(group),
            "twin_mean": percent(group["twin"].mean()),
            "random_mean": percent(group["random"].mean()),
            "difference_mean": percent(group["difference"].mean()),
            "difference_min": percent(group["difference"].min()),
            "difference_max": percent(group["difference"].max()),
        })
    return sort_rows(pd.DataFrame(table), ["loss", "n"], attributes)


def run_table(rows, attributes):
    table = pd.DataFrame(rows)
    for column in ["twin", "random"]:
        table[column] = table[column].map(percent)
    return sort_rows(table, ["loss", "n", "seed"], attributes)


def main(argv=None):
    args = parse_args(argv)
    if not args.attr_file.exists():
        raise SystemExit(f"error: {args.attr_file} not found")
    runs = load_runs(args.runs_dir)
    if not runs:
        raise SystemExit(f"error: no {RESULT_FILE} found in {args.runs_dir}")
    # all runs or none, so the mean table never has fewer seeds by mistake
    missing = [name for name in runs if not (args.runs_dir / name / CHECKPOINT).exists()]
    if missing:
        raise SystemExit(f"error: no checkpoint for {len(missing)} runs: {', '.join(missing)}")

    try:
        check_runs(runs)
        photos = load_test_sources(args.aligned_dir)
        has = photo_attributes(photos, load_attributes(args.attr_file))
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    attributes = ["all", *has.columns]

    # the same photos and preprocessing as final_eval.py
    data = FaceDataset(photos, image_dir=args.aligned_dir / "images", train=False)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False)
    print(f"test: {data.num_people} people, {len(data)} photos, {has.shape[1]} attributes, device {args.device}")
    random = shared_attributes(has, random_index(data.labels))
    print(f"random other person: {random['all']:.2%} of the attributes the same")

    rows = []
    for name, run in runs.items():
        model = load_model(args.runs_dir / name / CHECKPOINT, args.device)
        twin = shared_attributes(has, twin_index(embed(model, loader, args.device), data.labels))
        print(f"{name}: twin {twin['all']:.2%} of the attributes the same")
        info = {"run": name, "loss": run["options"]["loss"], "n": run["options"]["n"],
                "seed": run["options"]["seed"]}
        rows += [{**info, "attribute": a, "twin": twin[a], "random": random[a]} for a in attributes]

    save_csv(run_table(rows, attributes), args.out_runs)
    table = mean_table(rows, attributes)
    save_csv(table, args.out)
    print(table[table["attribute"] == "all"].to_string(index=False))
    print("saved", args.out_runs)
    print("saved", args.out)


if __name__ == "__main__":
    main()
