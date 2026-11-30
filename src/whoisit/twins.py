"""Does the demo give everybody the same celebrity twin? (#105, "hubness")

Visitors are the LFW people with only one photo: they are in no gallery. For each visitor and each model
we take the celebrity twin (top 1 from the 119 well-known people) and the top 3 from the big gallery, then count:
coverage (how many gallery people are ever chosen), the expected coverage if the choice were random,
the most common twin, and a Gini value (0 = every person chosen equally often, near 1 = one person always).

Usage (in the container, the galleries and our checkpoint are there):
    python -m whoisit.twins --device cuda
Writes results/tables/twins.csv, results/tables/twin_counts.csv and results/figures/twins.png.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from whoisit.data.align import load_image
from whoisit.gallery import MODELS

MODEL_LABELS = {"pretrained": "Ready-made model", "ours": "Our model (ArcFace)"}
# (name, gallery folder argument, k): the two rows of the demo (#87)
ROWS = [("celebrity twin", "celeb_gallery_dir", 1), ("big gallery top 3", "big_gallery_dir", 3)]


def gini(counts) -> float:
    """Gini value of how often each person is chosen: 0 = even, (n - 1) / n = one person takes all."""
    x = np.sort(np.asarray(counts, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def expected_coverage(people: int, visitors: int, k: int = 1) -> float:
    """Expected number of people chosen at least once if each visitor got k different people at random."""
    return people * (1 - (1 - k / people) ** visitors)


def top_people(queries: np.ndarray, embeddings: np.ndarray, identities: np.ndarray, k: int) -> np.ndarray:
    """(V, k) names of the k most similar people per query, each person scored by their best photo.

    Same rule as whoisit.gallery.top_people, but for many queries at once.
    """
    people, index = np.unique(identities, return_inverse=True)
    similarity = queries @ embeddings.T  # cosine, all rows have norm 1
    best = np.full((len(queries), len(people)), -np.inf)
    np.maximum.at(best, (slice(None), index), similarity)
    return people[np.argsort(-best, axis=1, kind="stable")[:, :k]]


def twin_stats(chosen: np.ndarray, people: list[str]) -> tuple[dict, dict[str, int]]:
    """Statistics of the chosen people (V, k) over all gallery ``people``, and the count per person."""
    found = Counter(chosen.ravel().tolist())
    counts = {person: found.get(person, 0) for person in people}
    visitors, k = chosen.shape
    most_common, most_common_count = max(counts.items(), key=lambda item: item[1])
    return {
        "visitors": visitors, "people": len(people), "k": k,
        "covered": sum(count > 0 for count in counts.values()),
        "expected_covered": expected_coverage(len(people), visitors, k),
        "most_common": most_common, "most_common_count": most_common_count,
        "most_common_share": most_common_count / visitors,
        "gini": gini(list(counts.values())),
    }, counts


def pick_visitors(lfw_rows: list[dict], aligned_rows: list[dict], gallery_people: set[str]) -> list[dict]:
    """Aligned photos of LFW people with exactly one photo who are in none of the galleries."""
    photos = Counter(row["identity"] for row in lfw_rows)
    return [row for row in aligned_rows
            if photos[row["identity"]] == 1 and row["identity"] not in gallery_people]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot(counts: dict[str, dict[str, int]], visitors: int, out: Path) -> None:
    """One panel per model: how often each of the well-known people is the twin, most common first."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(counts), figsize=(5 * len(counts), 3.6), sharey=True, squeeze=False)
    for ax, (model_name, per_person) in zip(axes[0], counts.items()):
        values = sorted(per_person.values(), reverse=True)
        ax.bar(range(len(values)), values, width=0.8, color="#2a78d6")
        ax.axhline(visitors / len(values), color="#555555", linestyle="--", linewidth=1.5,
                   label="if every celebrity were the twin equally often")
        top = max(per_person, key=per_person.get)
        ax.annotate(top.replace("_", " "), (0, values[0]), xytext=(6, -2), textcoords="offset points",
                    fontsize=9, va="top")
        ax.set_title(MODEL_LABELS[model_name], loc="left")
        ax.set_xlabel(f"The {len(values)} well-known people, most common twin first")
        ax.set_xticks([])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel(f"Twin for how many of {visitors} visitors")
    axes[0][0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Count how often each gallery person is the twin (#105).")
    parser.add_argument("--celeb-gallery-dir", type=Path, default=Path("data/gallery/celeb"))
    parser.add_argument("--big-gallery-dir", type=Path, default=Path("data/gallery/big"))
    parser.add_argument("--aligned-dir", type=Path, default=Path("data/aligned/lfw"), help="aligned LFW photos")
    parser.add_argument("--metadata", type=Path, default=Path("data/lfw_meta.csv"), help="all LFW photos")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--out", type=Path, default=Path("results/tables/twins.csv"))
    parser.add_argument("--counts-out", type=Path, default=Path("results/tables/twin_counts.csv"))
    parser.add_argument("--figure", type=Path, default=Path("results/figures/twins.png"))
    args = parser.parse_args()

    galleries = {model: {name: np.load(getattr(args, folder) / f"{model}.npz") for name, folder, _ in ROWS}
                 for model in MODEL_LABELS}
    in_galleries = {str(p) for g in galleries.values() for data in g.values() for p in data["identities"]}
    visitors = pick_visitors(read_csv(args.metadata), read_csv(args.aligned_dir / "meta.csv"), in_galleries)
    faces = np.stack([load_image(args.aligned_dir / row["image_path"]) for row in visitors])
    print(f"{len(visitors)} visitors (LFW people with one photo, in no gallery)")

    table, count_rows, celeb_counts = [], [], {}
    for model_name in MODEL_LABELS:
        load, embed = MODELS[model_name]
        model = load(args.device)
        queries = np.concatenate([embed(model, faces[i:i + 128], args.device) for i in range(0, len(faces), 128)])
        for row_name, _, k in ROWS:
            data = galleries[model_name][row_name]
            people = sorted(set(data["identities"].tolist()))
            stats, counts = twin_stats(top_people(queries, data["embeddings"], data["identities"], k), people)
            table.append({"model": model_name, "row": row_name, **stats})
            count_rows += [{"model": model_name, "row": row_name, "person": p, "count": c} for p, c in counts.items()]
            if k == 1:
                celeb_counts[model_name] = counts
            print(f"{model_name:10} {row_name:18} covered {stats['covered']}/{stats['people']} "
                  f"(random: {stats['expected_covered']:.0f}), most common {stats['most_common']} "
                  f"{stats['most_common_share']:.1%}, gini {stats['gini']:.2f}")

    for path, rows in ((args.out, table), (args.counts_out, count_rows)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot(celeb_counts, len(visitors), args.figure)
    print(f"saved {args.out}, {args.counts_out}, {args.figure}")


if __name__ == "__main__":
    main()
