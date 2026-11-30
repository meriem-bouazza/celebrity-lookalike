"""How high is a similarity score? The scores of all pairs of gallery photos, strangers and same person.

For each gallery (big, celeb) and model (pretrained, ours) we take the cosine similarity of all pairs
of photos: pairs of different people ("strangers") and pairs of the same person.
The scale is saved next to the gallery (<model>_scale.json). The app turns a score into a look-alike
scale with it: 0 % = median of strangers, 100 % = 90th percentile of the same person (#103).
The 90th percentile, not the median: with the median, the top matches of our model were all 100 %.
Also writes a small table and a picture for the poster. Only reads the galleries, no model.

Example: python -m whoisit.score_distribution
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# same colors as the results plot; importing plot.py also sets the Agg backend
from whoisit.plot import GRAY, MUTED, OUT_DIR, TEXT

GALLERY_ROOT = Path("data/gallery")
TABLE_FILE = Path("results/tables/score_distribution.csv")
OUT_FILE = OUT_DIR / "score_distribution.png"
GALLERIES = ["big", "celeb"]
# same names as in the app
MODEL_LABELS = {"pretrained": "Ready-made model", "ours": "Our model (ArcFace)"}
SAME_COLOR = "#2a78d6"
BLOCK = 512


def scale_path(gallery_dir: Path, model_name: str) -> Path:
    return gallery_dir / f"{model_name}_scale.json"


def pair_scores(embeddings: np.ndarray, identities: np.ndarray, block: int = BLOCK):
    """Cosine similarity of every pair of photos (each pair once), split into (strangers, same person)."""
    embeddings = embeddings.astype(np.float32)
    strangers, same = [], []
    # a few rows at a time, so the big gallery does not need the full matrix at once
    for start in range(0, len(embeddings), block):
        rows = slice(start, start + block)
        scores = embeddings[rows] @ embeddings.T
        # only pairs (i, j) with j > i: no photo with itself, no pair twice
        i, j = np.nonzero(np.arange(len(embeddings))[None, :] > np.arange(start, start + scores.shape[0])[:, None])
        is_same = identities[rows][i] == identities[j]
        values = scores[i, j]
        strangers.append(values[~is_same])
        same.append(values[is_same])
    return np.concatenate(strangers), np.concatenate(same)


def save_scale(gallery_dir: Path, model_name: str, strangers: np.ndarray, same: np.ndarray) -> dict:
    # the same-person median is only kept for reading the file; the scale uses the 90th percentile
    scale = {"stranger_median": float(np.median(strangers)), "same_median": float(np.median(same)),
             "same_p90": float(np.percentile(same, 90))}
    scale_path(gallery_dir, model_name).write_text(json.dumps(scale, indent=2) + "\n", encoding="utf-8")
    return scale


def load_scale(gallery_dir: Path, model_name: str) -> dict | None:
    """The saved scale, or None if the file is missing or old (without same_p90)."""
    path = scale_path(gallery_dir, model_name)
    if not path.exists():
        return None
    scale = json.loads(path.read_text(encoding="utf-8"))
    return scale if "same_p90" in scale else None


def look_alike(score: float, scale: dict) -> int:
    """0 = like two strangers (median), 100 = like two very similar photos of the same person (90th
    percentile); whole percent, clipped to 0..100."""
    value = (score - scale["stranger_median"]) / (scale["same_p90"] - scale["stranger_median"])
    return round(min(max(value, 0.0), 1.0) * 100)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery-root", type=Path, default=GALLERY_ROOT)
    parser.add_argument("--galleries", nargs="+", default=GALLERIES, help="folders in --gallery-root")
    parser.add_argument("--models", nargs="+", default=list(MODEL_LABELS), choices=list(MODEL_LABELS))
    parser.add_argument("--plot-gallery", default="big", help="gallery shown in the picture")
    parser.add_argument("--table", type=Path, default=TABLE_FILE)
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    return parser.parse_args(argv)


def summary_row(gallery, model_name, identities, strangers, same):
    return {"gallery": gallery, "model": model_name, "photos": len(identities),
            "people": len(set(identities)), "stranger_pairs": len(strangers), "same_pairs": len(same),
            "strangers_median": f"{np.median(strangers):.3f}",
            "strangers_p99": f"{np.percentile(strangers, 99):.3f}",
            "same_median": f"{np.median(same):.3f}" if len(same) else "",
            "same_p90": f"{np.percentile(same, 90):.3f}" if len(same) else ""}


def save_table(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(scores, gallery, out):
    """One panel per model: the scores of strangers and of the same person."""
    fig, axes = plt.subplots(1, len(scores), figsize=(6 * len(scores), 5), squeeze=False)
    bins = np.linspace(-0.4, 1, 71)
    for ax, (model_name, (strangers, same)) in zip(axes[0], scores.items()):
        # density, so both curves have area 1, even though there are far more strangers
        ax.hist(strangers, bins=bins, density=True, color=GRAY, alpha=0.6, label="Strangers")
        if len(same):  # a gallery with one photo per person has no same-person pairs
            ax.hist(same, bins=bins, density=True, color=SAME_COLOR, alpha=0.6, label="Same person")
        p99 = np.percentile(strangers, 99)
        ax.axvline(p99, color=TEXT, linewidth=1.5, linestyle="--", label="99 % of strangers are below")
        # the value of the line at its top, so the two models can be compared
        ax.text(p99, 1, f" {p99:.2f}", transform=ax.get_xaxis_transform(), color=TEXT, fontsize=14,
                va="top")
        ax.set_title(MODEL_LABELS[model_name], color=TEXT, loc="left", fontsize=18)
        ax.set_xlabel("Cosine similarity of two photos", color=MUTED, fontsize=15)
        ax.set_yticks([])
        ax.tick_params(colors=MUTED, labelsize=14)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    # one legend for both panels, at the top right, so it covers no bars
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False, fontsize=14)
    fig.text(0.01, 0.015, f"All pairs of photos in the {gallery} gallery. Each color has area 1.",
             fontsize=12, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    rows, to_plot = [], {}
    for gallery in args.galleries:
        for model_name in args.models:
            path = args.gallery_root / gallery / f"{model_name}.npz"
            if not path.exists():
                print(f"skipped {path}: not found")
                continue
            data = np.load(path)
            strangers, same = pair_scores(data["embeddings"], data["identities"])
            if not len(strangers):
                print(f"skipped {path}: only one person")
                continue
            # the scale needs same-person pairs that score higher than strangers
            if len(same) and np.percentile(same, 90) > np.median(strangers):
                save_scale(path.parent, model_name, strangers, same)
            else:
                print(f"no scale for {path}: no same-person pairs above the strangers")
            rows.append(summary_row(gallery, model_name, data["identities"], strangers, same))
            if gallery == args.plot_gallery:
                to_plot[model_name] = (strangers, same)
    if not rows:
        raise SystemExit(f"error: no gallery found in {args.gallery_root}")

    save_table(rows, args.table)
    for row in rows:
        print(", ".join(f"{key} {value}" for key, value in row.items()))
    print("saved", args.table)
    if to_plot:
        plot(to_plot, args.plot_gallery, args.out)
        print("saved", args.out)
    else:
        print(f"no picture: no gallery {args.plot_gallery}")


if __name__ == "__main__":
    main()
