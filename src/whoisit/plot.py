"""Plot Top 1 and Top 5 against N from results/tables/summary.csv, one line per loss.

The line is the mean of the seeds, the band goes from the lowest to the highest seed.
The baseline without training is a dashed horizontal line.
With --tuned a third line shows ArcFace with its own settings from a second table (#68).

Example: python -m whoisit.plot
Example: python -m whoisit.plot --split test --tuned results/tables/summary_arcface_own.csv
Paper (one small Top 1 panel): add --paper --out paper/figures/results_test.pdf
German labels (German paper, #148): add --german
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window, only the file
import matplotlib.pyplot as plt  # noqa: E402

SUMMARY_FILE = Path("results/tables/summary.csv")
BASELINE_FILE = Path("results/baseline_imagenet.txt")
OUT_DIR = Path("results/figures")
# fixed color per loss, so a loss keeps its color when the other one is missing
LOSSES = {"ce": ("Cross-entropy", "#2a78d6"), "arcface": ("ArcFace", "#eb6834")}
# the setting chosen in docs/decisions.md ("2026-11-25: Chosen ArcFace setting"); square markers, so it is not color alone
TUNED = ("ArcFace, own settings (10 epochs, margin 0.5)", "#00b894")
METRICS = {"top1": "Top 1", "top5": "Top 5"}
GRAY, TEXT, MUTED = "#8a8985", "#0b0b0b", "#52514e"
# German labels for the German paper (#148), looked up by the English text; also used by plot_curves.py
GERMAN = {
    "Cross-entropy": "Cross-Entropy",
    TUNED[0]: "ArcFace, eigene Einstellungen (10 Epochen, Margin 0,5)",
    "Top 1": "Top-1",
    "Top 5": "Top-5",
    "No training (ImageNet, test people)": "Ohne Training (ImageNet, Testpersonen)",
    "Training photos per person (N)": "Trainingsfotos pro Person (N)",
    "Accuracy on validation people (%)": "Genauigkeit auf Validierungspersonen (%)",
    "Accuracy on test people (%)": "Genauigkeit auf Testpersonen (%)",
    "Line: mean of the seeds. Band: lowest to highest seed.": "Linie: Mittel der Seeds. Band: niedrigster bis höchster Seed.",
    "Epoch": "Epoche",
    "{label} (best: epoch {epoch})": "{label} (beste: Epoche {epoch})",
    "Top 1 on validation people (%)": "Top-1 auf Validierungspersonen (%)",
    "Validation people. Line: mean of {count}. Band: lowest to highest seed.":
        "Linie: Mittel von {count}. Band: niedrigster bis höchster Seed.",  # the y axis names the people
    "{seeds} seeds": "{seeds} Seeds",
    "the seeds": "den Seeds",
}


def translate(german):
    # German labels when asked, else the English text unchanged
    return (lambda text: GERMAN.get(text, text)) if german else (lambda text: text)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=SUMMARY_FILE)
    parser.add_argument("--tuned", type=Path, help="second table (summarize.py) with ArcFace with its own settings")
    parser.add_argument("--baseline", type=Path, default=BASELINE_FILE)
    parser.add_argument("--split", default="val", help="val or test, the rows of summary.csv to plot")
    parser.add_argument("--out", type=Path, help="default: results/figures/results_<split>.png")
    parser.add_argument("--paper", action="store_true", help="only Top 1, one column wide (two-column paper)")
    parser.add_argument("--german", action="store_true", help="German labels, for the German paper")
    return parser.parse_args(argv)


def load_summary(path, split):
    with path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    if not rows:
        raise ValueError(f"no rows with split {split} in {path}")
    return rows


def load_baseline(path):
    # lines like "top 1: 12.22%" in the file written by scripts/baseline.py
    text = path.read_text(encoding="utf-8")
    return {f"top{k}": float(re.search(rf"top {k}: ([\d.]+)%", text).group(1)) for k in (1, 5)}


def plot(rows, baseline, split, out, tuned_rows=(), paper=False, german=False):
    tr = translate(german)
    metrics = {"top1": METRICS["top1"]} if paper else METRICS
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4, 2.6) if paper else (9, 5), sharey=True, squeeze=False)
    axes = axes[0]
    ns = sorted({int(row["n"]) for row in [*rows, *tuned_rows]})
    lines = [(rows, loss, tr(label), color, "o") for loss, (label, color) in LOSSES.items()]
    lines.append((tuned_rows, "arcface", tr(TUNED[0]), TUNED[1], "s"))
    for ax, (metric, title) in zip(axes, metrics.items()):
        for line_rows, loss, label, color, marker in lines:
            points = sorted((int(r["n"]), float(r[f"{metric}_mean"]), float(r[f"{metric}_min"]),
                             float(r[f"{metric}_max"])) for r in line_rows if r["loss"] == loss)
            if not points:
                continue
            n, mean, low, high = zip(*points)
            ax.fill_between(n, low, high, color=color, alpha=0.2, linewidth=0)
            ax.plot(n, mean, color=color, linewidth=2, marker=marker, markersize=6, label=label)
        if baseline:
            ax.axhline(baseline[metric], color=GRAY, linewidth=1.5, linestyle="--",
                       label=tr("No training (ImageNet, test people)"))
        ax.set_xscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlim(min(ns) / 1.2, max(ns) * 1.2)
        ax.set_ylim(0, 100)
        ax.set_title(tr(title), color=TEXT, loc="left")
        ax.set_xlabel(tr("Training photos per person (N)"), color=MUTED)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.tick_params(colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(tr(f"Accuracy on {'validation' if split == 'val' else 'test'} people (%)"), color=MUTED)
    if paper:
        # the caption explains line and band; the legend fits in the empty top left (the lines rise to the right)
        axes[0].legend(loc="upper left", frameon=False, fontsize=6)
        fig.tight_layout()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)
        return
    # legend in both panels, so each panel can be read alone (e.g. on the poster);
    # below the panel, because with three lines it covers the lines at the top
    for ax in axes:
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), frameon=False, fontsize=9)
    fig.text(0.01, 0.01, tr("Line: mean of the seeds. Band: lowest to highest seed."), fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    out = args.out or OUT_DIR / f"results_{args.split}.png"
    try:
        rows = load_summary(args.summary, args.split)
        tuned_rows = load_summary(args.tuned, args.split) if args.tuned else ()
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    baseline = load_baseline(args.baseline) if args.baseline.exists() else None
    plot(rows, baseline, args.split, out, tuned_rows, args.paper, args.german)
    print("saved", out)


if __name__ == "__main__":
    main()
