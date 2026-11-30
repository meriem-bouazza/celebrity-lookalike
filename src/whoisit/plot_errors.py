"""Plot the error analysis: Top 1 with an attribute minus without it, one panel per N.

One bar per loss and attribute, from results/tables/error_analysis.csv (error_analysis.py).
The thin line on a bar goes from the lowest to the highest seed. Only reads the CSV.

Example: python -m whoisit.plot_errors
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

# same colors and names as the results plot; importing plot.py also sets the Agg backend
from whoisit.plot import LOSSES, MUTED, OUT_DIR, TEXT

TABLE_FILE = Path("results/tables/error_analysis.csv")
OUT_FILE = OUT_DIR / "error_analysis.png"
# same list and order as in error_analysis.py; not imported, because that file loads torch
ATTRIBUTES = ["Eyeglasses", "Wearing_Hat", "Blurry", "Smiling", "Male"]
COLUMNS = ["loss", "n", "attribute", "seeds", "difference_mean", "difference_min", "difference_max"]
BAR_HEIGHT = 0.38


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, default=TABLE_FILE)
    parser.add_argument("--n", type=int, nargs="+", default=[2, 20], help="one panel per N")
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    return parser.parse_args(argv)


def load_bars(path, ns):
    """Return {(loss, n, attribute): row} for all losses, the given N and all attributes."""
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = [name for name in COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} has no column {', '.join(missing)}")
        rows = list(reader)

    bars = {}
    for row in rows:
        key = (row["loss"], int(row["n"]), row["attribute"])
        if key in bars:
            raise ValueError(f"{path} has two rows for loss {key[0]}, n {key[1]}, {key[2]}")
        bars[key] = {"seeds": int(row["seeds"]), "mean": float(row["difference_mean"]),
                     "low": float(row["difference_min"]), "high": float(row["difference_max"])}

    wanted = [(loss, n, name) for n in ns for loss in LOSSES for name in ATTRIBUTES]
    for loss, n, name in wanted:
        if (loss, n, name) not in bars:
            raise ValueError(f"{path} has no row for loss {loss}, n {n}, {name}")
    return {key: bars[key] for key in wanted}


def plot(bars, ns, out):
    fig, axes = plt.subplots(1, len(ns), figsize=(6 * len(ns), 6), sharex=True, sharey=True,
                             squeeze=False)
    for ax, n in zip(axes[0], ns):
        for i, (loss, (label, color)) in enumerate(LOSSES.items()):
            # the first loss on top of each pair (the y axis is turned around below)
            ys = [row + (i - 0.5) * BAR_HEIGHT for row in range(len(ATTRIBUTES))]
            group = [bars[loss, n, name] for name in ATTRIBUTES]
            ax.barh(ys, [bar["mean"] for bar in group], height=BAR_HEIGHT, color=color, label=label)
            # thin line from the lowest to the highest seed
            ax.hlines(ys, [bar["low"] for bar in group], [bar["high"] for bar in group],
                      color=TEXT, linewidth=1.5)
        ax.axvline(0, color=TEXT, linewidth=1.2)
        ax.set_title(f"N = {n}", color=TEXT, loc="left", fontsize=18)
        ax.set_xlabel("Top 1 with minus without (points)", color=MUTED, fontsize=15)
        ax.set_yticks(range(len(ATTRIBUTES)), [name.replace("_", " ") for name in ATTRIBUTES])
        ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=14)
        # no small tick marks next to the attribute names
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    # first attribute at the top
    axes[0][0].invert_yaxis()
    # one legend for both panels, at the top right
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False, fontsize=14)

    seeds = {bar["seeds"] for bar in bars.values()}
    count = f"{seeds.pop()} seeds" if len(seeds) == 1 else "the seeds"
    fig.text(0.01, 0.015, f"Test people. Top 1 with the attribute minus without it, mean of {count}. "
             "Line: lowest to highest seed.", fontsize=12, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    if not args.table.exists():
        raise SystemExit(f"error: {args.table} not found, run python -m whoisit.error_analysis first")
    try:
        bars = load_bars(args.table, args.n)
    except ValueError as error:
        raise SystemExit(f"error: {error}")

    plot(bars, args.n, args.out)
    for (loss, n, name), bar in bars.items():
        print(f"{loss} n={n} {name}: {bar['mean']:+.2f} ({bar['low']:+.2f} to {bar['high']:+.2f})")
    print("saved", args.out)


if __name__ == "__main__":
    main()
