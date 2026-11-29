"""Pick the ArcFace setting with the rule from docs/decisions.md ("2026-11-17: Rules for ArcFace with its own settings").

Score of a setting (epochs, margin): mean validation Top 1 (last epoch) of N = 2 and N = 20, seed 42, in percent.
A setting is equal if it is at most 1 point below the best. Among equal settings: fewer epochs, then margin 0.5.
Uses only validation numbers, never test.json.

Example:
    python -m whoisit.pick_setting results/runs results/tuning/m0.5_ep10 results/tuning/m0.3_ep20 results/tuning/m0.3_ep10
"""
import argparse
from pathlib import Path
from statistics import fmean

from whoisit.summarize import load_runs

TUNING_N = (2, 20)
SEED = 42
EQUAL_POINTS = 1.0


def load_scores(runs_dirs: list[Path]) -> dict[tuple[int, float], float]:
    top1 = {}  # (epochs, margin) -> {n: top1 in percent}
    for runs_dir in runs_dirs:
        for run in load_runs(Path(runs_dir)).values():
            o = run["options"]
            if o["loss"] == "arcface" and o["seed"] == SEED and o["n"] in TUNING_N:
                top1.setdefault((o["epochs"], o["margin"]), {})[o["n"]] = 100 * run["final"]["top1"]
    for (epochs, margin), by_n in top1.items():
        for n in TUNING_N:
            if n not in by_n:
                raise SystemExit(f"Run missing: {epochs} epochs, margin {margin}, N = {n}, seed {SEED}")
    return {setting: fmean(by_n[n] for n in TUNING_N) for setting, by_n in top1.items()}


def pick(scores: dict[tuple[int, float], float]) -> tuple[int, float]:
    best = max(scores.values())
    equal = [s for s, score in scores.items() if round(best - score, 6) <= EQUAL_POINTS]  # round: float noise
    return min(equal, key=lambda s: (s[0], s[1] != 0.5))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs_dirs", nargs="+", type=Path, help="folders with the runs (old and new settings)")
    args = parser.parse_args(argv)
    scores = load_scores(args.runs_dirs)
    if len(scores) != 4:
        print(f"Warning: {len(scores)} settings found, the rule expects 4.")
    chosen = pick(scores)
    for (epochs, margin), score in sorted(scores.items(), key=lambda item: -item[1]):
        mark = "  <- chosen" if (epochs, margin) == chosen else ""
        print(f"{epochs:>2} epochs, margin {margin}: {score:.2f}{mark}")


if __name__ == "__main__":
    main()
