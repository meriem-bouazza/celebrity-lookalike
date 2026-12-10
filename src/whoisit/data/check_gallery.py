"""Check the celebrity gallery for wrong faces (#123): a photo of another person, or the wrong face of a group photo.

For every aligned photo of the celebrity people (data/aligned/celeb/meta.csv, up to 10 per person, so also the
photos that would come in if a gallery photo is left out) we look at two things:
1. Faces: MTCNN on the original photo (data/celeb_raw); how many faces have a probability of at least 0.9.
   With 2 or more faces, preprocess.py took the largest one, which is not always the right person.
2. Cosine to the person: the ready-made model's embedding of the aligned crop, compared with the mean embedding
   of the OTHER photos of the same person. "usual" is the median of this value over the person's other photos.
   A photo far below its person's usual value ("drop") is probably another person or the wrong face.
   "closest_other" is the other gallery person whose mean embedding is closest; if it is closer than the
   person's own photos ("closest_cosine" > "cosine"), the model thinks the photo shows someone else.

Flags, most sure first:
    wrong_face     drop >= --drop and 2+ faces: another face in the photo was probably aligned
    other_person   drop >= --drop and 1 face: probably a photo of someone else (or a bad crop)
    no_face        MTCNN finds no face in the original any more (the crop came from a weaker detection)
    several_faces  2+ faces but the cosine is normal: the right face was probably taken; only a note
The table has all photos; the flagged ones are printed. "in_gallery" says which galleries use the photo
(celeb, big), so a flagged photo with an empty in_gallery is one of the spare photos.

Runs on a laptop (CPU, a few minutes). Example: python -m whoisit.data.check_gallery
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image

from whoisit.data.align import load_image
from whoisit.gallery import embed_pretrained, load_pretrained

ALIGNED_DIR = Path("data/aligned/celeb")
RAW_DIR = Path("data/celeb_raw")
GALLERIES = {"celeb": Path("data/gallery/celeb/pretrained.npz"), "big": Path("data/gallery/big/pretrained.npz")}
OUT_FILE = Path("results/tables/gallery_check.csv")
MIN_PROB = 0.9  # the same as preprocess.py
DROP = 0.25  # cosine this far below the person's usual value is flagged
BATCH = 64
COLUMNS = ["person", "photo", "crop", "in_gallery", "faces", "cosine", "usual", "drop", "closest_other",
           "closest_cosine", "flag"]
FLAG_ORDER = ["wrong_face", "other_person", "no_face", "several_faces"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Find wrong faces in the celebrity gallery.")
    parser.add_argument("--aligned-dir", type=Path, default=ALIGNED_DIR, help="aligned photos and meta.csv")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="original photos (source_path)")
    parser.add_argument("--celeb-gallery", type=Path, default=GALLERIES["celeb"])
    parser.add_argument("--big-gallery", type=Path, default=GALLERIES["big"])
    parser.add_argument("--min-prob", type=float, default=MIN_PROB, help="MTCNN probability of a face")
    parser.add_argument("--drop", type=float, default=DROP, help="flag photos this far below the usual cosine")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    return parser.parse_args(argv)


def read_meta(aligned_dir: Path) -> list[dict]:
    with open(aligned_dir / "meta.csv", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def gallery_photos(galleries: dict[str, Path]) -> dict[str, list[str]]:
    """Aligned image_path -> the names of the galleries that use it. A missing gallery file is skipped."""
    used = {}
    for name, path in galleries.items():
        if path.exists():
            for image_path in np.load(path)["image_paths"].tolist():
                used.setdefault(image_path, []).append(name)
    return used


def count_faces(image: np.ndarray, detector, min_prob: float = MIN_PROB) -> int:
    """How many faces MTCNN finds in an RGB image with a probability of at least min_prob."""
    with torch.no_grad():
        _, probs = detector.detect(Image.fromarray(image))
    if probs is None:
        return 0
    return int(np.sum(np.asarray(probs, dtype=np.float32) >= min_prob))


def cosine_to_others(embeddings: np.ndarray, identities: np.ndarray) -> np.ndarray:
    """For each photo, the cosine of its embedding to the mean embedding of the other photos of the same person.
    NaN for a person with only one photo."""
    cosines = np.full(len(embeddings), np.nan)
    for person in np.unique(identities):
        rows = np.flatnonzero(identities == person)
        if len(rows) < 2:
            continue
        total = embeddings[rows].sum(axis=0)
        for i in rows:
            mean = (total - embeddings[i]) / (len(rows) - 1)
            cosines[i] = embeddings[i] @ mean / (np.linalg.norm(embeddings[i]) * np.linalg.norm(mean))
    return cosines


def usual_cosine(cosines: np.ndarray, identities: np.ndarray) -> np.ndarray:
    """For each photo, the median cosine_to_others of the OTHER photos of the same person (so one bad photo does
    not lower its own reference). NaN if there is no other photo with a value."""
    usual = np.full(len(cosines), np.nan)
    for person in np.unique(identities):
        rows = np.flatnonzero(identities == person)
        for i in rows:
            others = cosines[rows[rows != i]]
            others = others[~np.isnan(others)]
            if len(others):
                usual[i] = np.median(others)
    return usual


def closest_other(embeddings: np.ndarray, identities: np.ndarray) -> tuple[list[str], np.ndarray]:
    """For each photo, the other person whose mean embedding (all their photos) is closest, and that cosine.
    ("", NaN) if there is no other person."""
    people = np.unique(identities)
    means = np.stack([embeddings[identities == person].mean(axis=0) for person in people])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    scores = (embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)) @ means.T
    scores[identities[:, None] == people[None, :]] = -np.inf  # not the own person
    best = scores.argmax(axis=1)
    found = np.isfinite(scores[np.arange(len(best)), best])
    return ([str(people[i]) if ok else "" for i, ok in zip(best, found)],
            np.where(found, scores[np.arange(len(best)), best], np.nan))


def flag_of(drop: float, faces: int | None, max_drop: float = DROP) -> str:
    """The flag of one photo ("" = fine). faces None = the original was not found, so it was not counted."""
    if not np.isnan(drop) and drop >= max_drop:
        return "wrong_face" if faces is not None and faces >= 2 else "other_person"
    if faces == 0:
        return "no_face"
    if faces is not None and faces >= 2:
        return "several_faces"
    return ""


def check(rows: list[dict], embeddings: np.ndarray, faces: list[int | None], used: dict[str, list[str]],
          max_drop: float = DROP) -> list[dict]:
    """One table row per photo, with the cosine to the person, the usual value, the drop and the flag."""
    identities = np.array([row["identity"] for row in rows])
    cosines = cosine_to_others(embeddings, identities)
    usual = usual_cosine(cosines, identities)
    other_names, other_cosines = closest_other(embeddings, identities)
    table = []
    for row, cosine, typical, count, other, other_cosine in zip(rows, cosines, usual, faces, other_names,
                                                                 other_cosines):
        drop = typical - cosine
        table.append({"person": row["identity"], "photo": row["source_path"], "crop": row["image_path"],
                      "in_gallery": " ".join(used.get(row["image_path"], [])),
                      "faces": "" if count is None else count, "cosine": round(float(cosine), 3),
                      "usual": round(float(typical), 3), "drop": round(float(drop), 3), "closest_other": other,
                      "closest_cosine": round(float(other_cosine), 3), "flag": flag_of(drop, count, max_drop)})
    return table


def sure_first(table: list[dict]) -> list[dict]:
    """The flagged rows, the most sure first: by flag (FLAG_ORDER), then by drop (largest first)."""
    flagged = [row for row in table if row["flag"]]
    return sorted(flagged, key=lambda row: (FLAG_ORDER.index(row["flag"]),
                                            -row["drop"] if not np.isnan(row["drop"]) else 0.0))


def embed_crops(aligned_dir: Path, rows: list[dict], device: str = "cpu", model=None) -> np.ndarray:
    """The ready-made model's embeddings of the aligned crops, like the gallery (norm 1)."""
    model = load_pretrained(device) if model is None else model
    parts = []
    for start in range(0, len(rows), BATCH):
        faces = np.stack([load_image(aligned_dir / row["image_path"]) for row in rows[start:start + BATCH]])
        parts.append(embed_pretrained(model, faces, device))
    return np.concatenate(parts)


def count_all_faces(raw_dir: Path, rows: list[dict], detector, min_prob: float = MIN_PROB) -> list[int | None]:
    """count_faces of each original photo; None if the original is missing or not readable."""
    counts = []
    for row in rows:
        try:
            counts.append(count_faces(load_image(raw_dir / row["source_path"]), detector, min_prob))
        except OSError:
            counts.append(None)
    return counts


def write_table(table: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def main(argv=None):
    args = parse_args(argv)
    try:
        rows = read_meta(args.aligned_dir)
    except OSError as error:
        raise SystemExit(f"error: {error}")
    used = gallery_photos({"celeb": args.celeb_gallery, "big": args.big_gallery})
    print(f"{len(rows)} aligned photos of {len({row['identity'] for row in rows})} people; "
          f"{sum(1 for row in rows if row['image_path'] in used)} of them are in a gallery")
    embeddings = embed_crops(args.aligned_dir, rows, args.device)
    faces = count_all_faces(args.raw_dir, rows, MTCNN(keep_all=True, device=args.device), args.min_prob)
    table = check(rows, embeddings, faces, used, args.drop)
    write_table(table, args.out)

    flagged = sure_first(table)
    print(f"flagged: {len(flagged)} photos (drop >= {args.drop} or not exactly one face with probability "
          f">= {args.min_prob})")
    for row in flagged:
        where = row["in_gallery"] or "spare"
        print(f"{row['flag']:14} {row['photo']:55} faces {row['faces']!s:>2}  cosine {row['cosine']:6.3f}  "
              f"usual {row['usual']:6.3f}  drop {row['drop']:6.3f}  closest other {row['closest_other']} "
              f"{row['closest_cosine']:.3f}  ({where})")
    missing = sum(1 for count in faces if count is None)
    if missing:
        print(f"{missing} originals not found in {args.raw_dir}: their faces were not counted")
    print("saved", args.out)


if __name__ == "__main__":
    main()
