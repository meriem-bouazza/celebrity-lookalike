"""Does the demo find celebrities from photos that are not in the gallery? (#104, automatic check)

For each person in the celebrity gallery we take up to 5 photos from data/celeb_raw that are in no
gallery. A photo counts as "in a gallery" if its source_path (person folder + file name) belongs to
a row of the gallery .npz, looked up in the aligned meta.csv. meta.csv alone is not enough: it lists
all aligned photos, but the gallery uses only 5 per person.
Each photo goes through the same steps as in the demo: detect_and_align, then the model's embedding.
Each gallery person is scored by their best photo, like top_people in the demo; the rank of the
right person gives Top 1, Top 5 and MRR (mean of 1 / rank), for both models and both galleries.

In the table, "people" and "photos" are the people and photos we checked (not the gallery size,
that is "gallery_people"). Top 1, Top 5 and MRR are means over the photos.

Example: python -m whoisit.celeb_check
"""
import argparse
import csv
from pathlib import Path, PurePosixPath

import numpy as np

from whoisit.data.align import detect_and_align, load_image
from whoisit.gallery import MODELS

RAW_DIR = Path("data/celeb_raw")
OUT_FILE = Path("results/tables/celeb_check.csv")
PER_PERSON = 5
BATCH = 64
# a query this close to a gallery photo of the same person is probably the same photo in another size
NEAR_COPY = 0.95
COLUMNS = ["gallery", "model", "people", "photos", "top1", "top5", "mrr", "gallery_people", "no_face"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="photos and meta.csv from celeb_meta.py")
    parser.add_argument("--celeb-gallery-dir", type=Path, default=Path("data/gallery/celeb"))
    parser.add_argument("--celeb-aligned-dir", type=Path, default=Path("data/aligned/celeb"))
    parser.add_argument("--big-gallery-dir", type=Path, default=Path("data/gallery/big"))
    parser.add_argument("--big-aligned-dir", type=Path, default=Path("data/aligned/big"))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--per-person", type=int, default=PER_PERSON)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    return parser.parse_args(argv)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def photo_key(path) -> str:
    """'Person/file.jpg', the same for a relative path, a full LFW path and Windows slashes."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    return "/".join(parts[-2:])


def gallery_keys(npz_path: Path, aligned_dir: Path) -> set[str]:
    """The photos of a gallery, as photo_key of their source_path."""
    used = set(np.load(npz_path)["image_paths"])
    sources = {row["image_path"]: row["source_path"] for row in read_csv(aligned_dir / "meta.csv")}
    missing = sorted(used - sources.keys())
    if missing:
        raise ValueError(f"{len(missing)} photos of {npz_path} are not in {aligned_dir / 'meta.csv'}, "
                         f"for example {missing[0]}")
    return {photo_key(sources[path]) for path in used}


def query_rows(raw_rows: list[dict], used: set[str], people: set[str], per_person: int) -> list[dict]:
    """Up to per_person photos of each person in people that are in no gallery, the first by name."""
    chosen, count = [], {}
    for row in sorted(raw_rows, key=lambda r: (r["identity"], r["image_path"])):
        name = row["identity"]
        if name in people and photo_key(row["image_path"]) not in used and count.get(name, 0) < per_person:
            chosen.append(row)
            count[name] = count.get(name, 0) + 1
    return chosen


def person_ranks(query: np.ndarray, query_ids, embeddings: np.ndarray, identities):
    """Rank of the right person for each query, with each person scored by their best photo.

    Returns (ranks, score of the right person, name of the person on place 1).
    Rank = 1 + number of people with a higher score.
    """
    names, inverse = np.unique(np.asarray(identities), return_inverse=True)
    missing = sorted(set(query_ids) - set(names))
    if missing:
        raise ValueError(f"people not in the gallery: {', '.join(missing)}")
    # sort the photos by person, so one reduceat gives the best photo of each person
    order = np.argsort(inverse, kind="stable")
    starts = np.searchsorted(inverse[order], np.arange(len(names)))
    best = np.maximum.reduceat(query @ embeddings[order].T, starts, axis=1)  # (queries, people)
    right = best[np.arange(len(query)), np.searchsorted(names, query_ids)]
    ranks = 1 + (best > right[:, None]).sum(axis=1)
    return ranks, right, names[best.argmax(axis=1)]


def scores(ranks: np.ndarray) -> dict:
    return {"top1": f"{np.mean(ranks == 1) * 100:.2f}", "top5": f"{np.mean(ranks <= 5) * 100:.2f}",
            "mrr": f"{np.mean(1 / ranks):.3f}"}


def align_photos(rows, raw_dir: Path, device: str):
    """Aligned faces of the rows (once, for both models), the rows with a face, and the number without."""
    faces, kept = [], []
    for row in rows:
        face = detect_and_align(load_image(raw_dir / row["image_path"]), device=device)
        if face is not None:
            faces.append(face)
            kept.append(row)
    return faces, kept, len(rows) - len(kept)


def embed_all(model_name: str, faces, device: str) -> np.ndarray:
    load, embed = MODELS[model_name]
    model = load(device)
    return np.concatenate([embed(model, np.stack(faces[start:start + BATCH]), device)
                           for start in range(0, len(faces), BATCH)])


def save_table(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    galleries = {"celeb": (args.celeb_gallery_dir, args.celeb_aligned_dir),
                 "big": (args.big_gallery_dir, args.big_aligned_dir)}
    try:
        # a photo in any gallery of any model is never a query
        used = set().union(*(gallery_keys(gallery_dir / f"{name}.npz", aligned_dir)
                             for gallery_dir, aligned_dir in galleries.values() for name in args.models))
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"error: {error}")
    people = set(np.load(args.celeb_gallery_dir / f"{args.models[0]}.npz")["identities"])
    rows = query_rows(read_csv(args.raw_dir / "meta.csv"), used, people, args.per_person)
    if not rows:
        raise SystemExit(f"error: no photos in {args.raw_dir} outside the galleries")

    faces, kept, no_face = align_photos(rows, args.raw_dir, args.device)
    query_ids = [row["identity"] for row in kept]
    print(f"{len(rows)} photos outside the galleries, {len(set(r['identity'] for r in rows))} people, "
          f"no face found in {no_face}")
    if not kept:
        raise SystemExit("error: no face found in any photo")

    table = []
    for model_name in args.models:
        query = embed_all(model_name, faces, args.device)
        for gallery, (gallery_dir, _) in galleries.items():
            data = np.load(gallery_dir / f"{model_name}.npz")
            try:
                ranks, right, first = person_ranks(query, query_ids, data["embeddings"], data["identities"])
            except ValueError as error:
                raise SystemExit(f"error: {gallery} gallery: {error}")
            table.append({"gallery": gallery, "model": model_name, "people": len(set(query_ids)),
                          "photos": len(query_ids), **scores(ranks),
                          "gallery_people": len(set(data["identities"])), "no_face": no_face})
            near = [row["image_path"] for row, score in zip(kept, right) if score >= NEAR_COPY]
            print(f"{gallery} {model_name}: {len(near)} photos with cosine >= {NEAR_COPY} "
                  f"to their own gallery photos" + (f" ({', '.join(near[:5])})" if near else ""))
            if gallery == "big" and model_name == "pretrained":
                # a miss here could also be the same person under another name
                for row, rank, name in zip(kept, ranks, first):
                    if rank > 1:
                        print(f"  miss: {row['image_path']} -> {name} (right person on place {rank})")

    save_table(table, args.out)
    for row in table:
        print(", ".join(f"{key} {value}" for key, value in row.items()))
    print("saved", args.out)


if __name__ == "__main__":
    main()
