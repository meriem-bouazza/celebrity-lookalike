"""Make one aligned folder for the big demo gallery: all LFW people with 2+ photos plus the celebrity gallery.

Input are two outputs of ``whoisit.data.preprocess``: data/aligned/lfw and data/aligned/celeb.
Every person is in the big gallery only once. If a name is in both, we take the celebrity version.
Likely CelebA training people are left out of both: the names in results/overlap_lfw_celeba.txt
(from scripts/overlap.py) and in configs/celeb_gallery_exclude.txt.
We keep the same photos as the gallery (``select_gallery``: 2+ photos, the first 5) and copy only
these to data/aligned/big/images/<name>/<file>.jpg, with data/aligned/big/meta.csv.

Example:
    python -m whoisit.data.big_gallery
    python -m whoisit.gallery --aligned-dir data/aligned/big --out data/gallery/big/pretrained.npz
    python -m whoisit.gallery --model ours --aligned-dir data/aligned/big --out data/gallery/big/ours.npz
The demo reads data/gallery/big and data/aligned/big by default (app/app.py, --big-gallery-dir).
"""
import argparse
import csv
import shutil
from pathlib import Path

from whoisit.data.celeb_meta import check_unique
from whoisit.data.preprocess import META_COLUMNS
from whoisit.gallery import select_gallery

LFW_DIR = Path("data/aligned/lfw")
CELEB_DIR = Path("data/aligned/celeb")
OVERLAP = Path("results/overlap_lfw_celeba.txt")
EXCLUDE = Path("configs/celeb_gallery_exclude.txt")
OUT_DIR = Path("data/aligned/big")
GALLERY_DIR = Path("data/gallery/big")  # where gallery.py should write pretrained.npz and ours.npz
REPORT_HEADER = "celeba_id,lfw_name,similarity"


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--lfw-dir", type=Path, default=LFW_DIR, help="aligned LFW (output of preprocess)")
    parser.add_argument("--celeb-dir", type=Path, default=CELEB_DIR, help="aligned celebrity gallery")
    parser.add_argument("--overlap", type=Path, default=OVERLAP, help="report of scripts/overlap.py")
    parser.add_argument("--exclude", type=Path, default=EXCLUDE, help="names to leave out, one per line")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args(argv)


def read_meta(aligned_dir):
    path = aligned_dir / "meta.csv"
    if not path.exists():
        raise ValueError(f"{path} not found")
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def overlap_names(path):
    # the names are the second column of the lines after the header line
    lines = path.read_text(encoding="utf-8").splitlines()
    if REPORT_HEADER not in lines:
        raise ValueError(f"no line '{REPORT_HEADER}' in {path}")
    rows = lines[lines.index(REPORT_HEADER) + 1:]
    return {line.split(",")[1] for line in rows if line.strip()}


def exclude_names(path):
    # one name per line; lines with # are comments
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.strip().startswith("#")]
    check_unique(names)
    return set(names)


def merge(lfw_rows, celeb_rows, exclude):
    # returns all rows with a "source" column, every name from one source only
    celeb_names = {row["identity"] for row in celeb_rows}
    rows = [{**row, "source": "celeb"} for row in celeb_rows]
    rows += [{**row, "source": "lfw"} for row in lfw_rows if row["identity"] not in celeb_names]
    return [row for row in rows if row["identity"] not in exclude]


def main(argv=None):
    args = parse_args(argv)
    # a new run starts empty, so no old photos stay in the folder by mistake
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"error: {args.out_dir} is not empty, delete it first")
    try:
        lfw_rows, celeb_rows = read_meta(args.lfw_dir), read_meta(args.celeb_dir)
        exclude = overlap_names(args.overlap) | exclude_names(args.exclude)
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}")

    rows = select_gallery(merge(lfw_rows, celeb_rows, exclude))
    source_dirs = {"lfw": args.lfw_dir, "celeb": args.celeb_dir}
    for row in rows:
        target = args.out_dir / row["image_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_dirs[row["source"]] / row["image_path"], target)
    with open(args.out_dir / "meta.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[*META_COLUMNS, "source"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    celeb_names = {row["identity"] for row in celeb_rows}
    lfw_names = {row["identity"] for row in lfw_rows} - celeb_names
    print(f"in both, celebrity version used: {len({row['identity'] for row in lfw_rows} & celeb_names)} people")
    print(f"left out as likely CelebA training people: celeb {len(celeb_names & exclude)}, "
          f"lfw {len(lfw_names & exclude)} people ({len(exclude)} names in {args.overlap} and {args.exclude})")
    for source in ("celeb", "lfw"):
        chosen = [row for row in rows if row["source"] == source]
        print(f"{source}: {len({row['identity'] for row in chosen})} people, {len(chosen)} photos")
    print(f"total: {len({row['identity'] for row in rows})} people, {len(rows)} photos")
    print("saved", args.out_dir / "meta.csv")


if __name__ == "__main__":
    main()
