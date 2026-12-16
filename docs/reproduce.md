# Reproduce the project

All steps in detail: setup, data, every command from the alignment to the demo, and the results in detail. Run all commands from the repo folder. The short version is in the [README](../README.md); how the demo works is in [demo.md](demo.md).

Contents:

1. [Setup](#setup)
2. [Data](#data)
3. [Run](#run): steps 1 to 8
4. [Results in detail](#results-in-detail)

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

The last line installs our package (`src/whoisit`), so that `python -m whoisit...` works from the repo folder.

Tested with Python 3.11 on Windows and in the GPU container (Linux). The container setup (conda-forge, steps) is described in `docs/decisions.md`, entry "2026-10-30: Python environment".

## Data

No photos are stored in this repository.

- Training and evaluation: CelebA (aligned images, `identity_CelebA.txt`, `list_attr_celeba.txt`)
- Demo galleries: LFW (people with at least 2 images), a gallery with 119 well-known celebrities from the Pins Face Recognition dataset (Kaggle) plus 34 LFW people, and a big gallery with these 119 people plus all other LFW people with at least 2 images (see "Run")

Put the CelebA files here:

```
data/celeba/img_align_celeba/
data/celeba/identity_CelebA.txt
data/celeba/list_attr_celeba.txt
```

LFW is downloaded by a script. It lands in `data/sklearn/lfw_home/lfw_funneled/`, and the script writes the list of images to `data/lfw_meta.csv`:

```
python scripts/download_lfw.py
```

Dataset statistics are in `results/`. We may never show CelebA photos outside our team, and no LFW or Pins photos go into Git. The licenses and what they allow are in [decisions.md](decisions.md), entries "2026-11-03: Dataset licenses" and "2026-11-17: New demo gallery with well-known celebrities".

## Run

Tests (the tests that need real faces are skipped if LFW is missing):

```
python -m pytest
```

The steps below are in the order you need them. Steps that need CelebA or the checkpoints of all runs run in the GPU container. All other steps run on a laptop: the results of every run (`result.json`, `test.json`) and the tables are in the repo. The checkpoints stay in the container; only the one for the demo (ArcFace, N = 20, seed 42) is copied to the laptop by hand. In the container, run `conda activate lookalike` in every new terminal. If the training is very slow on the shared server, set `OMP_NUM_THREADS=8` first.

| Step | Where |
|---|---|
| 1. LFW: download and align | laptop |
| 1. CelebA: split, align, baseline | container |
| 2. Training | container |
| 3. Test numbers | container |
| 4. Tables | laptop |
| 5. Error analysis | container |
| 6. Figures | laptop (t-SNE picture: container) |
| 7. Galleries, look-alike scale, check | see there |
| 8. Demo | laptop |

### 1. Data and alignment

LFW (laptop):

```
python scripts/download_lfw.py
python -m whoisit.data.preprocess --metadata data/lfw_meta.csv --out-dir data/aligned/lfw
```

CelebA (container): split the people into train, validation and test (files in `splits/`), write the list of photos to align, align them, then align the test photos and compute the baseline without training (`results/baseline_imagenet.txt`, aligned test photos in `data/aligned/celeba_test`). The alignment takes long, so we ran it in the background with `nohup` and a log file:

```
python -m whoisit.data.splits
python -m whoisit.data.celeba_meta
python -m whoisit.data.preprocess --metadata data/celeba_meta.csv --image-root data/celeba/img_align_celeba --out-dir data/aligned/celeba --device cuda
python scripts/baseline.py --device cuda
```

### 2. Training (container)

The 24 runs (2 losses, N = 2, 5, 10, 20, seeds 42, 43, 44). Each run writes `results/runs/<loss>_n<N>_seed<S>_ep20/result.json`. The GPU is used when there is one, `train` has no `--device` option.

```
for loss in ce arcface; do for n in 2 5 10 20; do for seed in 42 43 44; do
  python -m whoisit.train --loss $loss --n $n --seed $seed --epochs 20
done; done; done
```

ArcFace with its own settings, with the rules in `docs/decisions.md` ("2026-11-17: Rules for ArcFace with its own settings"). First the tuning runs with seed 42 and N = 2 and 20, for 10 epochs with margin 0.5 (`m0.5_ep10`), 20 epochs with margin 0.3 (`m0.3_ep20`) and 10 epochs with margin 0.3 (`m0.3_ep10`), for example:

```
python -m whoisit.train --loss arcface --n 2 --seed 42 --epochs 10 --margin 0.5 --runs-dir results/tuning/m0.5_ep10
```

Then pick the setting (validation numbers only), and run the chosen one (10 epochs, margin 0.5) for all N and seeds. Runs that already exist are skipped.

```
python -m whoisit.pick_setting results/runs results/tuning/m0.5_ep10 results/tuning/m0.3_ep20 results/tuning/m0.3_ep10
for n in 2 5 10 20; do for seed in 42 43 44; do
  python -m whoisit.train --loss arcface --n $n --seed $seed --epochs 10 --margin 0.5 --runs-dir results/tuning/m0.5_ep10
done; done
```

### 3. Test numbers (container)

Each model goes to the test people once, with the model from the last epoch (`test.json` in each run folder). Only these two folders, not the other tuning settings:

```
python -m whoisit.final_eval
python -m whoisit.final_eval --runs-dir results/tuning/m0.5_ep10
```

### 4. Tables (laptop)

Mean, lowest and highest value over the seeds, for validation and test:

```
python -m whoisit.summarize
python -m whoisit.summarize --runs-dir results/tuning/m0.5_ep10 --out results/tables/summary_arcface_own.csv
```

### 5. Error analysis (container)

How many test photos have each attribute (`results/tables/test_attributes.csv`), then Top 1 with and without each attribute for every run (`results/tables/error_analysis.csv` and `error_analysis_runs.csv`):

```
python -m whoisit.attributes
python -m whoisit.error_analysis
```

Do the look-alikes share more of the 40 attributes than a random other person (#110)? The twin is the most similar photo of another test person. A second comparison uses a random other person of the same sex. Results in `results/tables/twin_attributes.csv` and `twin_attributes_runs.csv`, for ArcFace with its own settings in `twin_attributes_arcface_own.csv` and `twin_attributes_runs_arcface_own.csv`:

```
python -m whoisit.twin_attributes
python -m whoisit.twin_attributes --runs-dir results/tuning/m0.5_ep10 --out-runs results/tables/twin_attributes_runs_arcface_own.csv --out results/tables/twin_attributes_arcface_own.csv
```

### 6. Figures

On a laptop, from the tables and the `result.json` files (all go to `results/figures/`):

```
python -m whoisit.plot
python -m whoisit.plot --split test
python -m whoisit.plot --tuned results/tables/summary_arcface_own.csv --out results/figures/results_val_tuned.png
python -m whoisit.plot --split test --tuned results/tables/summary_arcface_own.csv --out results/figures/results_test_tuned.png
python -m whoisit.plot_curves
python -m whoisit.plot_errors
```

The t-SNE picture of the embeddings needs the checkpoints, so it runs in the container:

```
python -m whoisit.plot_embeddings
```

### 7. Demo galleries

LFW gallery with the ready-made face model, then the top 3 look-alikes for one photo:

```
python -m whoisit.gallery --aligned-dir data/aligned/lfw --out data/gallery/pretrained.npz
python -m whoisit.gallery --out data/gallery/pretrained.npz --photo me.jpg
```

With our own trained model (ArcFace, N = 20, seed 42): copy its checkpoint from the container to `results/runs/arcface_n20_seed42_ep20/checkpoints/model.pt`, then:

```
python -m whoisit.gallery --model ours
```

New demo gallery with well-known celebrities: 85 people from the Pins Face Recognition dataset (Kaggle) and 34 well-known people from LFW, without people who are likely CelebA training people (see `docs/decisions.md`). The lists are in `configs/`.

`scripts/overlap.py` finds gallery people who are likely CelebA training people: it compares the mean embedding of each gallery person with that of each CelebA training person (5 photos each, ready-made model) and reports pairs with a cosine similarity of at least 0.8 (`--threshold`). It needs CelebA, so it runs in the container. With the defaults it checks the LFW gallery (`data/gallery/pretrained.npz`) and writes `results/overlap_lfw_celeba.txt`; we ran it with `--gallery` and `--out` for the celebrity gallery. The names it found are in `configs/celeb_gallery_exclude.txt`, which `celeb_meta` and `big_gallery` leave out (`big_gallery` also reads `results/overlap_lfw_celeba.txt`). The results are in the repo, so you only need it for a new gallery:

```
python scripts/overlap.py --device cuda
```

1. Download the Pins dataset from https://www.kaggle.com/datasets/hereisburak/pins-face-recognition and unzip it to `data/pins/` (the photos are then in `data/pins/105_classes_pins_dataset/`). LFW must be in `data/sklearn/lfw_home/lfw_funneled/` (`python scripts/download_lfw.py`).
2. Pick the photos. This copies 10 photos per person to `data/celeb_raw/` and writes `data/celeb_raw/meta.csv`. It skips the photos in `configs/celeb_gallery_bad_photos.txt` (wrong face of a group photo, wrong label, face hard to see; found with step 7 and checked by hand, #123), so the next photo of that person is taken. A line in that list is `<name>/<file>.jpg` as in `data/celeb_raw/`, with a `#` comment for the reason; a photo that does not exist is an error:

```
python -m whoisit.data.celeb_meta
```

3. Align the photos and build the galleries for both models. We first did this in the container (after uploading `data/celeb_raw`); after the gallery fix (#123) we built everything again on a laptop, with the same commands without `--device cuda`:

```
python -m whoisit.data.preprocess --metadata data/celeb_raw/meta.csv --image-root data/celeb_raw --out-dir data/aligned/celeb --device cuda
python -m whoisit.gallery --aligned-dir data/aligned/celeb --out data/gallery/celeb/pretrained.npz --device cuda
python -m whoisit.gallery --model ours --aligned-dir data/aligned/celeb --out data/gallery/celeb/ours.npz --device cuda
```

4. Big gallery (#83): all LFW people with at least 2 photos plus the 119 people of the celebrity gallery, up to 5 photos each. We first built it in the container, after the gallery fix (#123) on a laptop. It needs `data/aligned/lfw` and `data/aligned/celeb`:

```
python -m whoisit.data.big_gallery
python -m whoisit.gallery --aligned-dir data/aligned/big --out data/gallery/big/pretrained.npz
python -m whoisit.gallery --model ours --aligned-dir data/aligned/big --out data/gallery/big/ours.npz
```

5. Look-alike scale (#103): a raw score like 0.38 is not "38 % similar". For two different people it is already high, and the two models use different scales. This command takes all pairs of photos in each gallery and saves the scale next to the gallery (`data/gallery/<gallery>/<model>_scale.json`): the median score of two different people ("strangers") and the 90th percentile of the scores of two photos of the same person. It also writes `results/tables/score_distribution.csv` and `results/figures/score_distribution.png`. It only reads the galleries and needs no model:

```
python -m whoisit.score_distribution
```

6. Check with celebrity photos that are not in the gallery (#104): for each person in the celebrity gallery, up to 5 photos from `data/celeb_raw/` that are in no gallery go through the same steps as in the demo (alignment, embedding, best photo per person). This gives Top 1, Top 5 and MRR for both models and both galleries in `results/tables/celeb_check.csv`. It needs both galleries and our checkpoint, and runs on a laptop:

```
python -m whoisit.celeb_check
```

7. Check the gallery for wrong faces (#123): for every aligned photo of the 119 people (up to 10 each, so also the photos that come in when one is left out), MTCNN counts the faces in the original photo (probability at least 0.9), and the ready-made model compares the crop with the mean of the person's other photos. A photo whose cosine is at least 0.25 below the person's usual value is flagged (`wrong_face` with 2 or more faces, `other_person` with one face); `several_faces` is only a note. The table `results/tables/gallery_check.csv` also has the closest other gallery person. It runs on a laptop (about 12 minutes, mostly MTCNN). Flagged photos are checked by hand; the bad ones go into `configs/celeb_gallery_bad_photos.txt`, then steps 2 to 6 run again:

```
python -m whoisit.data.check_gallery
```

### 8. Demo (laptop)

Start the demo in a terminal in the repo folder:

```
.venv\Scripts\activate
python app/app.py --gallery-dir data/gallery/celeb --aligned-dir data/aligned/celeb
```

Then open http://127.0.0.1:7860 in the browser. To stop the demo, press `Ctrl+C` in the terminal.

Without the options the demo uses the LFW gallery. The twin is the top 1 from `--gallery-dir` and the three other look-alikes are its #2 to #4; under the twin the demo says "among 119 well-known celebrities" (the number of people in `--gallery-dir`). The big gallery (`data/gallery/big/`) is not shown on the page any more; the demo only reads its look-alike scale (`--big-gallery-dir`, see [demo.md](demo.md#look-alike-scale)). Add `--device cuda` to use the GPU.

What the demo shows and how it works: [demo.md](demo.md).

## Results in detail

Done: dataset statistics, split by person, face detection and alignment, evaluation (top-1 and top-5), the baseline without training, training with cross-entropy and ArcFace (24 runs), ArcFace with its own settings, the final numbers on the test people, an error analysis with CelebA attributes, and the Gradio demo with both models, the celebrity gallery and the big gallery. The results and all decisions are in [decisions.md](decisions.md).

**First result (20 epochs for both, ArcFace margin 0.5):** the hypothesis is not supported. ArcFace is not clearly better with few photos, and the gap does not get smaller with more photos. Most differences in Top 1 are smaller than the spread over the 3 seeds.

**Second result (ArcFace with its own settings: 10 epochs, margin 0.5, chosen on the validation people only):** ArcFace is worse than cross-entropy with N = 2, 5 and 10 and better with N = 20. For every N the seed ranges of the two do not overlap. So ArcFace helped with many photos per person, not with few. Cross-entropy was not tuned, so this comparison favors ArcFace a bit.

The ImageNet network without training on faces has 12.2 %. All numbers with Top 5 and the spread over the seeds are in `results/tables/summary.csv` and `results/tables/summary_arcface_own.csv` (rows "test"), the plots in `results/figures/results_test.png` and `results/figures/results_test_tuned.png`.

Demo: on 589 photos that are in no gallery, of the 119 people in the celebrity gallery, the ready-made face model finds the right person first in the celebrity gallery for 97.1 % of the photos, our model for 59.8 % (`results/celeb_check.md`, #104; after the gallery fix #123). The demo shows a look-alike scale (0 % = like two strangers, 100 % = like two very similar photos of the same person) instead of the raw cosine score (#103).
