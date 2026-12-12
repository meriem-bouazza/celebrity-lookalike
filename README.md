# Celebrity Look-Alike

Finds the celebrities whose faces are closest to yours. A neural network turns each face into an embedding (a vector), and a webcam demo shows your "celebrity twin" and three more look-alikes from 119 well-known people.

University project for *Advances in Intelligent Systems* by Meriem Bouazza and Melina Tsigka.

## Research question

When only a few photos per person are available, does ArcFace give better face embeddings than plain classification training with cross-entropy?

Our first assumption: ArcFace is better with few photos, and the gap shrinks with more photos. We test this and adjust the hypothesis as we learn more.

## Approach

1. Detect and align the face (MTCNN)
2. Compute an embedding with a ResNet (ImageNet weights, fine-tuned on faces)
3. Compare it with the gallery using cosine similarity
4. Show the most similar people

We train the same network on the same data twice and only change the loss (cross-entropy vs. ArcFace). Training and test people are split by person, so the test set contains people the model has not seen.

There is no single correct answer for "looks similar", so we measure whether the system finds other photos of the same person (top-1 and top-5). Whether the look-alikes are plausible is only checked on examples.

## Status and results

Done: dataset statistics, split by person, face detection and alignment, evaluation (top-1 and top-5), the baseline without training, training with cross-entropy and ArcFace (24 runs), ArcFace with its own settings, the final numbers on the test people, an error analysis with CelebA attributes, and the Gradio demo with both models, the celebrity gallery and the big gallery. In progress: the poster and the paper. The results and all decisions are in `docs/decisions.md`.

**First result (20 epochs for both, ArcFace margin 0.5):** the hypothesis is not supported. ArcFace is not clearly better with few photos, and the gap does not get smaller with more photos. Most differences in Top 1 are smaller than the spread over the 3 seeds.

**Second result (ArcFace with its own settings: 10 epochs, margin 0.5, chosen on the validation people only):** ArcFace is worse than cross-entropy with N = 2, 5 and 10 and better with N = 20. For every N the seed ranges of the two do not overlap. So ArcFace helped with many photos per person, not with few. Cross-entropy was not tuned, so this comparison favors ArcFace a bit.

Top 1 on the test people (1000 people, 9964 photos, mean of 3 seeds):

| N (training photos per person) | Cross-entropy | ArcFace, same settings | ArcFace, own settings |
|---|---|---|---|
| 2 | 16.0 % | 16.6 % | 14.6 % |
| 5 | 30.0 % | 28.3 % | 25.3 % |
| 10 | 48.5 % | 49.1 % | 46.5 % |
| 20 | 63.8 % | 64.4 % | 66.8 % |

The ImageNet network without training on faces has 12.2 %. All numbers with Top 5 and the spread over the seeds are in `results/tables/summary.csv` and `results/tables/summary_arcface_own.csv` (rows "test"), the plots in `results/figures/results_test.png` and `results/figures/results_test_tuned.png`.

Demo: on 589 photos that are in no gallery, of the 119 people in the celebrity gallery, the ready-made face model finds the right person first in the celebrity gallery for 97.1 % of the photos, our model for 59.8 % (`results/celeb_check.md`, #104; after the gallery fix #123). The demo shows a look-alike scale (0 % = like two strangers, 100 % = like two very similar photos of the same person) instead of the raw cosine score (#103).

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

Dataset statistics are in `results/`. We may never show CelebA photos outside our team, and no LFW or Pins photos go into Git. The licenses and what they allow are in `docs/decisions.md`, entries "2026-11-03: Dataset licenses" and "2026-11-17: New demo gallery with well-known celebrities".

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

The last line installs our package (`src/whoisit`), so that `python -m whoisit...` works from the repo folder.

Tested with Python 3.11 on Windows and in the GPU container (Linux). The container setup (conda-forge, steps) is described in `docs/decisions.md`, entry "2026-10-30: Python environment".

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

The demo (for the KI-Con) is a simple flow with two screens, in simple German or simple English (#128). It opens in German; a small switch "DE | EN" in the header, right of "Your photo is not saved", changes all texts on both screens at once (also the page title, the face guide, the notes and the screen reader labels). A switch keeps the result on screen, the model and the face points, and does not search again; "Try again" keeps the language, a reload starts in German again. Gradio's own small texts stay in English. The English texts are quoted below. 1. Start: one column, centered in the window below the header, that fits on one screen without scrolling (1366 x 768 and 1920 x 1080; on a phone it stacks): a small title "Who is it?" in the header, "Which celebrity do you look like?" and what the demo does, the webcam preview (as big as the window allows; it fills a rounded box with a dashed face-shaped oval in the middle and the label "Put your face here" above it; it starts when the page opens, the browser asks for the camera once), a big "Take a photo" button with a small "or upload a photo" next to it, and at the bottom a short guide in three steps, each with a small icon: "1 Take a photo", "2 See your celebrity twin and pick one", "3 Take a selfie with your celebrity" (not clickable; a note like "No face found" takes its place). "Take a photo" counts down 3 - 2 - 1 on the preview, then takes the photo and opens the result. If no face is found (in a photo or an upload), the demo stays on the start screen and says "No face found. Try again with your face in the middle." There is no live mode any more: it froze after it found a face, so the KI-Con uses a photo. 2. Result: your photo and your celebrity twin side by side, the same size, with the % circle between them, the twin's name below and the places 2 to 4 of the same gallery next to it (sorted by %, so the twin always has the highest %). A tap on one of them (mouse or keyboard) puts that person in the twin's place, and the twin goes into the list. "Try again" goes back to the start screen with the camera ready, "What does our own model say?" switches to our model (if `data/gallery/ours.npz` exists) and back; one search finds the results of both, so the button only changes what is shown. "Show face points" draws the face points on the result screen. A camera photo is only kept in memory, never saved to disk; an uploaded photo is deleted when the next photo comes in (at the latest after 10 minutes), and Gradio's run history in the browser is off. The camera works in every browser that allows webcams for the page (Edge, Chrome, Firefox); it needs `localhost` or HTTPS. Without a webcam, use "or upload a photo". The look-alikes are shown as their original photos (`source_path` in the `meta.csv` of the aligned folder, read from the repo folder or from `data/celeb_raw/`), so start the demo from the repo folder. If an original is missing, the demo shows the 112 x 112 crop instead. The matching always uses the crops.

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

```
python app/app.py --gallery-dir data/gallery/celeb --aligned-dir data/aligned/celeb
```

Without the options the demo uses the LFW gallery. The twin is the top 1 from `--gallery-dir` and the three other look-alikes are its #2 to #4; under the twin the demo says "among 119 well-known celebrities" (the number of people in `--gallery-dir`). The big gallery (`data/gallery/big/`) is not shown on the page any more; the demo only reads its look-alike scale (`--big-gallery-dir`, see below). Add `--device cuda` to use the GPU.

The demo (for the KI-Con) is a simple flow with two screens, in simple German or simple English (#128). It opens in German; a small switch "DE | EN" in the header, right of "Your photo is not saved", changes all texts on both screens at once (also the page title, the face guide, the notes and the screen reader labels). A switch keeps the result on screen, the model and the face points, and does not search again; "Try again" keeps the language, a reload starts in German again. Gradio's own small texts stay in English. The English texts are quoted below. 1. Start: one column, centered in the window below the header, that fits on one screen without scrolling (1366 x 768 and 1920 x 1080; on a phone it stacks): a small title "Who is it?" in the header, "Which celebrity do you look like?" and what the demo does, the webcam preview (as big as the window allows; it fills a rounded box with a dashed face-shaped oval in the middle and the label "Put your face here" above it; it starts when the page opens, the browser asks for the camera once), a big "Take a photo" button with a small "or upload a photo" next to it, and at the bottom a short guide in three steps, each with a small icon: "1 Take a photo", "2 See your celebrity twin and pick one", "3 Take a selfie with your celebrity" (not clickable; a note like "No face found" takes its place). "Take a photo" counts down 3 - 2 - 1 on the preview, then takes the photo and opens the result. If no face is found (in a photo or an upload), the demo stays on the start screen and says "No face found. Try again with your face in the middle." There is no live mode any more: it froze after it found a face, so the KI-Con uses a photo. 2. Result: your photo and your celebrity twin side by side, the same size, with the % circle between them, the twin's name below and the places 2 to 4 of the same gallery next to it (sorted by %, so the twin always has the highest %). A tap on one of them (mouse or keyboard) puts that person in the twin's place, and the twin goes into the list. "Try again" goes back to the start screen with the camera ready, "What does our own model say?" switches to our model (if `ours.npz` in every gallery folder it uses exists) and back; one search finds the results of both, so the button only changes what is shown. "Show face points" draws the face points on the result screen. A camera photo is only kept in memory, never saved to disk; an uploaded photo is deleted when the next photo comes in (at the latest after 10 minutes), and Gradio's run history in the browser is off. The camera works in every browser that allows webcams for the page (Edge, Chrome, Firefox); it needs `localhost` or HTTPS. Without a webcam, use "or upload a photo". The look-alikes are shown as their original photos (`source_path` in the `meta.csv` of the aligned folder, read from the repo folder or from `data/celeb_raw/`), so start the demo from the repo folder. If an original is missing, the demo shows the 112 x 112 crop instead. The matching always uses the crops.

Each look-alike shows a %: 0 % = the median score of two strangers, 100 % = the 90th percentile of two photos of the same person, in between on a straight line, and clipped to 0 to 100. The score of a person is the cosine similarity of your photo with their best single gallery photo. The demo uses one scale per model, the scale of the big gallery (`data/gallery/big/<model>_scale.json`), so the % values are the same as before the big gallery was taken off the page. Without that file, the demo shows the raw score. The scale is a guide, not a probability: it comes from pairs of gallery photos, and your photo is not a gallery photo.

## Limitations

- CelebA and LFW are not representative (mostly celebrities and public figures, skewed in age, gender and skin tone).
- In our error analysis, photos of men are found again more often than photos of women (see `docs/decisions.md`, "Error analysis with the attributes").
- Only 3 seeds per result, and the GPU does not give exactly the same numbers for the same seed (about 1 point). Small differences can be chance. The ArcFace setting was chosen with one seed, so the choice between these close settings is mostly chance.
- Cross-entropy was not tuned. Only ArcFace got its own settings, so the second comparison favors ArcFace a bit.
- The demo galleries are small and one-sided. Most of the 119 well-known people come from Pins, which has mostly young, western actors. The other 1628 people in the big gallery come from LFW, and their photos are about 20 years old.
- The demo checks (#104) use photos from the same sources as the gallery (Pins and LFW), often from the same photo series. So their Top 1 is probably a bit too high for visitor photos.
- The demo runs locally and does not store visitor photos.
- Similarity scores are cosine similarities, not probabilities.

## References

1. Schroff, Kalenichenko, Philbin: FaceNet: A Unified Embedding for Face Recognition and Clustering. CVPR 2015.
2. Deng, Guo, Xue, Zafeiriou: ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019.
3. Kaya, Bilge: Deep Metric Learning: A Survey. Symmetry 11(9), 2019.
4. Zhang, Zhang, Li, Qiao: Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks. IEEE Signal Processing Letters 23(10), 2016.
5. He, Zhang, Ren, Sun: Deep Residual Learning for Image Recognition. CVPR 2016.
6. Liu, Luo, Wang, Tang: Deep Learning Face Attributes in the Wild. ICCV 2015. (CelebA)
7. Huang, Ramesh, Berg, Learned-Miller: Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments. Technical Report 07-49, University of Massachusetts, Amherst, 2007. (LFW)
8. Pins Face Recognition dataset, Kaggle (user hereisburak): https://www.kaggle.com/datasets/hereisburak/pins-face-recognition
9. Cao, Shen, Xie, Parkhi, Zisserman: VGGFace2: A Dataset for Recognising Faces across Pose and Age. IEEE International Conference on Automatic Face and Gesture Recognition (FG) 2018.
10. van der Maaten, Hinton: Visualizing Data using t-SNE. Journal of Machine Learning Research 9, 2008.
11. facenet-pytorch (Tim Esler): https://github.com/timesler/facenet-pytorch. The weights of the ready-made model were ported from David Sandberg's facenet: https://github.com/davidsandberg/facenet.

Libraries, pre-trained models and datasets are from others. The training setup, the comparison, the evaluation and the demo were designed by us (see "Use of AI tools").

## Use of AI tools

We used Claude (Anthropic) and Claude Code as helpers, for texts (exposé, plan, README, decision log) and for writing and testing code. We planned every step ourselves, reviewed and ran all code, and made the decisions about the experiments, the settings and the interpretation of the results. This section lists what AI helped with, and we update it when that changes.

## License

MIT for our code (see `LICENSE`). Datasets and pre-trained models have their own terms.
