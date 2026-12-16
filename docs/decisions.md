# Decisions

One entry per decision. Newest at the end.

Template:

```
## YYYY-MM-DD: <decision>
- Decision:
- Why:
- Numbers:
- Alternatives:
- Risks:
- Who:
```

## 2026-10-29: Datasets

- Decision: We use CelebA for training and testing. We use LFW for the demo gallery.
- Why: CelebA has many photos per person, but no names. LFW has names, but most people have only 1 or 2 photos.
- Numbers (from `results/celeba_counts.txt` and `results/lfw_counts.txt`):

  | | CelebA | LFW |
  |---|---|---|
  | photos | 202599 | 13233 |
  | people | 10177 | 5749 |
  | mean photos per person | 19.9 | 2.3 |
  | most photos of one person | 35 | 530 |
  | people with 2 or more photos | 10133 | 1680 |
  | people with 5 or more photos | 9343 | 423 |
  | people with 20 or more photos | 6348 | 62 |

  The LFW mean is 13233 / 5749. It is not in the result file.
- Gallery: LFW people with at least 2 photos, up to 5 photos per person.
- Source: LFW comes from the figshare copy that scikit-learn uses (https://ndownloader.figshare.com/files/5976018). The UMass page did not work on 2026-10-29.
- Licenses: see "2026-11-03: Dataset licenses" below.
- Alternatives: VGGFace2 (license unclear). Small celebrity datasets from Kaggle.
- Risks:
  - Some LFW people may also be in CelebA. We cannot check by name, because CelebA has no names.
  - CelebA photos are already cropped. LFW photos are not.
  - Both datasets are not a fair sample of all people.
- Who: Meriem, Melina

## 2026-10-30: Python environment

- Decision: We use Python 3.11 and fixed package versions in `requirements.txt` (for example torch 2.2.2 and numpy 1.26.4).
- Why: The face detector (MTCNN from facenet-pytorch) only works with these older versions. The container has Python 3.13, which does not work with torch 2.2.2. So we use our own environment.
- Numbers: `scripts/check_env.py` runs on the GPU and finishes without errors.
- How to set it up in the container:

      conda create -n lookalike -c conda-forge --override-channels python=3.11 -y
      conda activate lookalike
      conda install -c conda-forge --override-channels pip -y
      python -m pip install -r requirements.txt
      python scripts/check_env.py

  Use conda-forge only (the normal channel asks to accept the Anaconda terms). Run `conda activate lookalike` in every new terminal.
- Alternatives: Newer packages with a different face detector.
- Risks:
  - The versions are old.
  - A new package can change numpy and break things. Check the numpy version after every install.
- Who: Meriem, Melina

## 2026-10-30: Where we work

- Decision: We write code on the laptop and push from there. The container only runs the code. The datasets are uploaded by hand and never go into Git.
- Why: The container has no Git login and runs out after some time. Changes made there cannot be pushed.
- Numbers: The GPU is an NVIDIA RTX 4070 Ti SUPER with 16 GB, shared by both of us. The container shows 96 CPU cores and 54 GB RAM, with no limit set.
- Alternatives: Colab or Kaggle
- Risks:
  - The container runs out. Copy results to a laptop before that.
  - We share one GPU. Only one training at a time.
- Who: Meriem, Melina

## 2026-10-31: Experiment setup

- Decision: We train the same network two times, once with cross-entropy and once with ArcFace. Then we compare them with 2, 5, 10 and 20 photos per person.
- Why: We want to know if ArcFace helps when we only have a few photos per person.
- Numbers:
  - Network: ResNet-18 from ImageNet, photos 112x112, 512 numbers per face.
  - People (first guess): We only use CelebA people with 20 or more photos (6348 people). 2000 for training, 500 for validation, 1000 for testing. Nobody is in two groups.
  - Training photos: 2, 5, 10 or 20 per person. The smaller set is always part of the bigger set.
  - Seeds (first guess): 3 for each setting. That makes 2 x 4 x 3 = 24 runs.
  - Split: always the same, with seed 42.
  - How we measure: Every test photo is the question once. All other test photos are the gallery. We use cosine similarity. Top 1 is right if the most similar photo shows the same person. Top 5 is right if one of the 5 most similar photos does. Each test person has 10 photos.
  - Baseline: The ImageNet network without training on faces. We have to be better than this.
- Alternatives: ResNet-50 (slower, maybe later). More people or more seeds (more time).
- Risks:
  - We do not know yet how long one run takes. We will do a small test run first (time per epoch, better than the baseline?) and change the numbers if we have to. A change gets a new entry here.
  - The test people are celebrities. The result may be different for other people.
  - With only 3 seeds the numbers can jump around. We will show how much.
- Who: Meriem, Melina

## 2026-11-03: Dataset licenses

- Decision: We never show CelebA photos outside our team, only numbers. Photos in the demo, on the poster and in the paper come from LFW or from ourselves (webcam, with our own consent).
- Why: The CelebA agreement does not allow us to publish any part of the dataset. LFW has no license text, but it is a public benchmark and showing its photos in papers is common.
- Key sentences, CelebA (https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html, section "Agreement", read on 2026-11-03):
  > The CelebA dataset is available for non-commercial research purposes only.
  >
  > All images of the CelebA dataset are obtained from the Internet which are not property of MMLAB, The Chinese University of Hong Kong.
  >
  > You agree not to reproduce, duplicate, copy, sell, trade, resell or exploit for any commercial purposes, any portion of the images and any portion of derived data.
  >
  > You agree not to further copy, publish or distribute any portion of the CelebA dataset. Except, for internal use at a single site within the same organization it is allowed to make copies of the dataset.
  >
  > The MMLAB reserves the right to terminate your access to the CelebA dataset at any time.
- Key sentences, LFW (http://vis-www.cs.umass.edu/lfw/, section "Disclaimer", read on 2026-11-03 from the web.archive.org copy, because the page did not load):
  > Labeled Faces in the Wild is a public benchmark for face verification, also known as pair matching. No matter what the performance of an algorithm on LFW, it should not be used to conclude that an algorithm is suitable for any commercial purpose.
  >
  > LFW was published to help the research community make advances in face verification, not to provide a thorough vetting of commercial algorithms before deployment.

  The page has no license and no terms of use. The photos are news photos from the web, so the copyright stays with the photographers.
- What this means for us:
  - Training and tests on CelebA: allowed (non-commercial research).
  - The data on the shared container: allowed (copies for internal use at one site).
  - CelebA photos in the demo, on the poster or in the paper: not allowed ("publish"). Models and numbers are fine. Whether "derived data" also covers our trained models only matters if we want to share them, so we do not upload weights.
  - LFW photos in the demo gallery, on the poster and in the paper: OK for a university project. We cite LFW and only show a few photos.
  - The demo runs only locally (see `app/app.py`), so we do not publish the gallery.
- Alternatives: Ask MMLAB for permission to show CelebA photos (slow, not needed).
- Risks:
  - LFW has no clear license. If the university or a publisher asks, we replace LFW photos with our own photos.
  - A ready-made face model for the fallback (for example facenet-pytorch, trained on VGGFace2) has its own license. Check it before we use it.
- Who: Melina

## 2026-11-03: Face detection and alignment

- Decision: We align all photos with MTCNN and `detect_and_align()` (112x112, 5-point template), also the CelebA photos that are already cropped. Training, tests, gallery and demo then all look the same.
- Why: The CelebA crops (`img_align_celeba`) are 178x218 with hair and background around the face. Our template is a tight crop around eyes, nose and mouth. If we train on the CelebA crops and the demo uses MTCNN crops, the model sees different faces in the demo than in training.
- Numbers (`python -m whoisit.data.preprocess`, min confidence 0.9):

  | | photos | faces found | rate |
  |---|---|---|---|
  | CelebA (first 100 lines of `identity_CelebA.txt`, GPU) | 100 | 100 | 100% |
  | Webcam (Melina, light, angle, glasses varied, CPU) | 30 | 30 | 100% |
  | LFW (all, earlier run) | 13233 | 13232 | 99.99% |

  Speed on the GPU: 43 photos per second. All CelebA photos (202599) take about 80 minutes, the about 55000 photos we use take about 20 minutes.
  The webcam photos stay on the laptop and are not in the repository.
- Alternatives: Use the CelebA crops as they are and only resize them (faster, but different from the demo).
- Risks:
  - Faces seen from the side are found, but the alignment is tilted. In the demo we ask people to look into the camera.
  - If MTCNN misses a photo of a val or test person, that person has fewer than 10 photos. `failed.csv` shows these photos; we check it after the full run.
- Who: Melina

## 2026-11-05: Aligned CelebA photos

- Decision: We use CelebA photos that we aligned with MTCNN, like in the demo. Minimum confidence is 0.9.
- Why: Training photos and demo photos should look the same (see the entry from 2026-11-03).
- Numbers:
  - We aligned 61990 photos: up to 25 for each training person, 10 for each validation person and 10 for each test person.
  - 171 photos had no face (99.72 % found). We do not use them.
  - Training people with fewer than 20 aligned photos are left out for every N. That leaves 1983 of the 2000 people. All values of N use the same people.
- Alternatives: Use the CelebA crops as they are. This is simpler, but different from the demo.
- Risks:
  - The 171 photos without a face may be the hard ones (side view, hat). Our data is maybe a bit easier than real life.
  - Some validation and test people may have fewer than 10 photos now. We have not checked this yet.
- Who: Meriem

## 2026-11-05: First training run

- Decision: We train with cross-entropy first. A small test run works. Settings (first guess): ResNet-18 from ImageNet, AdamW, learning rate 0.0003, batch size 128. The only change to the photos is flipping them left to right.
- Why: We want to know that the code works before we start the 24 runs.
- Numbers:
  - Test run with N = 5 (1983 people, 9915 photos), 3 epochs: the loss goes from 7.41 to 5.06. One epoch takes about 12 seconds.
  - The GPU used about 1.7 GB in nvidia-smi (the peak value from PyTorch is 0.9 GB). Batch size is 128.
  - In the container we have to use `--workers 0`. The shared memory is only 63 MB, so more workers crash.
- Risks: 3 epochs are not enough, the loss still falls fast. We do not know yet how many epochs we need. The pilot run will show this.
- Who: Meriem

## 2026-11-05: One LFW folder

- Decision: LFW lives in one folder everywhere: `data/sklearn/lfw_home/lfw_funneled/`, downloaded with `python scripts/download_lfw.py`. The old folder `data/lfw/lfw/` from the README is no longer used.
- Why: The README and `count_lfw.py` used `data/lfw/lfw/` (the plain LFW download), but the tests, the preprocessing and the gallery used the funneled version from scikit-learn. In the container the LFW tests were skipped, because they looked in the other folder.
- Numbers: Both versions have the same 5749 people and 13233 photos (`results/lfw_counts.txt` is the same). The gallery (top-1 95.92 %) was built from the funneled version.
- Alternatives: Keep `data/lfw/lfw/` and point the tests there with `WHOISIT_LFW_DIR`. That still works if the container cannot download.
- Risks: The funneled photos are already roughly aligned by the LFW authors. MTCNN aligns them again, so this should not matter.
- Who: Melina

## 2026-11-05: Pilot run (time and memory)

- Decision: We keep the numbers from the experiment setup (1983 people, 3 seeds, 24 runs). We use batch size 128 for all runs.
- Why: One epoch takes about the same time for every batch size, so a bigger batch does not help. 128 is in the middle.
- Numbers:
  - Test with N = 20 (1983 people, 39660 photos), 3 epochs for each batch size. Peak GPU memory is the value from PyTorch, not from nvidia-smi.
  - Batch size 64: about 45 s per epoch, peak 0.6 GB, loss 1.76 after 3 epochs.
  - Batch size 128: about 42 s per epoch, peak 0.9 GB, loss 2.01 after 3 epochs.
  - Batch size 256: about 42 s per epoch, peak 1.6 GB, loss 2.70 after 3 epochs.
  - The time grows with the number of photos. Compared to N = 20, N = 10 needs about half, N = 5 a quarter and N = 2 a tenth. All 24 runs together need about 8 minutes for one epoch (45 s x 11.1). With 20 epochs that is about 2.8 hours, with 30 epochs about 4.2 hours.
  - The GPU is idle most of the time, because we load the photos without workers (the shared memory in the container is too small). Loading the photos is the slow part.
- Alternatives: Keep all photos in memory to be faster (about 1.5 GB for N = 20). We do not need this yet.
- Risks:
  - We have not decided how many epochs we need. For this we need the validation numbers.
  - The GPU is shared. If somebody else uses it, our runs are slower.
- Who: Meriem

## 2026-11-05: One command per run

- Decision: One command starts one run, for example `python -m whoisit.train --loss ce --n 5 --seed 42 --epochs 20`. The result is saved in `results/runs/<loss>_n<N>_seed<S>_ep<E>/result.json`. After every epoch we measure Top 1 and Top 5 on the validation people. The last epoch counts, not the best one.
- Why: We need 24 runs and want the same numbers for every run.
- Numbers:
  - Validation: we use only photos that were aligned. 500 people and 4988 photos are left (of 5000). Top 1 and Top 5 are computed with the same code as the baseline.
  - Seeds (first guess): 42, 43 and 44. The seed only changes the training. The photos we pick stay the same.
  - Test run with N = 5, 3 epochs: Top 1 goes from 16 % to 27 %, Top 5 from 31 % to 48 %. The baseline without training had 12 % and 23 % (on the test people, not the validation people).
  - Peak GPU memory is 0.9 GB. Training takes about 10 seconds per epoch.
- Alternatives: Use the best epoch. This looks a bit better, but we would pick it with the validation people.
- Risks:
  - Top 1 still goes up after 3 epochs. We do not know yet how many epochs we need.
  - The seeds only change the training, not the photos. So the spread over the 3 seeds does not show how much the choice of photos matters.
  - A crashed run starts again from the beginning.
- Who: Meriem

## 2026-11-05: Add the ArcFace loss

- Decision: ArcFace is chosen with `--loss arcface`. Everything else is the same as for cross-entropy. First guess for the settings: margin 0.5 and scale 64 (the usual values from the ArcFace paper). We do not tune them now. They are saved in `result.json`.
- Why: We want to compare ArcFace with cross-entropy, so only the loss may be different. The same seed now gives the same photo order and the same flips for both losses. Only the loss and its head are different.
- Numbers:
  - The start loss is about 40 for ArcFace and about 7.4 for cross-entropy. The two numbers cannot be compared, so we compare Top 1 and Top 5.
  - Test run with N = 5, seed 42, 3 epochs on the validation people:
    - Cross-entropy: Top 1 25.9 %, Top 5 45.6 %.
    - ArcFace: Top 1 22.5 %, Top 5 40.4 %.
  - Because of the new seed handling, the cross-entropy test numbers changed a little (Top 1 from 26.9 % to 25.9 %).
  - ArcFace also runs with N = 2 (Top 1 13.5 %) and N = 20 (Top 1 59.8 %, about 40 s per epoch). The loss goes down in all cases. Peak GPU memory stays at 0.9 GB.
- Risks:
  - After 3 epochs ArcFace is behind cross-entropy at N = 5, but it still gains about 8 points per epoch, while cross-entropy slows down. Three epochs are too short to say which loss is better.
  - Margin and scale are not tuned. A weak ArcFace result could also come from these settings.
  - We tested only one seed.
- Who: Meriem

## 2026-11-05: Number of epochs

- Decision: Every run trains for 20 epochs, for both losses. The last epoch counts.
- Why: In the test runs the validation numbers stop improving before epoch 20. Cross-entropy is flat after about epoch 11, ArcFace with N = 2 after about epoch 15. We use the same number for both losses and all N, so the comparison is fair.
- Numbers:
  - Cross-entropy, N = 5, seed 42, 15 epochs: Top 1 is 32.5 % after epoch 5, 35.8 % after epoch 10 and 36.2 % after epoch 15. After epoch 11 it changes by less than 0.2 points. The training loss is 0.02 at the end.
  - Cross-entropy, N = 2, seed 42, 30 epochs: Top 1 is about 19 % from epoch 8 on and does not go up until epoch 30 (19.2 %).
  - ArcFace, N = 5, seed 42, 15 epochs: Top 1 is 30.0 % after epoch 5, 34.4 % after epoch 10 and 35.0 % after epoch 15. It goes up and down by about 1 point between epochs. The training loss is still 1.2 at epoch 15.
  - ArcFace, N = 2, seed 42, 30 epochs: Top 1 is about 21 % from epoch 15 on (20.9 % after epoch 20, 21.2 % after epoch 30). The training loss is 0.04 at epoch 20.
  - Time: about 10 s per epoch for N = 5. The 12 cross-entropy runs with 20 epochs need about 80 minutes of training (per run: N = 20 about 14 min, N = 10 about 7 min, N = 5 about 3.5 min, N = 2 about 1.5 min; 3 seeds each) plus the validation.
- Alternatives: 30 epochs. The runs with N = 2 show no gain after epoch 20, and it would take 1.5 times longer. Using the best epoch, but we decided against this before.
- Risks:
  - We tested long runs only with one seed and only for N = 2 and N = 5. N = 10 and N = 20 have more steps per epoch, so 20 epochs should be enough there too.
  - ArcFace with N = 5 may still improve a bit after epoch 15, because its loss was still going down. We will see this in the curves of the real runs.
  - ArcFace with N = 5 goes up and down by about 1 point between epochs. This is about as big as the difference between the two losses at N = 5 (1.2 points) and half of the difference at N = 2 (2.0 points). Because the last epoch counts, the 3 seeds will show how much this matters.
- Who: Meriem

## 2026-11-06: Learning rate schedule and cross-entropy runs

- Decision: The learning rate now goes down from 0.0003 to 0 over the 20 epochs (cosine schedule), for both losses. We ran the 12 cross-entropy runs again with it. The results are in `results/runs/ce_n<N>_seed<S>_ep20/result.json`.
- Why: In the first 12 runs without a schedule, all 3 seeds with N = 20 had a short drop around epochs 13 to 15. The loss jumped from about 0.02 to 0.36 to 0.49 and Top 1 fell by 5 to 8 points. Such a drop at epoch 20 would make the result too low, and the last epoch counts. With the schedule the end of the training is calm.
- Numbers (validation people, last epoch, mean of 3 seeds, spread in brackets):
  - N = 2: Top 1 19.2 % (19.0 to 19.3), Top 5 35.1 %
  - N = 5: Top 1 34.8 % (33.9 to 35.6), Top 5 56.0 %
  - N = 10: Top 1 55.7 % (55.2 to 56.1), Top 5 75.1 %
  - N = 20: Top 1 70.1 % (69.3 to 70.8), Top 5 85.3 %
  - With N = 20 the biggest drop between two epochs is now 0.4 points. Top 1 at epoch 20 differs from epoch 15 by at most 0.4 points, and within these epochs it moves by at most 0.6 points, so 20 epochs are enough.
  - Without the schedule the means were almost the same (19.9 %, 34.9 %, 55.7 %, 70.0 % Top 1). So the schedule makes the training stable, but does not change the level.
  - Time: about 2 hours for all 12 runs. The validation takes about 7 s after every epoch, so about 2.5 min per run, no matter how big N is.
- Alternatives: Keep the old runs and only write down the risk. This would have been faster, but the drop was bigger than the difference between the losses we want to measure.
- Risks:
  - The GPU does not give exactly the same numbers for the same seed. Two runs with seed 42 and N = 2 differed by about 1 point. So the same seed means the same photos and the same order, but not the same result.
  - The seeds only change the training, not the photos we pick.
  - The old runs without the schedule are only kept in the container, not in the repo.
- Who: Meriem

## 2026-11-14: ArcFace runs

- Decision: We ran the 12 ArcFace runs with the same settings as the cross-entropy runs (20 epochs, cosine schedule, seeds 42, 43 and 44, margin 0.5, scale 64). The results are in `results/runs/arcface_n<N>_seed<S>_ep20/result.json`, the table in `results/tables/summary.csv`. The checkpoints stay in the container.
- Why: Same settings for both losses, so only the loss is different (see "Add the ArcFace loss").
- Numbers (validation people, last epoch, mean of 3 seeds, spread in brackets):
  - N = 2: Top 1 18.7 % (18.5 to 18.9), Top 5 33.2 %. Cross-entropy: 19.2 %.
  - N = 5: Top 1 32.5 % (31.5 to 33.1), Top 5 51.1 %. Cross-entropy: 34.8 %.
  - N = 10: Top 1 54.1 % (53.0 to 55.2), Top 5 72.8 %. Cross-entropy: 55.7 %.
  - N = 20: Top 1 70.7 % (70.5 to 70.8), Top 5 84.9 %. Cross-entropy: 70.1 %.
  - So ArcFace is a bit worse than cross-entropy for N = 2, 5 and 10, and about the same for N = 20. Only for N = 5 the spreads of the two losses do not overlap.
  - ArcFace reaches its best epoch early (epoch 8 to 17) and then goes down a bit. Best epoch minus last epoch, mean of 3 seeds: 0.6 points (N = 2), 0.8 (N = 5), 1.4 (N = 10), 2.3 (N = 20). For cross-entropy this is at most 0.5 points. Between epochs 15 and 20, Top 1 moves by at most 0.8 points, so the end of the training is calm.
  - The training loss at epoch 20 is 0.16 to 0.52 for ArcFace (cross-entropy: about 0.004 for N = 20).
  - Time: like cross-entropy, about 2 hours for all 12 runs (training per run: N = 2 about 1.5 min, N = 5 about 3.5 min, N = 10 about 7 min, N = 20 about 15 min, plus about 2.5 min validation).
- Alternatives: Use the best epoch for ArcFace. This would make ArcFace better for N = 20 (72.9 %), but we would pick the epoch with the validation people, and we decided that the last epoch counts.
- Risks:
  - Margin and scale are not tuned. The drop after the best epoch could mean that ArcFace overfits with these settings.
  - These are validation numbers. The final numbers come from the test people (#46).
  - The first comparison with the hypothesis comes in #51.
- Who: Melina

## 2026-11-16: Final numbers on the test people

- Decision: The final numbers come from the test people (#46). We evaluated each of the 24 runs once, with the model from the last epoch. After this we do not change the training anymore (no new epochs, schedule, margin or scale).
- Why: We used the validation people to pick the epochs and the schedule, so their numbers are a bit too good. The test people were never used for any choice.
- Numbers (test people, mean of 3 seeds, spread of Top 1 in brackets):

  | N | CE Top 1 | ArcFace Top 1 | CE Top 5 | ArcFace Top 5 |
  |---|---|---|---|---|
  | 2 | 16.0 % (15.7 to 16.2) | 16.6 % (16.4 to 16.8) | 28.1 % | 28.2 % |
  | 5 | 30.0 % (28.7 to 31.3) | 28.3 % (27.2 to 29.1) | 47.8 % | 43.8 % |
  | 10 | 48.5 % (47.8 to 49.8) | 49.1 % (48.7 to 49.4) | 68.4 % | 66.7 % |
  | 20 | 63.8 % (63.1 to 64.6) | 64.4 % (64.1 to 64.7) | 80.2 % | 79.8 % |

  - Same test photos as the baseline: 1000 people, 9964 photos (`data/aligned/celeba_test`). The baseline without training has Top 1 12.2 % and Top 5 22.6 %.
  - The numbers are in `results/runs/<run>/test.json` and in `results/tables/summary.csv` (split "test").
- Result: The hypothesis is not supported. ArcFace is not clearly better with few photos, and the gap does not get smaller with more photos. In Top 1 most differences are smaller than the spread over the seeds. Only with N = 2 all ArcFace seeds are above all cross-entropy seeds, but only by about 0.6 points. In Top 5 ArcFace is worse with N = 5 and N = 10.
- Alternatives: Tune margin and scale and test again. We do not do this, because then the test numbers would no longer be clean.
- Risks:
  - Margin and scale were not tuned, so a better ArcFace setting may exist.
  - The test numbers are lower than the validation numbers (for example 63.8 % instead of 70.1 % for cross-entropy with N = 20), because they come from other people.
  - Only 3 seeds, and the GPU does not give exactly the same numbers for the same seed.
- Who: Meriem

## 2026-11-16: Attributes for the error analysis

- Decision: For the error analysis we look at 5 CelebA attributes: Eyeglasses, Wearing_Hat, Blurry, Smiling and Male.
- Why:
  - Eyeglasses and Wearing_Hat hide parts of the face.
  - Blurry stands for bad photo quality. CelebA has no attribute for light or pose, so this is the closest one.
  - Smiling changes the face. It splits the test photos almost in half.
  - Male lets us check if the model works equally well for both groups.
- Numbers (test people, 1000 people and 9964 photos, from `results/tables/test_attributes.csv`, made with `python -m whoisit.attributes`):

  | attribute | photos | percent | people with at least 2 such photos |
  |---|---|---|---|
  | Eyeglasses | 570 | 5.7 % | 93 |
  | Wearing_Hat | 436 | 4.4 % | 83 |
  | Blurry | 425 | 4.3 % | 103 |
  | Smiling | 4934 | 49.5 % | 864 |
  | Male | 3852 | 38.7 % | 391 |

  Every group has more than 80 people with at least 2 photos, so we can compute Top 1 for it.
- Alternatives:
  - Attractive or Heavy_Makeup: these are opinions of the people who labeled CelebA, not facts about the photo.
  - Pale_Skin: the only attribute about skin color, and much too rough for a fair statement. We name this as a limit in the paper instead.
  - Young: 81 % of the photos are labeled young, and the label is a rough guess.
- Risks:
  - The CelebA attributes were set by people and are not always right.
  - The groups with glasses, hats and blurry photos are small (about 5 % of the photos), so their numbers will jump more.
  - Several attributes can come together (for example a hat and glasses). We look at each attribute alone.
- Who: Meriem

## 2026-11-16: Does the hypothesis hold?

- Decision: The hypothesis is not supported. With 2 to 20 photos per person and the same settings for both losses, ArcFace was not better than cross-entropy, and the gap does not get smaller with more photos. This is our first result for the paper and the poster.
- Why (test people, ArcFace minus cross-entropy, from `results/tables/summary.csv`):
  - Top 1: +0.5 (N = 2), -1.7 (N = 5), +0.6 (N = 10), +0.6 (N = 20) points.
  - Top 5: +0.1, -4.0, -1.6, -0.4 points.
  - Only one difference is bigger than the spread over the 3 seeds: Top 5 with N = 5, where cross-entropy is better. All other differences are about as big as the noise. On the validation people some of the small differences point the other way.
- Reasons we can show with our numbers:
  - The settings were chosen with cross-entropy (learning rate, schedule, 20 epochs). ArcFace just got the same settings.
  - ArcFace reaches its best validation Top 1 earlier (with N = 20 around epoch 9, cross-entropy around epoch 19) and loses 0.6 to 2.3 points until epoch 20. Cross-entropy loses only 0.1 to 0.5 points. Because the last epoch counts, this costs ArcFace more.
  - The training loss of ArcFace stays higher (0.16 to 0.49 against 0.004 to 0.12 at epoch 20).
- Reasons we can only guess:
  - Margin 0.5 and scale 64 come from the ArcFace paper, which used far more people and photos. They may be too strict for 1983 people with 2 to 20 photos.
  - With fewer people there are fewer classes to push apart.
- What we do next: The first comparison gave ArcFace the settings we had chosen with cross-entropy. To make the comparison fairer, ArcFace gets its own settings, chosen only on the validation people (new issues). The result above stays our first result and stays in the paper.
- What we write: In the paper we say clearly that the hypothesis was not supported with the same settings for both losses, show the numbers with the spread over the seeds, and name the reasons above, split into shown and guessed. The second result (ArcFace with its own settings) comes as an extra section.
- Risks: Only 3 seeds, and the GPU does not give exactly the same numbers for the same seed (about 1 point). Small differences can be chance.
- Who: Meriem, Melina

## 2026-11-17: Rules for ArcFace with its own settings

- Decision: We write these rules down before any new run, so we cannot change them after we see the numbers.
  - We try 3 new settings: 10 epochs with margin 0.5, 20 epochs with margin 0.3, 10 epochs with margin 0.3. Our old setting (20 epochs, margin 0.5) is the fourth. Scale stays 64, everything else stays the same.
  - A setting with 10 epochs is a new run with the cosine schedule over 10 epochs. We do not use epoch 10 of the old 20-epoch runs.
  - First only seed 42 with N = 2 and N = 20, only on the validation people. For the old setting we use our existing runs with seed 42.
  - We pick the setting with the best mean validation Top 1 of N = 2 and N = 20, at the last epoch (like `summary.csv`).
  - A setting counts as equal if its score is at most 1 point below the best score (about the GPU noise for the same seed). Among the equal settings we take the one with fewer epochs. If there is still more than one, we take margin 0.5.
  - Only the chosen setting runs for all N with 3 seeds, and only it goes once to the test people.
  - The first result (same settings for both losses) stays in the paper.
- Why: In the first comparison ArcFace got the settings we had chosen with cross-entropy (see 2026-11-16). ArcFace was best around epoch 9 and then got worse, so fewer epochs or a smaller margin may suit it better. Choosing only on the validation people keeps the test people clean.
- Numbers: 6 new tuning runs (3 settings, N = 2 and N = 20, seed 42), then 12 runs for the chosen setting (N = 2, 5, 10, 20, seeds 42, 43, 44).
- Alternatives:
  - Pick the best epoch of each run (early stopping): this would change the rule we used for cross-entropy.
  - Tune the scale or the learning rate too: more runs than we have time for.
- Risks:
  - Only one seed per setting, and the GPU gives about 1 point difference for the same seed. The chosen setting can win by chance.
  - Cross-entropy did not get the same tuning, so the second comparison favors ArcFace a bit. We say this in the paper.
- Who: Meriem, Melina

## 2026-11-17: Error analysis with the attributes

- Decision: We describe the errors of our 24 fixed models with the 5 attributes from "Attributes for the error analysis". We do not change any model because of this.
- Why: We want to know for which photos and people the models work worse.
- Numbers (test people, Top 1 of photos with the attribute minus photos without it, mean of 3 seeds, cross-entropy; all numbers for both losses in `results/tables/error_analysis.csv` and per run in `results/tables/error_analysis_runs.csv`, made with `python -m whoisit.error_analysis`):

  | attribute | N = 2 | N = 5 | N = 10 | N = 20 |
  |---|---|---|---|---|
  | Blurry | -7.5 | -14.3 | -20.6 | -23.6 |
  | Wearing_Hat | +3.5 | -2.6 | -10.9 | -15.4 |
  | Eyeglasses | +10.2 | +9.8 | +0.8 | -3.9 |
  | Smiling | +4.0 | +8.9 | +12.7 | +13.4 |
  | Male | +6.3 | +13.0 | +15.8 | +12.5 |

  - The spread over the seeds is small (mostly 1 to 3 points). It goes over 0 only for Wearing_Hat with N = 2 (cross-entropy) and Eyeglasses with N = 10 (both losses).
  - ArcFace shows the same pattern for every N. With N = 20 glasses (-8.8) and hats (-20.4) hurt ArcFace a bit more than cross-entropy (-3.9 and -15.4).
  - The overall Top 1 of each run is the same as in its `test.json`.
- What we see:
  - Blurry photos are the hardest, for every N.
  - Hats hurt more when the model is better (bigger N).
  - With few photos, glasses even help. With N = 10 they make no clear difference, with N = 20 they hurt. A guess: a person often wears the same glasses on several photos, so a weak model may match the glasses, not the face.
  - Smiling photos are easier. A guess: in CelebA these are often frontal, well lit photos.
  - Photos of men are found 6 to 16 points more often than photos of women. A guess: women change their look more between celebrity photos (make-up, hair). We name this in the paper as a fairness limit.
- Alternatives: Look at more attributes or combinations (for example hat and glasses). We keep it to 5 single attributes.
- Risks:
  - The attributes were set by people and are not always right.
  - The groups differ in more than one thing (other people, other photo types), so an attribute is not always the real cause.
  - We looked at the test people again, but only to describe fixed models, not to choose settings.
- Who: Meriem

## 2026-11-17: New demo gallery with well-known celebrities

- Decision: The demo gets a new gallery with 119 well-known people: 85 from the Pins Face Recognition dataset and 34 from LFW. People who are likely CelebA training people are left out.
- Why: Most people in the LFW gallery are politicians from about 2002 that visitors do not know. At the KI-Con the look-alikes should be people visitors know.
- Numbers:
  - Pins has 105 people and 17534 photos. We take the first 10 photos of each person. From LFW we chose 34 people that are still well known (`configs/celeb_gallery_lfw.txt`), with 10 photos each. Bill Gates, Keanu Reeves and Tom Cruise are in both, we take them from Pins.
  - Some Pins names are wrong or old, so the names come from a table (`configs/celeb_gallery_pins.csv`).
  - The overlap check (`scripts/overlap.py`, threshold 0.8, like for LFW) found 20 likely CelebA training people, all from Pins (`results/overlap_celeb_celeba.txt`). They are in `configs/celeb_gallery_exclude.txt` and are left out. After this the check finds 0 (`results/overlap_celeb_celeba_after.txt`).
  - 1184 of 1190 photos were aligned (99.5 %). The gallery has 119 people with 5 photos each.
  - Top 1 inside the gallery: ready-made model 94.8 %, our model 57.0 %. With the 20 training people it was 56.8 %, so they did not give our model a clear advantage.
- Licenses:
  - Pins (https://www.kaggle.com/datasets/hereisburak/pins-face-recognition): the Kaggle page says CC0 (public domain). The photos were collected from Pinterest, so the person who uploaded them probably does not own them, and CC0 does not cover the rights of the people in the photos. We treat the license as unclear, like LFW.
  - So the same rules as for LFW: the demo runs only locally, the photos stay out of Git, and no Pins photos go on the poster or in the paper.
- Alternatives:
  - LFW only: the people are not known today.
  - Small Kaggle sets with about 18 Hollywood stars: too few people, every visitor would look like one of 18.
  - Photos from Wikimedia Commons: clear licenses, but much more work.
- Risks:
  - The overlap check finds only about 58 % of people again (two halves of their own photos), so some CelebA training people may still be in the gallery. This only matters for the demo with our model, not for the evaluation.
  - Pins has mostly young, western actors. For many visitors there is no really similar person.
  - The LFW photos are about 20 years old.
  - The app still uses the LFW gallery until it gets options for the gallery folder (Melina, #76).
- Who: Meriem

## 2026-11-25: Picture of the embedding space

- Decision: For the poster we show a t-SNE picture of 20 test people with 10 photos each, for the ImageNet model without training, cross-entropy and ArcFace (N = 20, seed 42). Next to it we give the silhouette score as a number.
- Why: The picture shows in one look what training does: photos of the same person end up close together. The number makes sure we do not only rely on the picture, because t-SNE distances have no exact meaning.
- Numbers (`python -m whoisit.plot_embeddings`, `results/figures/embeddings_tsne.png`):
  - Silhouette score with cosine distance on the full 512 numbers per photo: ImageNet -0.04, cross-entropy 0.27, ArcFace 0.24.
  - Without training the people are mixed up. Both trained models form clear groups per person. Cross-entropy has a slightly higher score here, but this is only 20 people. On all test people the two runs are about equal (Top 1 63.7 % and 64.4 %), so this small difference is not a result.
  - The 20 people are picked at random with seed 42, t-SNE also uses seed 42. We made the picture once and did not try other seeds to get a nicer picture.
- Alternatives: UMAP (needs a new package, which can break our fixed versions). More people (the picture gets too full to read).
- Risks:
  - 20 people are only a small part of the 1000 test people.
  - A t-SNE picture changes with the seed and the settings. Only the silhouette score is a real measure.
  - Only dots, no photos, because of the CelebA license.
- Who: Meriem

## 2026-11-25: Chosen ArcFace setting

- Decision: Following the rules from "Rules for ArcFace with its own settings", ArcFace gets 10 epochs with margin 0.5. Only this setting now runs for all N with seeds 42, 43 and 44.
- Why (validation people, seed 42, last epoch, score = mean of N = 2 and N = 20):

  | setting | N = 2 | N = 20 | score |
  |---|---|---|---|
  | 20 epochs, margin 0.3 | 19.31 % | 71.23 % | 45.27 (best) |
  | 10 epochs, margin 0.5 | 17.58 % | 72.13 % | 44.86 |
  | 20 epochs, margin 0.5 (old) | 18.46 % | 70.53 % | 44.50 |
  | 10 epochs, margin 0.3 | 16.82 % | 72.01 % | 44.42 |

  - All four settings are at most 1 point below the best score, so they count as equal. Among them we take fewer epochs (10), and then margin 0.5.
- Numbers:
  - The runs are in `results/tuning/m0.5_ep10/`, `results/tuning/m0.3_ep20/` and `results/tuning/m0.3_ep10/`. The old setting uses the seed 42 runs in `results/runs/`.
  - All four settings are within 0.85 points, which is smaller than the GPU noise of about 1 point. So margin and number of epochs make little difference for ArcFace here.
  - Shorter training helps ArcFace with N = 20 (72.1 % instead of 70.5 %) but hurts with N = 2 (17.6 % instead of 18.5 %). This fits the validation curves: ArcFace is best early with N = 20, but not with N = 2.
- Alternatives: Take the best score (20 epochs, margin 0.3). We do not, because we fixed the rule before the runs.
- Risks:
  - One seed per setting. The choice between settings this close is mostly chance.
  - The first tuning runs were very slow because PyTorch started 96 CPU threads on a busy server. With `OMP_NUM_THREADS=8` one epoch takes the usual 4 s again. This does not change the results.
- Who: Meriem

## 2026-11-29: License of the ready-made face model

- Decision: We keep the ready-made model (facenet-pytorch, `InceptionResnetV1(pretrained="vggface2")` and MTCNN) for the local demo at the KI-Con. In the paper it appears only as a comparison number, with credit to facenet-pytorch, David Sandberg's facenet and the VGGFace2 paper. We do not put its weights in Git and do not offer it as a download or online service.
- Why:
  - Code: facenet-pytorch 2.6.0 is MIT (Copyright 2019 Timothy Esler, `LICENSE.md` in the installed package). The weights were ported from David Sandberg's TensorFlow facenet (https://github.com/davidsandberg/facenet), also MIT (Copyright 2016 David Sandberg). Model name 20180402-114759, LFW accuracy 99.65 %.
  - Weights: they are downloaded from the facenet-pytorch GitHub release v2.2.9 (`20180402-114759-vggface2.pt`). Neither repo gives the weights their own license. Sandberg's README only asks: "please do not forget to give proper credit to those providing the training dataset".
  - Training data: VGGFace2 (Cao et al., FG 2018). The Oxford page (https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/) now says "The download links for the VGGFace2 dataset are no longer available from this website." The old terms page is gone. The photos come from Google Image Search, so the photographers and the people in them never agreed. We treat the license as unclear, like LFW and Pins.
  - A non-commercial university demo that runs locally and a comparison number in a paper are the usual research use. Both are low risk.
- Numbers: Top 1 inside the celebrity gallery: ready-made model 94.8 %, our model 57.0 % (entry 2026-11-17).
- Alternatives:
  - Only our own model in the demo: clear license, but much weaker look-alikes.
  - A model with a clear license (for example trained on a dataset with consent): we found none that is as easy to use, and it would mean new work right before the KI-Con.
- Risks:
  - The weights have no written license. If someone asks, we can only point to MIT for the code and to research use.
  - VGGFace2 was withdrawn. If the KI-Con or the professor do not want withdrawn data, we switch the demo to our own model (`data/gallery/ours.npz`, one click in the app). Since #106 the demo shows both models side by side, so this now needs a small change in `app/app.py`.
  - No commercial use and no online service with this model.
- Who: Melina
- Update 2026-12-16: The ready-made model is the default; our model is one click away ("What does our own model say?", needs data/gallery/celeb/ours.npz and our checkpoint). To show only our model, the default in app/app.py must change.

## 2026-11-29: Big gallery for the most similar faces

- Decision: The demo gets a second, big gallery with 1747 people: all LFW people with at least 2 photos plus the 119 people of the celebrity gallery, up to 5 photos each. The demo shows the top 3 from the big gallery ("Most similar faces") and the most similar person from the 119 well-known people ("Your celebrity twin").
- Why: With only 119 people the look-alikes were weak for most visitors, because often nobody in the gallery really looks like them. A big gallery has more faces to choose from, even if many names are less known.
- Numbers (`python -m whoisit.data.big_gallery`, then `python -m whoisit.gallery` for both models):
  - 48 people are in both sources, we take the celebrity version.
  - 7 LFW people are left out as likely CelebA training people (`results/overlap_lfw_celeba.txt` and `configs/celeb_gallery_exclude.txt`).
  - celebrity gallery: 119 people, 595 photos; LFW: 1628 people, 5048 photos; total 1747 people, 5643 photos.
  - Top 1 inside the gallery: ready-made model 95.5 %, our model 54.2 % (celebrity gallery: 94.8 % and 57.0 %). So both models find the same person about as well in a gallery that is 15 times bigger.
  - First test in the demo (a few of our own photos): the top 3 from the big gallery look more similar than before, and often well-known people come up.
- Alternatives: Only the celebrity gallery (look-alikes too weak). Only the big gallery (most names are unknown).
- Risks:
  - Many LFW people are not well known today, so the top row can show unknown names.
  - The overlap check finds only about 58 % of people again, so some CelebA training people may still be in the gallery. This only matters for our model.
  - The LFW photos are about 20 years old.
  - The demo shows the aligned 112 x 112 crops, so the look-alikes look pixelated. We fix this in "Show the original photos in the demo".
- Who: Meriem
- Update 2026-12-16: The page no longer shows the big gallery. The twin and places 2 to 4 all come from the 119 celebrities; the big gallery only gives the look-alike scale. The demo shows the original photos, not the 112 x 112 crops.
## 2026-11-29: Test numbers for ArcFace with its own settings

- Decision: The chosen setting (10 epochs, margin 0.5) was evaluated once on the test people, like in "Final numbers on the test people". This is our second result. After this we do not change the training anymore.
- Why: The settings were chosen on the validation people only, so the test people show if ArcFace with its own settings is better than cross-entropy.
- Numbers (test people, 1000 people and 9964 photos, Top 1, mean of 3 seeds, spread in brackets; all numbers in `results/tables/summary_arcface_own.csv` and `results/tuning/m0.5_ep10/<run>/test.json`):

  | N | cross-entropy | ArcFace, same settings | ArcFace, own settings | own minus cross-entropy |
  |---|---|---|---|---|
  | 2 | 16.0 % (15.7 to 16.2) | 16.6 % | 14.6 % (14.4 to 14.9) | -1.4 |
  | 5 | 30.0 % (28.7 to 31.3) | 28.3 % | 25.3 % (24.7 to 25.9) | -4.6 |
  | 10 | 48.5 % (47.8 to 49.8) | 49.1 % | 46.5 % (45.7 to 47.1) | -2.1 |
  | 20 | 63.8 % (63.1 to 64.6) | 64.4 % | 66.8 % (66.7 to 67.0) | +3.0 |

  - For every N the seed ranges of cross-entropy and ArcFace with its own settings do not overlap, so these differences are bigger than the noise.
  - Top 5 shows the same: ArcFace with its own settings is worse with N = 2, 5 and 10 (26.2 %, 41.7 %, 64.3 %) and better with N = 20 (81.4 % against 80.2 %).
- Result: With its own settings ArcFace is clearly better than cross-entropy only with many photos per person (N = 20), and clearly worse with few photos. This is the opposite of our hypothesis: ArcFace does not help with few photos, it helps with many.
- Reasons we can show: the shorter training (10 instead of 20 epochs) helps ArcFace with N = 20, where it was best early, and hurts it with few photos (see "Chosen ArcFace setting" and the validation curves).
- Alternatives: Tune cross-entropy too. We do not, because of time, and we say this in the paper.
- Risks:
  - Cross-entropy was not tuned, so the comparison favors ArcFace a bit.
  - The setting was chosen with N = 2 and N = 20 and only one seed.
  - This is the second time we look at the test people, for a different setting. The first result (same settings for both losses) stays the main comparison in the paper.
- Who: Meriem, Melina

## 2026-11-29: Original photos in the demo

- Decision: The demo shows the original photos of the look-alikes, not the aligned 112 x 112 crops. The matching still uses the crops, so names, scores and order do not change.
- Why: The crops are small and looked pixelated in the browser.
- Numbers: On the laptop the app finds all originals: 5643 of 5643 for the big gallery and 1184 of 1184 for the celebrity gallery. If an original is missing, the app shows the crop.
- Alternatives: Bigger crops (would need new alignment and new galleries).
- Risks:
  - The app must be started from the repo folder, otherwise it finds no originals and shows the crops.
  - The original photos follow the same license rules as before: only in the local demo, never on the poster or in the paper.
- Who: Meriem

## 2026-11-30: Show a look-alike scale instead of the raw score in the demo

- Decision: The demo shows "<Name> · X % look-alike" instead of the raw cosine score. 0 % = median score of two strangers, 100 % = 90th percentile of two photos of the same person, clipped to 0–100. There is one scale per model, computed on the big gallery, and both rows use it. The matching does not change (#103).
- Why: Visitors read 0.38 as "38 % similar", but for two strangers 0.38 is already very high. The two models also have different raw scales.
- Numbers: Big gallery, ready-made model: strangers median 0.027, same person median 0.767, 90th percentile 0.881. Our model: 0.012, 0.373, 0.588. Table in results/tables/score_distribution.csv, picture in results/figures/score_distribution.png.
- Alternatives: "More similar than X % of pairs of strangers" was right, but the best match was almost always 99.x %. With the same-person median as 100 %, our model showed 100 % for every top match. A scale per gallery gave the same photo different numbers in the two rows.
- Risks: The numbers only compare within one model, and our model gives other numbers than the ready-made one for the same photo. The scale comes from pairs of gallery photos, not from visitor photos, so it is a guide, not an exact value.
- Who: Meriem

## 2026-12-05: Check the demo with celebrity photos that are not in the gallery
- Decision: We check the demo with photos that are not in the gallery, in two ways: automatically with 5 unused photos per person from data/celeb_raw (python -m whoisit.celeb_check), and by hand with one new web photo for each of 10 celebrities. Results in results/tables/celeb_check.csv and results/celeb_check.md (#104).
- Why: The test numbers use CelebA. We wanted to know if the demo also finds well-known people from new photos, like at the KI-Con.
- Numbers: Automatic, 589 photos of 119 people (6 without a face). Celebrity gallery: Top 1 96.9 % (ready-made) vs 59.1 % (ours), Top 5 99.0 % vs 78.3 %. Big gallery: Top 1 94.2 % vs 41.9 %, Top 5 98.3 % vs 64.9 %. By hand, 10 web photos: Top 1 in 9/10 (ready-made) vs 5/10 (ours).
- Alternatives: Only the check by hand. Too few photos to give a number. Only the automatic check. Its photos come from the same sources as the gallery, while web photos are closer to what visitors upload.
- Risks: The automatic photos are often from the same photo series as the gallery, so Top 1 is probably a bit too high. Two ready-made matches are almost the same photo (cosine ≥ 0.95). One LFW label is probably wrong (Michael_Schumacher_0008). The 10 web photos were chosen by us.
- Who: Meriem

## 2026-12-06: New demo flow and look for the KI-Con
- Decision: The demo is two screens: Start (webcam preview, "Take a photo" with a countdown 3 - 2 - 1, upload as second way) and Result (face-off with the % circle, the name, clickable "Also looks like", "Try again"). No live mode. Colors from palette E (mauve and sage) only as accents, texts in simple English, title "Who is it?". The twin and "Also looks like" both come from the 119 celebrities, so the twin always has the highest %. The ready-made model is the default; our model is one click away ("What does our own model say?"). While the photo is checked, the page shows "Looking for your twin …" instead of Gradio's timer (#120, #107).
- Why: In the browser test visitors did not know what to do, big colored areas drew the eye to empty space, and a list from all 1,747 people could show a higher % than the twin. The live camera froze after the first face, even after three fixes; a photo is safer at the KI-Con on another laptop.
- Numbers: 285 tests pass. Tested in Edge with a simulated camera and by hand with a real webcam. Firefox not tested yet.
- Alternatives: Live mode (froze, removed; #118 closed). The twin as the highest % of all 1,747 people: mostly unknown LFW people, less fun. Both models side by side: too much for guests in a few seconds.
- Risks: The look-alike scale still comes from the big gallery. Without --gallery-dir the page says "well-known celebrities" for LFW people, so at the KI-Con always start with data/gallery/celeb. The webcam and Firefox must be tested on the KI-Con laptop.
- Who: Meriem
## 2026-12-07: Does everyone get the same twin?
- Decision: We count how often each person in the gallery is the twin, with 4,066 LFW people as visitors: everyone with exactly one photo in LFW who is in none of the galleries (python -m whoisit.twins). In the container, data/aligned/lfw was missing, so we first aligned only these photos: a list data/lfw_singles.csv (image_path,identity, made from data/lfw), then python -m whoisit.data.preprocess --metadata data/lfw_singles.csv --out-dir data/aligned/lfw. Results in results/tables/twins.csv, results/tables/twin_counts.csv and results/figures/twins.png (#105).
- Why: A known problem of nearest-neighbour search are "hubs": a few gallery faces that are close to almost every query. Then every visitor at the KI-Con would get the same twin.
- Numbers: Celebrity gallery (119 people, twin = top 1): every celebrity is the twin at least once, with both models. Most common twin: Bill Gates for 4.0 % of visitors (ready-made) and Jeff Bezos for 4.6 % (ours), about 5 times the fair share of 0.8 %. Gini 0.44 (ready-made) and 0.47 (ours), random would give 0.10. Big gallery (1,747 people, top 3): 1,719 (ready-made) and 1,721 (ours) of 1,747 people appear, random would give 1,745. Most common: Kobe Bryant in the top 3 of 0.8 % of visitors (ready-made), LeBron James 1.0 % (ours), fair share 0.17 %. Gini 0.33 and 0.36, random 0.21. The random values come from 20 simulated runs with the same number of visitors.
- Result: No, not everyone gets the same twin. The twins are clearly more uneven than chance, but no one dominates: even the most common twin comes up for fewer than 1 in 20 visitors. Our model is a bit more uneven than the ready-made one.
- Alternatives: CelebA test people as visitors. They are too close to our training data. Count only coverage. With 4,066 visitors and 119 celebrities, chance alone already covers everyone, so coverage says nothing there; the most common twin and Gini do.
- Risks: The LFW visitors are mostly men and politicians from around 2002, unlike KI-Con guests, so other people may come up as the common twin at the KI-Con. The celebrity gallery may still change (#123).
- Who: Melina

## 2026-12-08: Remove wrong photos from the celebrity gallery
- Decision: A new check (python -m whoisit.data.check_gallery) compares each celebrity photo with the other photos of the same person and counts the faces in the original. We looked at the 14 most suspicious photos by hand and put 9 on configs/celeb_gallery_bad_photos.txt; celeb_meta skips them and takes the next photo of the person. Then we rebuilt the celebrity and big galleries, the scale and celeb_check on the laptop (#123).
- Why: One photo of Julianne Moore showed two people and the gallery used the man's face for her; in a test, a photo of a man got her as twin. Other photos were a wrong label, a costume with sunglasses, face paint, a childhood photo, a grimace or a blurry face with closed eyes.
- Numbers: 5 gallery photos and 4 test photos replaced; the galleries keep 119 / 1,747 people and 595 / 5,643 photos. celeb_check Top 1: ready-made 96.9 % -> 97.1 % (celebrity gallery) and 94.2 % -> 94.9 % (big gallery), our model 59.1 % -> 59.8 % and 41.9 % -> 42.3 %. The look-alike scale changes by less than 0.005. After the fix, check_gallery flags no new wrong photos.
- Alternatives: Remove all flagged photos automatically: many were only hard photos of the right person (profile, make-up, age), and removing them would make the check too easy. Fix only Julianne Moore: the check found 8 more bad photos.
- Risks: The 590 kept photos were aligned again on the CPU instead of in the container, so their crops differ slightly; part of the small gain comes from this rebuild, not only from the removed photos. Group D (16 hard photos) was not checked by hand.
- Who: Meriem

## 2026-12-08: Demo in German and English
- Decision: The demo has a switch "DE | EN" in the header, German by default. All visible texts exist in both languages in one place in app.py. Switching keeps the result, the model and the face points and does not search again; "Try again" keeps the language (#128).
- Why: The poster and the paper are in German, but KI-Con visitors speak German or English.
- Numbers: 326 tests pass. Checked in Edge at 1366 x 768 and 1920 x 1080 in both languages.
- Alternatives: Only English (harder for some German guests), only German (harder for international guests), following the browser language (visitors use our laptop, so the browser language says nothing about them).
- Risks: Gradio's own small texts stay in English, because Gradio 6.30 has no clean way to switch them. The result screen scrolls at 1366 x 768 (not caused by this change).
- Who: Meriem

## 2026-12-11: Do look-alikes share more attributes than random people?
- Decision: For every CelebA test photo we take its twin, the most similar photo of another person (cosine similarity of the embeddings), and count how many of the 40 CelebA attributes (glasses, beard, hair colour ...) both photos have in common. As the comparison we take one random photo of another person per test photo (seed 0), and a second time one random photo of another person of the same sex (CelebA attribute Male). This runs for all 24 runs of CE and ArcFace and for the 12 ArcFace runs with our own settings (results/tuning/m0.5_ep10), averaged over the 3 seeds (python -m whoisit.twin_attributes). Results in results/tables/twin_attributes.csv and twin_attributes_arcface_own.csv, per run in the *_runs.csv files (#110).
- Why: The demo says "this celebrity looks like you". If the twins share no more visible features than random people, the twin is only a number and not a real look-alike.
- Numbers: A random other person shares 73.0 % of the attributes, so they differ in about 10.8 of 40. The twin shares 80.3 % to 82.5 %, so it differs in about 7 to 8. That is 7 to 9.5 percentage points more than chance, in every run; the 3 seeds differ by less than 0.7 points. CE: 7.9 (n=2), 9.4 (n=5), 9.5 (n=10), 9.1 (n=20). ArcFace: 7.3, 8.4, 8.7, 8.3. ArcFace with our own settings: 7.3, 8.8, 9.3, 8.9. By attribute (CE, n=10): same sex 94.9 % vs 53.0 % at random (+42 points), lipstick +37, heavy make-up +31, "attractive" +20, high cheekbones +17, blond hair +17. Almost no gain for pale skin (+0.5), narrow eyes (+1.0), blurry (+1.2) and double chin (+1.4). Same sex: a random person of the same sex shares 77.2 %, so the sex alone explains a bit more than half of the gain. The twin is still 3.1 to 5.4 points ahead, in every run; the seeds differ by less than 0.7 points. CE: 3.8 (n=2), 5.3 (n=5), 5.4 (n=10), 5.0 (n=20). ArcFace: 3.1, 4.3, 4.6, 4.1. ArcFace with our own settings: 3.2, 4.6, 5.2, 4.8. By attribute (CE, n=10, against the same sex): bangs +15, black hair +14, blond hair +14, smiling +14, high cheekbones +13, "attractive" +13. Lipstick and heavy make-up gain little once the sex is the same; with 2 photos per person the twin even has lipstick less often than chance (ArcFace -3.4, ArcFace own -2.6 points).
- Result: Yes. Twins share clearly more attributes than random people, with every model and every number of photos per person. About half of this comes from the sex, but even against a random person of the same sex the twin shares 3 to 5 more attributes in 100, mostly hair (bangs, hair colour) and face (cheekbones, smiling). CE is a bit ahead of ArcFace, the same order as in the main results; 2 photos per person gives the weakest twins.
- Alternatives: Compare with the most similar photo overall, including the same person: that would measure recognition, not look-alikes. Look for the twin only among people of the same sex: the demo does not do that either, and the twin already has the same sex in 92 % to 95 % of the photos (CE and ArcFace, n=10).
- Risks: About half of the gain over a random person is only "same sex". The "all" row counts Male too: against the same sex Male is always equal at random but not always for the twin, so this row shows the twin's gain about 0.1 to 0.4 points too small. Smiling and mouth open describe the photo, not the person, so part of the gain may come from similar photos (pose, expression), not from similar faces. The CelebA attributes are coarse, some are subjective ("attractive") and some describe the photo, not the person (blurry, smiling). Rare attributes like pale skin are shared about 93 % of the time even at random, so they can hardly show a gain. Only CelebA test photos were used, not KI-Con visitors or the celebrity gallery.
- Who: Melina
