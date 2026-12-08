# Check with celebrity photos that are not in the gallery (#104)

Date: 2026-12-05. A first check by hand: one new photo from the web for each of 10 people
in the celebrity gallery (5 women, 5 men, different ages and skin colors). The photos are
not in the repo.

The demo was started with:

    python app/app.py --gallery-dir data/gallery/celeb --aligned-dir data/aligned/celeb

"Most similar faces" is the top 3 from the big gallery (1,747 people), "Your celebrity twin"
the top 1 from the celebrity gallery (119 people). Ready-made: the ready-made face model
(facenet-pytorch, VGGFace2). Ours: our model in the demo, ArcFace with N = 20 and seed 42
(`arcface_n20_seed42_ep20`), not ArcFace with its own settings.

| Person | Ready-made: place | Ready-made: % | Ready-made: twin | Ours: place | Ours: % | Ours: twin |
|---|---|---|---|---|---|---|
| Bill Gates | 1 | 86 | right | – | 41 | right |
| Emma Watson | 1 | 88 | right | 2 | 64 | Kiernan Shipka |
| Jackie Chan | 1 | 95 | right | 2 | 85 | right |
| Keanu Reeves | 1 | 90 | right | 1 | 51 | right |
| Meryl Streep | 1 | 93 | right | 1 | 67 | right |
| Morgan Freeman | 1 | 98 | right | 1 | 89 | right |
| Rami Malek | 1 | 75 | right | 1 | 61 | right |
| Rihanna | 1 | 81 | right | 2 | 63 | right |
| Salma Hayek | 1 | 89 | right | – | – | Krysten Ritter |
| Serena Williams | 2 | 66 | Venus Williams | 1 | 71 | right |

Place: place of the right person in "Most similar faces", "–" = not in the top 3.
%: look-alike value of the right person, in the row where the demo shows them, "–" = not shown.
The % values only compare within one model (#103).
Twin: "right", or the person the demo showed instead.

## Result

| | Ready-made | Ours |
|---|---|---|
| Top 1 | 9 / 10 | 5 / 10 |
| Top 3 | 10 / 10 | 8 / 10 |
| Twin right | 9 / 10 | 8 / 10 |

- All 595 photos of the celebrity gallery are also in the big gallery. So when the right
  person is Top 1 in the big gallery, the twin is right too. The twin is not a separate test.
- The ready-made model puts the right person first for 9 of 10 photos and in the top 3 for
  all 10. For Serena Williams it shows her sister Venus Williams first.
- Our model puts the right person first for 5 of 10 photos and in the top 3 for 8. Its two
  wrong twins are Kiernan Shipka for Emma Watson and Krysten Ritter for Salma Hayek. Whether
  the look-alikes share attributes like gender or hair is checked in #110.
- The gap fits the gallery check from 2026-11-17 in docs/decisions.md: Top 1 inside the
  celebrity gallery is 94.8 % for the ready-made model and 57.0 % for our model. A likely
  reason is that the ready-made model was trained on far more photos per person. It may also
  have seen some of these celebrities in training (VGGFace2).
- Only 10 photos, chosen by us, so this is a sanity check, not a measurement.

## Automatic check

`python -m whoisit.celeb_check`, table in `results/tables/celeb_check.csv`.
Run again on 2026-12-08 after the gallery fix (#123, see below); the numbers before the fix are in the
last section. For each of the 119 people in the celebrity gallery we took the 5 photos in `data/celeb_raw/`
that are in no gallery: 595 photos, no face found in 6, so 589 photos were checked. They go
through the same steps as in the demo (alignment, embedding, each gallery person scored by
their best photo). Our model is the one in the demo (ArcFace, N = 20, seed 42).

| Gallery | Model | Top 1 | Top 5 | MRR |
|---|---|---|---|---|
| Celebrity (119 people) | Ready-made | 97.1 % | 99.3 % | 0.982 |
| Celebrity (119 people) | Ours | 59.8 % | 79.1 % | 0.687 |
| Big (1,747 people) | Ready-made | 94.9 % | 98.8 % | 0.965 |
| Big (1,747 people) | Ours | 42.3 % | 66.4 % | 0.531 |

MRR: mean of 1 / place of the right person. All numbers are means over the photos.

- The ready-made model finds the right person first for about 95 % of the photos, also among
  1,747 people. Our model does so for 60 % in the celebrity gallery and 42 % in the big gallery.
- This fits the check by hand above (9/10 and 5/10) and the Top 1 inside the celebrity gallery
  (each photo against the rest of the gallery): 95.6 % and 57.1 % after the fix (94.8 % and 57.0 %
  on 2026-11-17).
- With the ready-made model, 2 of the 589 photos have a cosine of 0.95 or more to a gallery
  photo of the same person (Jimmy Fallon, Maisie Williams), so they may be the same photo in
  another size. This changes Top 1 by at most 0.34 points.
- The photos come from the same sources as the gallery (Pins and LFW), not from visitors. Some
  may come from the same photo shoot as a gallery photo (Pins numbers them close together), so
  Top 1 may be a bit higher than it would be for visitor photos.
- Michael_Schumacher_0008.jpg in LFW probably shows Rubens Barrichello (wrong label). Since the
  gallery fix it is no longer used (#123).

## Gallery fix (#123), 2026-12-08

`python -m whoisit.data.check_gallery` (table in `results/tables/gallery_check.csv`) compares every
aligned photo of the 119 people with the mean of the person's other photos (ready-made model) and counts
the faces in the original photo. We looked at the flagged photos by hand and put 9 into
`configs/celeb_gallery_bad_photos.txt`, which `celeb_meta` skips, so the next photo of the person
is taken: Julianne_Moore_0001 and Winona_Ryder_0007 (group photos, the man was cropped),
Michael_Schumacher_0008 (wrong LFW label), and 6 Pins photos where the face is hard to see
(Rami_Malek103_3725, Nicole_Kidman_0006, Brie_Larson102_942, Emma_Watson107_1849,
scarlett_johansson101_3884, Selena_Gomez0_4317).

5 of them were gallery photos (Julianne Moore, Rami Malek, Brie Larson, Scarlett Johansson, Selena
Gomez); in both galleries the next photo of the person took their place. The other 4 were check photos
above and were replaced by the next photo too, so there are still 589 check photos. Both galleries still
have 119 and 1,747 people with 595 and 5,643 photos. Everything was built again on a laptop (CPU), the
first version in the container (GPU). So the crops of the other 590 celebrity photos differ a little
(cosine of the old and new embedding: median 0.9997 ready-made, 0.998 ours; lowest 0.958 and 0.835),
and the numbers change a little also for photos that were not replaced. The LFW part of the big gallery
is the same.

| Gallery | Model | Top 1 before | Top 1 after | Top 5 before | Top 5 after | MRR before | MRR after |
|---|---|---|---|---|---|---|---|
| Celebrity | Ready-made | 96.9 % | 97.1 % | 99.0 % | 99.3 % | 0.980 | 0.982 |
| Celebrity | Ours | 59.1 % | 59.8 % | 78.3 % | 79.1 % | 0.681 | 0.687 |
| Big | Ready-made | 94.2 % | 94.9 % | 98.3 % | 98.8 % | 0.959 | 0.965 |
| Big | Ours | 41.9 % | 42.3 % | 64.9 % | 66.4 % | 0.526 | 0.531 |

All changes are below one point for Top 1 (589 photos, so one photo is 0.17 points).
