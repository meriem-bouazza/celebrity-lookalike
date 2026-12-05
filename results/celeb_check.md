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
For each of the 119 people in the celebrity gallery we took the 5 photos in `data/celeb_raw/`
that are in no gallery: 595 photos, no face found in 6, so 589 photos were checked. They go
through the same steps as in the demo (alignment, embedding, each gallery person scored by
their best photo). Our model is the one in the demo (ArcFace, N = 20, seed 42).

| Gallery | Model | Top 1 | Top 5 | MRR |
|---|---|---|---|---|
| Celebrity (119 people) | Ready-made | 96.9 % | 99.0 % | 0.980 |
| Celebrity (119 people) | Ours | 59.1 % | 78.3 % | 0.681 |
| Big (1,747 people) | Ready-made | 94.2 % | 98.3 % | 0.959 |
| Big (1,747 people) | Ours | 41.9 % | 64.9 % | 0.526 |

MRR: mean of 1 / place of the right person. All numbers are means over the photos.

- The ready-made model finds the right person first for about 95 % of the photos, also among
  1,747 people. Our model does so for 59 % in the celebrity gallery and 42 % in the big gallery.
- This fits the check by hand above (9/10 and 5/10) and the Top 1 inside the celebrity gallery
  from 2026-11-17 (94.8 % and 57.0 %).
- With the ready-made model, 2 of the 589 photos have a cosine of 0.95 or more to a gallery
  photo of the same person (Jimmy Fallon, Maisie Williams), so they may be the same photo in
  another size. This changes Top 1 by at most 0.34 points.
- The photos come from the same sources as the gallery (Pins and LFW), not from visitors. Some
  may come from the same photo shoot as a gallery photo (Pins numbers them close together), so
  Top 1 may be a bit higher than it would be for visitor photos.
- Michael_Schumacher_0008.jpg in LFW probably shows Rubens Barrichello, so one miss of the
  ready-made model may be a wrong label.
