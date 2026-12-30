# Celebrity Look-Alike

A webcam demo that finds the celebrity you look like, and a study of how to train face recognition with only a few photos per person.

![Demo result: an example photo, 50 % look-alike, next to a photo of Millie Bobby Brown](docs/poster/figures/demo_result.png)

*Demo result. Both photos are freely licensed (see [CREDITS.md](docs/poster/figures/CREDITS.md)); the demo itself shows the gallery photos.*

University project for *Advances in Intelligent Systems* by Meriem Bouazza and Melina Tsigka.

## Why

Look-alike apps tell you which celebrity you resemble. We follow such trends on social media ourselves and wanted to know how they work. Behind them is face recognition, which often has only 2 to 20 photos of a person, not hundreds.

## Research question

When only a few photos per person are available, does ArcFace give better face embeddings than plain classification training with cross-entropy?

Hypothesis: ArcFace is better with few photos, and the gap shrinks with more photos.

## Results

Top 1 on the test people (1000 people, 9964 photos, mean of 3 seeds):

| N (training photos per person) | Cross-entropy | ArcFace, same settings | ArcFace, own settings |
|---|---|---|---|
| 2 | 16.0 % | 16.6 % | 14.6 % |
| 5 | 30.0 % | 28.3 % | 25.3 % |
| 10 | 48.5 % | 49.1 % | 46.5 % |
| 20 | 63.8 % | 64.4 % | 66.8 % |

Without training on faces (ImageNet weights only): 12.2 %.

- Our hypothesis is not supported: with the same settings, most differences are smaller than the spread over the 3 seeds.
- With its own settings, ArcFace is better only with N = 20 and worse with N = 2, 5 and 10.
- Demo check: on 589 celebrity photos that are in no gallery, the ready-made model finds the right person first for 97.1 %, our model (ArcFace, N = 20) for 59.8 %. These photos come from the same sources as the gallery, so both values are probably a bit too high for real visitors.
- Not everyone gets the same twin: with our model the most common twin comes up for 4.6 % of 4,066 LFW people (one photo each) instead of the fair 0.8 %, Gini 0.47 (random: 0.10).

Data: [summary.csv](results/tables/summary.csv), [summary_arcface_own.csv](results/tables/summary_arcface_own.csv), [celeb_check.csv](results/tables/celeb_check.csv), [twin_counts.csv](results/tables/twin_counts.csv). More details: [docs/reproduce.md](docs/reproduce.md#results-in-detail).

## How it works

1. Detect and align the face (MTCNN)
2. Compute an embedding with a ResNet (ImageNet weights, fine-tuned on faces)
3. Compare it with the gallery using cosine similarity
4. Show the most similar people

The experiment trains the same network on the same CelebA data and only changes the loss (cross-entropy vs. ArcFace); training and test people are split by person, every setting runs with 3 seeds, 36 training runs in total. There is no single correct answer for "looks similar", so we measure whether the system finds other photos of the same person (Top 1 and Top 5); whether the look-alikes are plausible is only checked on examples.

## Try the demo

![Start screen of the demo](docs/images/demo_start.png)

Quick start on a laptop (Windows; details in [docs/reproduce.md](docs/reproduce.md)):

1. Setup: `python -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`, `pip install -e .`
2. LFW: `python scripts/download_lfw.py`
3. Pins: download the [Pins Face Recognition dataset](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition) (Kaggle login needed) and unzip it to `data/pins/`.
4. Build the celebrity gallery:
   ```
   python -m whoisit.data.celeb_meta
   python -m whoisit.data.preprocess --metadata data/celeb_raw/meta.csv --image-root data/celeb_raw --out-dir data/aligned/celeb
   python -m whoisit.gallery --aligned-dir data/aligned/celeb --out data/gallery/celeb/pretrained.npz
   ```
5. Start the demo, open http://127.0.0.1:7860 and stop it with `Ctrl+C`:
   ```
   python app/app.py --gallery-dir data/gallery/celeb --aligned-dir data/aligned/celeb
   ```

Without our checkpoint only the ready-made face model runs. Our model's weights are not in the repo, so the button "What does our own model say?" only appears if you train it yourself. The first start downloads the weights of the ready-made model (internet needed). Without the big gallery and its scale, the demo shows the raw score instead of the %. How the demo works: [docs/demo.md](docs/demo.md).

## Poster and paper

Both are in German, with the title *Welchem Promi siehst du ähnlich? Gesichtserkennung mit wenigen Fotos pro Person*.

- Poster (A1): [docs/poster/Bouazza_Tsigka_Celebrity-Lookalike_Poster_A1.pdf](docs/poster/Bouazza_Tsigka_Celebrity-Lookalike_Poster_A1.pdf)
- Paper (4 pages): [paper/paper.pdf](paper/paper.pdf), LaTeX source in [paper/](paper/).
- Submitted to the student proceedings: https://github.com/dmu1981/AAIProceedings_WS2627/pull/3

## Status

Status: poster and paper final (Dec 2026), paper submitted to the proceedings. Open: KI-Con (11 Jan 2027). Done: the experiments, the error analysis, the demo, the paper and the poster. All decisions and results are in [docs/decisions.md](docs/decisions.md).

## Limitations

- CelebA and LFW are not representative (mostly celebrities and public figures, skewed in age, gender and skin tone).
- Photos of men are found again more often than photos of women (`docs/decisions.md`, "Error analysis with the attributes").
- Only 3 seeds per result, and the GPU does not give exactly the same numbers for the same seed (about 1 point). The ArcFace setting was chosen with one seed, so the choice between these close settings is mostly chance.
- Cross-entropy was not tuned, so the second comparison favors ArcFace a bit.
- The demo galleries are small and one-sided: most of the 119 people come from Pins (mostly young, western actors); the other 1628 people in the big gallery come from LFW, with photos about 20 years old.
- The demo checks (#104) use photos from the same sources as the gallery, often from the same photo series, so their Top 1 is probably a bit too high for visitor photos.
- The demo runs locally and does not store visitor photos. Similarity scores are cosine similarities, not probabilities.

## Use of AI tools

We used Claude (Anthropic) and Claude Code as helpers, for texts (exposé, plan, README, decision log, drafts of the paper and the poster, the German translation of the paper), for the poster layout and for writing and testing code. We planned every step ourselves, reviewed and ran all code, and made the decisions about the experiments, the settings and the interpretation of the results. This section lists what AI helped with, and we update it when that changes.

## License

MIT for our code (see [LICENSE](LICENSE)). The datasets (CelebA, LFW, Pins) and the pre-trained models (facenet-pytorch, trained on VGGFace2) have their own terms; see `docs/decisions.md`, "2026-11-03: Dataset licenses" and "2026-11-29: License of the ready-made face model". The poster photos `example_face.jpg` (CC BY-SA 4.0) and `millie_bobby_brown_wikimedia.jpg` (CC BY 4.0) are by others: details in [docs/poster/figures/CREDITS.md](docs/poster/figures/CREDITS.md).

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
