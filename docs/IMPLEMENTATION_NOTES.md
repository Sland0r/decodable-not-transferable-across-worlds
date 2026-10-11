# Implementation notes

Details of the experiments that the paper does not state, and the places where
its text and the code that produced its numbers differ. Where they differ, the
code is the reference: it is what produced the published tables and figures, and
the recipes in `atomic_action/reproduce.py` run it unchanged. Table and figure
numbers follow the camera-ready.

## 1. Where the paper's text and the code differ

| # | Paper text | What the code does (and what produced the numbers) |
|---|---|---|
| 1.1 | VideoFlexTok vectors are "the continuous pre-quantization FSQ vectors" (Sec. 2.1, App. A). | The tokenizer stores FSQ token ids; they are dequantised to their codebook values on the per-channel grid in `[-1, 1]` (`extract/videoflextok_to_latents.py`). The vectors are therefore the quantised codes, still real-valued and 6 per token. |
| 1.2 | Null-transition latents come from pairs "in which both frames are identical". | AdaWorld and Olaf-World: the source frame is encoded twice (`--null-transition`). VideoFlexTok encodes a 17-frame window, so its null latent is the latent frame *before* the action block of the same window (frames 1-4, all idle; `--vft-latent-frame 1`). A LAM null dump has the rows of the real one, except that it keeps the last cycle of a clip when that cycle's per-action target lies past the last frame (at most one row per clip). |
| 1.3 | Table 10's caption says Table 2 "uses an sklearn logistic probe for its linear column". | True for the P2P block (`MultiOutputClassifier(LogisticRegression)`, one-vs-rest, lbfgs, C=1, 1000 iterations). The Retro linear cells, like all Retro probes, are a `torch.nn.Linear` trained with Adam (Section 3). |
| 1.4 | Table 11: both statistics are "one-vs-rest, maximized over classes". | Pearson correlation is one-vs-rest, maximised over classes. The Fisher score is the multiclass ratio (between-class over within-class variance over all classes), the same statistic as the Fisher row of Table 1. |
| 1.5 | Sec. 2.2: the 193 titles were hand-picked, and a ROM was skipped only when none of the four buttons mapped. | The games are the RetroAct platformers whose control annotation fits the four-class scheme and whose ROM was imported (`select_from_retroact()` in `data/generate_retro.py`). The list (`configs/retro_games.txt`) is the paper's. |
| 1.6 | 20 rollouts of 4,000 "steps". | 4,000 frames: 1,000 agent steps of 4 frames, every frame recorded. |
| 1.7 | Sec. 2.2 / Table 1: Retro numbers use per-action frame spacing. | True for the main text. The following use the fixed 4-frame spacing: the LAM rows of Table 19 and the PCA curves of Figure 8, the SAE sweeps (Tables 10-11, Figures 2 and 5-6, as Table 10's caption states), the LAM global projections of Figure 10, and the Retro LAM cells of Table 21. The reference lines of Figure 2 are per-action (the action reference is the Fisher row of Table 1). |
| 1.8 | Table 6 compares spacings "on the held-out games of Q3". | Its deltas are held-out minus random-split accuracy where both probes train on 100% of their training rows: the random arm on 80% of the samples of all 193 games, the held-out arm on every sample of the 154 training games. This is not the one-fit protocol of Table 3 (`heldout` vs `heldout_matched` in `analysis/splits.py`). |

### Internal inconsistencies of the camera-ready

The paper is frozen. These are reported, not changed:

- **VideoFlexTok MLP-1/MLP-2.** Table 2 prints 82.1/82.2 and Table 15 (256 tokens)
  81.9/82.4 for the same configuration: two runs of one setting that differ by
  run-to-run nondeterminism. The recipes produce both tables from one run.
- **Majority baselines.** Table 2's caption gives 30.6-31.0%, Sec. 2.3
  30.6-31.1% (within) and 29.4-29.5% (cross), Figure 1's caption 29.5-31.0%.
  Each is a different set of test sets; `report/tables.py` prints the reproduced
  range under Table 2, and Figure 1 draws its band from the random-split and
  held-out test sets.
- **Figure 1, Q1.** The "real latent" bars are the within cells of Table 3
  (45.3/49.5/66.5), not Table 1's real-latent row (45.1/48.7/65.6).
- **Table 11 note.** The note quotes Olaf-World's raw game max as 0.238; the table
  prints 0.231.
- **Figure 2 caption.** All reference lines are called dotted; the top-10 mean
  references are dash-dot.

## 2. Data

See `docs/DATA.md` for the corpora. Choices the paper does not state:

- **Retro controller.** `LEFT` is drawn at half the weight of the other actions;
  buttons annotated `none` in `configs/RetroAct.csv` are never drawn; `UP` and
  the secondary button are drawn and their cycles discarded; rollouts end at the
  first terminal frame without a reset; frames are padded to square, resized to
  256x256 (area interpolation) and stored as H.264 at 60 fps. The paper's corpus
  was collected without a seed; `generate-retro` seeds every (game, rollout), so a
  rerun matches the corpus in distribution, not frame by frame.
- **P2P.** Sessions are scaled to cover the encoder's input and centre-cropped;
  keys outside the 10 reported labels are ignored; a frame with none of them
  held is labelled `none`. Every consecutive frame pair is a sample.

## 3. Probes

- **Architecture.** Linear: `nn.Linear`. MLP-d: d hidden layers of 256 units with
  ReLU. Cross-entropy (Retro) or binary cross-entropy (P2P).
- **Training.** Adam, learning rate 1e-3, batch 256, 100 epochs, no validation
  split or early stopping; the reported number is the accuracy after the last
  epoch on the test split.
- **Splits.** Within-environment: a shuffled 80/20 split of the rows, so every
  game appears on both sides. Q3: the 39 games of `configs/heldout_games.txt`
  are the test set and the probe trains on the identical 80% subsample that the
  within run trains on, so the two columns of Table 3 are one fitted probe
  (`n_train` of the two result files must be equal; the table renderer checks).
- **Seeds.** 42 for every split, initialisation and minibatch order; one run per
  cell.
- **Per-game probes** (Tables 12, 13, 18) are fitted per game with the same
  settings; games with fewer than 20 labelled samples, or with one class only,
  are skipped. Mean, min and max are over games.
- **P2P metrics.** Exact match, Hamming loss, micro/macro F1 and per-key F1 on the
  test split; MLP-2 predictions threshold the sigmoid at 0.5.
- **Majority baseline.** The share of the commonest class in each test set.

## 4. Latent geometry

- **PCA** on the mean-centred, unstandardised latents (all rows).
- **Fisher ratio** per latent dimension: between-class over within-class
  variance, both divided by the sample count; the table reports the best
  dimension (`fisher_best_dim` is 0-based). On P2P only the single-key rows enter
  (one class per row).
- **Action centroid distances**: pairwise L2 distances between the four class
  means; Table 1 reports the smallest and the largest.
- **Entanglement**: the mean pairwise L2 distance between latents with the same
  action and different games, over the mean distance between latents with
  different actions in the same game. Each (game, action) group is subsampled to
  at most 1,000 rows (seed 42) before the pairwise distances. On P2P only the
  single-key rows enter, so that a row has one action.

## 5. Sparse autoencoders

- One hidden layer, ReLU, top-k mask, linear decoder, MSE. The input mean is a
  fixed buffer set to the training mean, subtracted before encoding and added
  back after decoding; decoder columns are unit-normalised at initialisation
  only. `--no-mean-centering` keeps the mean at zero (the k=1 ablation quoted in
  the SAE appendix).
- F=256 for the 32-d LAM latents, F=512 for the 192-d VideoFlexTok prefix;
  k in {1, 2, 4, 8, 16, 32, 64}; Adam 1e-3, batch 256, 100 epochs, seed 42.
- Probes on the sparse codes and on the raw latents: Adam, 50 epochs, depths 0
  and 3 (the "MLP" columns of Table 10 are MLP-3).
- "top-10" is the mean of the ten best features; dead features are those that
  never fire on the training rows.
- The F=12,288 run over the full 1536-d VideoFlexTok latent (note under Table 10)
  is the recipe `sae-videoflextok-1536`.

## 6. Visual content prediction (Table 21)

- Targets: a 256-bin-per-channel colour histogram of the target frame (768-d), a
  32x32 RGB thumbnail of it (3,072-d), and the Farneback optical flow between the
  two frames, computed at half resolution and downsampled 4x (a 32x32 field for
  256x256 frames).
- Colour and reconstruction: a 2-hidden-layer, 256-wide MLP. Flow: a
  transposed-convolution decoder (`base_channels=64`; 3.87M parameters at a 32-d
  input, more at 1536-d). Both arms (real latent, `N(0, 1)` input of the same
  shape) share one 80/20 split; Adam 1e-3, batch 256, 100 epochs; all rows.
- The two VideoFlexTok colour and reconstruction cells are the exact
  least-squares decoder scored against the train-mean predictor
  (`--decoder ols`): at 1536 dimensions a gradient-trained decoder does not
  converge in 100 epochs. The published OLS cells do not record the row fraction
  they used; the recipe uses all rows.

## 7. Projections (Figures 3, 9, 10)

10,000 labelled rows subsampled with seed 42, then 10 games drawn with seed 42;
UMAP with 15 neighbours, `min_dist` 0.1, seed 42. The per-game panels of
Figure 9 are UMAPs of one game's rows from that selection (52 rows for game 82,
72 for game 83). Figure 3 (a, b) uses the same selection; its panel (c) is
game 82 of the game list. UMAP coordinates depend on the library version and on
the corpus, so regenerated figures match the published ones in structure, not
point for point. Figure 4 is a hand-drawn diagram and is not generated.

## 8. Encoders

AdaWorld and Olaf-World are run at 256x256 on Retro (Olaf-World's checkpoint is
trained at 272x480; Table 5) and at their native sizes on P2P. Olaf-World
results use its `align` head. VideoFlexTok reads 17-frame windows at 256x256 and
keeps the latent frame aligned with the 4 action frames (`jump` windows advanced
by 10 frames); the 32x6 condition is the first 192 dimensions of that vector.
