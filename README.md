# Decodable, Not Transferable: Latent Actions Across Worlds

Code for the paper by Alessio Colombo, May Lee, Elyanne Oey, Isabelle A. Kampono,
Stipe Frkovic, Dheeraj Varghese and Cees G. M. Snoek (University of Amsterdam),
NeurIPS 2026 Workshop *PTA: From Pretrained Representations to Acting Agents*.

Paper: [arXiv:2612.06101](https://arxiv.org/abs/2612.06101) · [OpenReview](https://openreview.net/forum?id=xm1HUPnL4w) · Project page: <https://sland0r.github.io/decodable-not-transferable/>

> Latent action models aim to make unlabeled video useful for learning
> controllable world models by inferring latent actions from visual transitions.
> For these latents to serve as reusable action representations, however, their
> semantics must remain consistent across changes in visual context and
> environment. We ask what action-related structure can be identified in
> pretrained latent action model representations, and whether this structure can
> support action prediction in known and unknown environments. We answer it as
> three nested questions: (i) how is action information *encoded* in the latents,
> (ii) is it *decodable* into actions inside a seen environment, and (iii) does
> the same decoder *transfer* to an environment never seen during probe fitting?
> We evaluate two recent latent action models, AdaWorld and Olaf-World, on a
> 193-game Stable Retro corpus and a subset of Open Pixels2Play. We find that
> action labels can be predicted from the latents, but the signal is weakly
> linearly separable and entangled with game-related variation. There is a
> substantial drop in action prediction performance on unseen environments
> compared to known environments, mostly for nonlinear probes. Moreover, a
> generic video tokenizer carries the strongest *within-game* action signal of
> any representation we test, suggesting that such decodability may reflect
> generic visual dynamics rather than an action-specific inductive bias of latent
> action models.

The repository contains everything needed to rebuild the paper's numbers from
raw data: the Retro data collector, latent extraction for AdaWorld, Olaf-World
and VideoFlexTok, every analysis, and a renderer that prints each table next to
the published values. No data, latents or model weights are redistributed.

## What reproduces what

Every artifact has a recipe (`atomic-action reproduce <artifact>`, or
`make <artifact>`) that runs the exact command chain behind it; `--dry-run`
prints it.

| Claim | Artifacts |
|---|---|
| Q1: action information is present but not axis-aligned; latents are low-rank scene descriptors | Table 1, Figures 1-2, Tables 10-11 and 19-20, Figures 5-8 |
| Q2: actions are decodable inside the training environments, more so with depth | Table 2, Figure 3, Tables 12-14 |
| Q3: the decoder does not transfer to held-out games, least of all the deep one | Figure 1, Tables 3-4, Table 8 |
| The failure to transfer does not depend on the frame spacing | Table 6 |
| VideoFlexTok along its token prefix | Tables 15-18 |
| Latents encode visual content | Table 21, Figures 9-10 |
| Setup | Table 5 (configuration), Table 7 (P2P subset), Table 9 (game list), Figure 4 (sampling diagram, not generated) |

`atomic-action reproduce --list` shows every artifact with its steps, and
`atomic-action status` which ones have results on disk.

## Install

Python >= 3.9 on Linux. The analysis stages need only the base install:

```bash
git clone https://github.com/Sland0r/decodable-not-transferable-across-worlds.git
cd decodable-not-transferable-across-worlds
pip install -e '.[all]'          # analysis, figures, P2P download, tests
pytest                           # synthetic-data tests, a few minutes on CPU
```

Data collection and latent extraction need extra dependencies, and the three
encoders have different requirements. We used one environment per row:

| Stage | Install | Notes |
|---|---|---|
| Retro collection | `pip install -e '.[retro]'` | CPU; import your ROMs (`docs/DATA.md`) |
| AdaWorld / Olaf-World extraction | `pip install -e '.[lam]'` plus the requirements of the upstream repositories | GPU |
| VideoFlexTok extraction | `pip install -e '.[videoflextok]'` and `pip install -e third_party/ml-videoflextok` | GPU, PyTorch with FlexAttention (>= 2.5) |

```bash
scripts/fetch_upstream.sh       # upstream model code at the pinned commits -> third_party/
scripts/fetch_checkpoints.sh    # LAM checkpoints at the pinned revisions -> checkpoints/
```

## Running

Paths default to `./data`, `./results`, `./third_party` and `./checkpoints`.
To put data elsewhere, copy `configs/paths.example.yaml` to `configs/paths.yaml`,
or set `ATOMIC_ACTION_<NAME>` variables; `atomic-action paths` shows the result.

```bash
# 1. Data (CPU)
atomic-action reproduce all --stage data --env retro      # Retro corpus, in the retro environment
atomic-action reproduce all --stage data --env analysis   # cycle check, P2P download

# 2. Latents (GPU)
atomic-action reproduce all --stage extract --env lam
atomic-action reproduce all --stage extract --env videoflextok
atomic-action reproduce all --stage extract --env analysis   # dequantise the VideoFlexTok tokens

# 3. Analyses, tables and figures (GPU recommended)
atomic-action reproduce all --stage analyse render
```

A single artifact works the same way, e.g. `atomic-action reproduce table-3`;
steps whose outputs exist are skipped. Results land in `results/`: the tables as
Markdown and LaTeX with the published values side by side
(`results/tables/tables.md`), a per-table count of cells inside tolerance
(`results/tables/comparison.md`), and the figures in `results/figures/`.
`examples/slurm/job.sbatch` is a template for running a stage on a SLURM cluster.

To check that everything runs before committing GPU hours,
`atomic-action reproduce all --smoke` runs the whole chain on a 4-game corpus and
two P2P sessions with a few epochs per model (about 15 minutes on one H100;
see `docs/REPRODUCTION.md`, "Tested"). Its numbers are not comparable with the
paper's.

**Expect agreement, not identity.** The Retro corpus is regenerated by a random
controller, and the paper's was collected unseeded, so a rerun draws different
frames from the same distribution. The comparison report applies the tolerances
in `atomic_action/report/paper_values.py`.

### Compute

Measured on one NVIDIA H100 for the full corpus (193 games, 3,860 clips; P2P
999,720 pairs):

| Step | Time |
|---|---|
| Retro collection | ~16 CPU-hours (one process; `--workers` parallelises over games) |
| AdaWorld / Olaf-World extraction, Retro | ~5 GPU-hours each, plus the same again for the null-transition dumps |
| VideoFlexTok tokenisation, Retro | ~15 GPU-hours |
| Probes and structure, per Retro encoder | ~2 hours |
| SAE sweep, per encoder | ~3 hours |
| Visual content prediction, per encoder | ~7 hours (Retro), ~11 hours per flow cell (P2P) |

The P2P download is about 53 GB.

## Repository layout

```
atomic_action/
  data/       Retro collector, P2P downloader, label taxonomy, latent loader
  extract/    stage 2: one module per encoder, VideoFlexTok dequantisation, cycle check
  analysis/   probes, PCA/Fisher, entanglement, SAEs, visual content prediction, splits
  models/     the top-k sparse autoencoder
  figures/    Figures 1-3 and 5-10
  report/     the published values and the table renderer
  reproduce.py  the recipes: the exact command chain behind every artifact
configs/      game lists, held-out split, P2P session list, RetroAct annotations, paths
scripts/      fetch the upstream code and checkpoints
docs/         DATA.md, LATENTS.md, REPRODUCTION.md, IMPLEMENTATION_NOTES.md
tests/        unit and end-to-end tests on synthetic data
```

`docs/IMPLEMENTATION_NOTES.md` lists every detail the paper does not state and
the places where its text and the code that produced its numbers differ.

## Citation

```bibtex
@inproceedings{colombo2026decodable,
  title         = {Decodable, Not Transferable: Latent Actions Across Worlds},
  author        = {Colombo, Alessio and Lee, May and Oey, Elyanne and Kampono, Isabelle A. and
                   Frkovic, Stipe and Varghese, Dheeraj and Snoek, Cees G. M.},
  booktitle     = {NeurIPS 2026 Workshop on From Pretrained Representations to Acting Agents (PTA)},
  year          = {2026},
  eprint        = {2612.06101},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.06101}
}
```

## License

The code is released under the MIT license (`LICENSE`). The upstream model code,
weights, emulator and datasets it uses keep their own licenses, listed in
`THIRD_PARTY_NOTICES.md`; in particular, the VideoFlexTok code is for
non-commercial use only. Game ROMs are not included.
