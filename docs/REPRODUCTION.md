# Reproduction

The protocol lives in one place: the recipes of `atomic_action/reproduce.py`.
This document lists them; `atomic-action reproduce <artifact> --dry-run` prints
the same commands with your resolved paths. Paths are set as described in
`README.md` (`configs/paths.yaml`, `ATOMIC_ACTION_*`, or `--<name>`).

## Order and environments

1. **Data** (`--stage data`): `generate-retro` in an environment with
   `stable-retro` and your ROMs; `check-retro-cycles` and `download-p2p` in the
   analysis environment.
2. **Extraction** (`--stage extract`, GPU): the AdaWorld/Olaf-World steps
   (`--env lam`) and the VideoFlexTok step (`--env videoflextok`) in their own
   environments, then `convert-videoflextok` (`--env analysis`).
3. **Analysis and rendering** (`--stage analyse render`), in the analysis
   environment; a GPU speeds up the probes, SAEs and visual decoders.

`reproduce` runs only the steps whose outputs are missing (`--force` re-runs
the requested steps but not their dependencies;
`render-tables` always re-runs, so the tables reflect every result on disk),
follows dependencies (a table pulls in its analyses, which pull in extraction
and data), and with `--keep-going` continues past a failed step. Each step is a
plain `python -m atomic_action.<module>` command and can be run by hand.

## How the published numbers map to result files

- `results/structure/`, `probes/`, `per_game/`, `entanglement/`,
  `composition/`: written by `analysis.run`, one file per dump, probe depth and
  split (`docs/IMPLEMENTATION_NOTES.md` explains the protocol).
- `results/sae/`: the SAE sweeps; `results/visual/`: Table 21.
- `atomic_action/report/tables.py` reads these and renders every table with the
  published value next to each cell (`results/tables/tables.md`) and a summary
  of the cells inside tolerance (`results/tables/comparison.md`). Table 3 also
  checks that its two columns come from one fitted probe.
- `results/figures/`: the figures, named as in the paper's source.

The frame-pair rule of each step is part of the recipe (`--latent-key`); the
main-text analyses use the default, per-action spacing.

## Artifacts and steps

| Artifact | Steps |
|---|---|
| table-1 | `analyse-retro-adaworld`, `analyse-retro-olafworld`, `analyse-retro-videoflextok`, `analyse-retro-adaworld-null`, `analyse-retro-olafworld-null`, `analyse-retro-videoflextok-null` |
| table-2 | `analyse-retro-adaworld`, `analyse-retro-olafworld`, `analyse-retro-videoflextok`, `analyse-retro-adaworld-null`, `analyse-retro-olafworld-null`, `analyse-retro-videoflextok-null`, `analyse-p2p-adaworld`, `analyse-p2p-olafworld` |
| table-3 | `q3-within-adaworld`, `q3-cross-adaworld`, `q3-within-olafworld`, `q3-cross-olafworld`, `q3-within-videoflextok`, `q3-cross-videoflextok` |
| table-4 | `q3-within-adaworld`, `q3-cross-adaworld`, `q3-within-olafworld`, `q3-cross-olafworld`, `q3-within-videoflextok`, `q3-cross-videoflextok`, `analyse-retro-adaworld`, `analyse-retro-olafworld`, `analyse-retro-videoflextok` |
| table-5 | model and extraction configuration; rendered as published |
| table-6 | `analyse-retro-adaworld`, `analyse-retro-olafworld`, `analyse-retro-adaworld-fixed`, `analyse-retro-olafworld-fixed`, `heldout-retro-adaworld`, `heldout-retro-adaworld-fixed`, `heldout-retro-olafworld`, `heldout-retro-olafworld-fixed` |
| table-7 | `analyse-p2p-adaworld`, `analyse-p2p-olafworld` |
| table-8 | `q3-within-adaworld`, `q3-cross-adaworld`, `q3-within-olafworld`, `q3-cross-olafworld`, `q3-within-videoflextok`, `q3-cross-videoflextok` |
| table-9 | the game list, configs/retro_games.txt with configs/heldout_games.txt marked |
| table-10 | `sae-adaworld`, `sae-olafworld`, `sae-videoflextok`, `sae-videoflextok-1536` |
| table-11 | `sae-adaworld`, `sae-olafworld`, `sae-videoflextok` |
| table-12 | `analyse-retro-adaworld`, `analyse-retro-olafworld`, `analyse-retro-videoflextok` |
| table-13 | `analyse-p2p-adaworld`, `analyse-p2p-olafworld` |
| table-14 | `analyse-p2p-adaworld`, `analyse-p2p-olafworld` |
| table-15 | `analyse-retro-videoflextok` |
| table-16 | `analyse-retro-videoflextok` |
| table-17 | `analyse-retro-videoflextok` |
| table-18 | `analyse-retro-videoflextok` |
| table-19 | `analyse-retro-adaworld-fixed`, `analyse-retro-olafworld-fixed`, `analyse-retro-videoflextok`, `analyse-p2p-adaworld`, `analyse-p2p-olafworld` |
| table-20 | `analyse-retro-adaworld`, `analyse-retro-olafworld`, `analyse-retro-videoflextok`, `analyse-p2p-adaworld`, `analyse-p2p-olafworld` |
| table-21 | `visual-retro-adaworld-color`, `visual-p2p-adaworld-color`, `visual-retro-adaworld-reconst`, `visual-p2p-adaworld-reconst`, `visual-retro-adaworld-flow`, `visual-p2p-adaworld-flow`, `visual-retro-olafworld-color`, `visual-p2p-olafworld-color`, `visual-retro-olafworld-reconst`, `visual-p2p-olafworld-reconst`, `visual-retro-olafworld-flow`, `visual-p2p-olafworld-flow`, `visual-retro-videoflextok-color`, `visual-retro-videoflextok-reconst`, `visual-retro-videoflextok-flow` |
| fig-1 | `fig-1` |
| fig-2 | `fig-2` |
| fig-3 | `fig-3` |
| fig-4 | hand-drawn diagram of the 16 + 4 frame cycle; not generated |
| fig-5 | `fig-5` |
| fig-6 | `fig-6` |
| fig-7 | `fig-7` |
| fig-8 | `fig-8` |
| fig-9 | `fig-9` |
| fig-10 | `fig-9`, `fig-10-adaworld`, `fig-10-olafworld` |

### Stage: data

**`generate-retro`** (retro): 193 games x 20 rollouts x 4,000 frames (configs/retro_games.txt)
```
python -m atomic_action.data.generate_retro --out $RETRO
```
**`check-retro-cycles`** (analysis): every cycle must be 16 no-op + 4 action frames
```
python -m atomic_action.extract.check_cycles --data-root $RETRO
```
**`download-p2p`** (analysis): the 291-session Open-P2P subset (configs/p2p_sessions.txt)
```
python -m atomic_action.data.download_p2p --out $P2P --sessions configs/p2p_sessions.txt
```

### Stage: extract

**`extract-retro-adaworld`** (lam, GPU): both frame-pair rules are stored in every file
```
python -m atomic_action.extract.retro_adaworld --data-root $RETRO --save-dir $LATENTS/retro_adaworld --strict-cycles
```
**`extract-retro-adaworld-null`** (lam, GPU): both frame-pair rules are stored in every file; null transition: the source frame twice
```
python -m atomic_action.extract.retro_adaworld --data-root $RETRO --save-dir $LATENTS/retro_adaworld_null --strict-cycles --null-transition
```
**`extract-p2p-adaworld`** (lam, GPU)
```
python -m atomic_action.extract.p2p --p2p-dir $P2P --save-dir $LATENTS/p2p_adaworld --model adaworld --variant align --pair-stride 1 --resize-mode cover --sessions-from configs/p2p_sessions.txt
```
**`extract-retro-olafworld`** (lam, GPU): both frame-pair rules are stored in every file
```
python -m atomic_action.extract.retro_olafworld --data-root $RETRO --save-dir $LATENTS/retro_olafworld --strict-cycles
```
**`extract-retro-olafworld-null`** (lam, GPU): both frame-pair rules are stored in every file; null transition: the source frame twice
```
python -m atomic_action.extract.retro_olafworld --data-root $RETRO --save-dir $LATENTS/retro_olafworld_null --strict-cycles --null-transition
```
**`extract-p2p-olafworld`** (lam, GPU)
```
python -m atomic_action.extract.p2p --p2p-dir $P2P --save-dir $LATENTS/p2p_olafworld --model olafworld --variant align --pair-stride 1 --resize-mode cover --sessions-from configs/p2p_sessions.txt
```
**`extract-retro-videoflextok`** (videoflextok, GPU): FSQ token ids of the 17-frame windows
```
python -m atomic_action.extract.retro_videoflextok --data-root $RETRO --out-root $LATENTS/retro_videoflextok_tokens --retroact-csv configs/RetroAct.csv --batch-size 1 --precision fp32
```
**`convert-videoflextok`** (analysis): dequantised 256x6 = 1536-d vectors of the action latent frame
```
python -m atomic_action.extract.videoflextok_to_latents --src-root $LATENTS/retro_videoflextok_tokens --dst-root $LATENTS/retro_videoflextok
```

### Stage: analyse

**`analyse-retro-adaworld`** (analysis): per-action rule, random 80/20 over all games, every stage
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_adaworld --model adaworld --dataset retro --results $RESULTS --hidden-layers 0 1 2
```
**`analyse-retro-adaworld-null`** (analysis)
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_adaworld_null --model adaworld_null --dataset retro --results $RESULTS --stages structure probes --hidden-layers 0 1 2
```
**`analyse-retro-adaworld-fixed`** (analysis): fixed 4-frame rule: pair-rule comparison and the PCA table
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_adaworld --model adaworld --latent-key fixed --dataset retro --results $RESULTS --stages structure probes --hidden-layers 0 1 2
```
**`heldout-retro-adaworld`** (analysis): 39 held-out games, trained on every row of the 154 others
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_adaworld --model adaworld --latent-key per_action --dataset retro --results $RESULTS --stages probes --split heldout --hidden-layers 0 1 2
```
**`heldout-retro-adaworld-fixed`** (analysis): 39 held-out games, trained on every row of the 154 others
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_adaworld --model adaworld --latent-key fixed --dataset retro --results $RESULTS --stages probes --split heldout --hidden-layers 0 1 2
```
**`analyse-retro-olafworld`** (analysis): per-action rule, random 80/20 over all games, every stage
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_olafworld --model olafworld --dataset retro --results $RESULTS --hidden-layers 0 1 2 --head align
```
**`analyse-retro-olafworld-null`** (analysis)
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_olafworld_null --model olafworld_null --dataset retro --results $RESULTS --stages structure probes --hidden-layers 0 1 2 --head align
```
**`analyse-retro-olafworld-fixed`** (analysis): fixed 4-frame rule: pair-rule comparison and the PCA table
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_olafworld --model olafworld --latent-key fixed --dataset retro --results $RESULTS --stages structure probes --hidden-layers 0 1 2 --head align
```
**`heldout-retro-olafworld`** (analysis): 39 held-out games, trained on every row of the 154 others
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_olafworld --model olafworld --latent-key per_action --dataset retro --results $RESULTS --stages probes --split heldout --hidden-layers 0 1 2 --head align
```
**`heldout-retro-olafworld-fixed`** (analysis): 39 held-out games, trained on every row of the 154 others
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_olafworld --model olafworld --latent-key fixed --dataset retro --results $RESULTS --stages probes --split heldout --hidden-layers 0 1 2 --head align
```
**`analyse-retro-videoflextok`** (analysis): token-prefix sweep: 8..256 tokens x 6 channels, from one load
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_videoflextok --model videoflextok --dataset retro --results $RESULTS --sweep-features 48 96 192 384 768 1536 --hidden-layers 0 1 2 3
```
**`analyse-retro-videoflextok-null`** (analysis): null transition: the latent frame before the action block
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_videoflextok_tokens --model videoflextok_null --vft-latent-frame 1 --dataset retro --results $RESULTS --stages structure probes --hidden-layers 0 1 2
```
**`q3-within-adaworld`** (analysis): within: 80% of the 154 training games' samples, scored on the other 20%
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_adaworld --model adaworld --dataset retro --results $RESULTS --stages probes --split random --games-list configs/train_games.txt --hidden-layers 0 1 2
```
**`q3-cross-adaworld`** (analysis): cross: the same fit, scored on the 39 held-out games
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_adaworld --model adaworld --dataset retro --results $RESULTS --stages probes --split heldout_matched --hidden-layers 0 1 2
```
**`q3-within-olafworld`** (analysis): within: 80% of the 154 training games' samples, scored on the other 20%
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_olafworld --model olafworld --dataset retro --results $RESULTS --stages probes --split random --games-list configs/train_games.txt --hidden-layers 0 1 2 --head align
```
**`q3-cross-olafworld`** (analysis): cross: the same fit, scored on the 39 held-out games
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_olafworld --model olafworld --dataset retro --results $RESULTS --stages probes --split heldout_matched --hidden-layers 0 1 2 --head align
```
**`q3-within-videoflextok`** (analysis): within: 80% of the 154 training games' samples, scored on the other 20%
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_videoflextok --model videoflextok --dataset retro --results $RESULTS --stages probes --split random --games-list configs/train_games.txt --hidden-layers 0 1 2
```
**`q3-cross-videoflextok`** (analysis): cross: the same fit, scored on the 39 held-out games
```
python -m atomic_action.analysis.run --latents $LATENTS/retro_videoflextok --model videoflextok --dataset retro --results $RESULTS --stages probes --split heldout_matched --hidden-layers 0 1 2
```
**`analyse-p2p-adaworld`** (analysis)
```
python -m atomic_action.analysis.run --latents $LATENTS/p2p_adaworld --dataset p2p --model adaworld --results $RESULTS --hidden-layers 0 1 2 3
```
**`analyse-p2p-olafworld`** (analysis)
```
python -m atomic_action.analysis.run --latents $LATENTS/p2p_olafworld --dataset p2p --model olafworld --results $RESULTS --hidden-layers 0 1 2 3
```
**`sae-adaworld`** (analysis): top-k SAE, F=256, k in 1..64, fixed rule
```
python -m atomic_action.analysis.sae --latents $LATENTS/retro_adaworld --latent-key fixed --out $RESULTS/sae/adaworld.json
```
**`sae-raw-adaworld`** (analysis): raw-latent reference lines of Figure 2 (per-action rule, no SAE)
```
python -m atomic_action.analysis.sae --latents $LATENTS/retro_adaworld --latent-key per_action --k --out $RESULTS/sae/adaworld_raw_per_action.json
```
**`sae-olafworld`** (analysis): top-k SAE, F=256, k in 1..64, fixed rule
```
python -m atomic_action.analysis.sae --latents $LATENTS/retro_olafworld --latent-key fixed --out $RESULTS/sae/olafworld.json --head align
```
**`sae-raw-olafworld`** (analysis): raw-latent reference lines of Figure 2 (per-action rule, no SAE)
```
python -m atomic_action.analysis.sae --latents $LATENTS/retro_olafworld --latent-key per_action --k --out $RESULTS/sae/olafworld_raw_per_action.json --head align
```
**`sae-videoflextok`** (analysis): F=512 over the 32x6 = 192-d prefix
```
python -m atomic_action.analysis.sae --latents $LATENTS/retro_videoflextok --max-features 192 --out $RESULTS/sae/videoflextok_192.json
```
**`sae-videoflextok-1536`** (analysis): F=12,288 over the full 1536-d latent (note under Table 10)
```
python -m atomic_action.analysis.sae --latents $LATENTS/retro_videoflextok --out $RESULTS/sae/videoflextok_1536.json
```
**`visual-retro-adaworld-color`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_adaworld --frames-root $RETRO --target color --latent-key fixed --hidden-layers 2 --out $RESULTS/visual/retro_adaworld_color.json
```
**`visual-p2p-adaworld-color`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/p2p_adaworld --frames-root $P2P --target color --hidden-layers 2 --out $RESULTS/visual/p2p_adaworld_color.json
```
**`visual-retro-adaworld-reconst`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_adaworld --frames-root $RETRO --target reconst --latent-key fixed --hidden-layers 2 --out $RESULTS/visual/retro_adaworld_reconst.json
```
**`visual-p2p-adaworld-reconst`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/p2p_adaworld --frames-root $P2P --target reconst --hidden-layers 2 --out $RESULTS/visual/p2p_adaworld_reconst.json
```
**`visual-retro-adaworld-flow`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_adaworld --frames-root $RETRO --target flow --latent-key fixed --hidden-layers 2 --out $RESULTS/visual/retro_adaworld_flow.json
```
**`visual-p2p-adaworld-flow`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/p2p_adaworld --frames-root $P2P --target flow --hidden-layers 2 --out $RESULTS/visual/p2p_adaworld_flow.json
```
**`visual-retro-olafworld-color`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_olafworld --frames-root $RETRO --target color --latent-key fixed --hidden-layers 2 --out $RESULTS/visual/retro_olafworld_color.json --head align
```
**`visual-p2p-olafworld-color`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/p2p_olafworld --frames-root $P2P --target color --hidden-layers 2 --out $RESULTS/visual/p2p_olafworld_color.json
```
**`visual-retro-olafworld-reconst`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_olafworld --frames-root $RETRO --target reconst --latent-key fixed --hidden-layers 2 --out $RESULTS/visual/retro_olafworld_reconst.json --head align
```
**`visual-p2p-olafworld-reconst`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/p2p_olafworld --frames-root $P2P --target reconst --hidden-layers 2 --out $RESULTS/visual/p2p_olafworld_reconst.json
```
**`visual-retro-olafworld-flow`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_olafworld --frames-root $RETRO --target flow --latent-key fixed --hidden-layers 2 --out $RESULTS/visual/retro_olafworld_flow.json --head align
```
**`visual-p2p-olafworld-flow`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/p2p_olafworld --frames-root $P2P --target flow --hidden-layers 2 --out $RESULTS/visual/p2p_olafworld_flow.json
```
**`visual-retro-videoflextok-color`** (analysis): closed-form OLS for colour/reconstruction at 1536 dims
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_videoflextok_tokens --frames-root $RETRO --target color --decoder ols --out $RESULTS/visual/retro_videoflextok_color.json
```
**`visual-retro-videoflextok-reconst`** (analysis): closed-form OLS for colour/reconstruction at 1536 dims
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_videoflextok_tokens --frames-root $RETRO --target reconst --decoder ols --out $RESULTS/visual/retro_videoflextok_reconst.json
```
**`visual-retro-videoflextok-flow`** (analysis)
```
python -m atomic_action.analysis.visual --latents-root $LATENTS/retro_videoflextok_tokens --frames-root $RETRO --target flow --decoder mlp --out $RESULTS/visual/retro_videoflextok_flow.json
```

### Stage: render

**`render-tables`** (analysis): every table, with the published value and a pass/fail mark per cell
```
python -m atomic_action.report.tables --results $RESULTS --out $TABLES/tables.md --latex $TABLES/tables.tex --report $TABLES/comparison.md
```
**`fig-1`** (analysis)
```
python -m atomic_action.figures.ladder --results $RESULTS --out $FIGURES/fig2_q1q2q3_ladder.png
```
**`fig-2`** (analysis)
```
python -m atomic_action.figures.sae_curves --fisher-pair AdaWorld=$RESULTS/sae/adaworld.json Olaf-World=$RESULTS/sae/olafworld.json --raw-ref AdaWorld=$RESULTS/sae/adaworld_raw_per_action.json Olaf-World=$RESULTS/sae/olafworld_raw_per_action.json --out $FIGURES --pair-out sae_fisher_lams.png
```
**`fig-3`** (analysis)
```
python -m atomic_action.figures.umap_game_action --latents $LATENTS/retro_videoflextok --out $FIGURES/umap_game_action.png
```
**`fig-5`** (analysis)
```
python -m atomic_action.figures.sae_curves --results-json $RESULTS/sae/adaworld.json --name adaworld --out $FIGURES
```
**`fig-6`** (analysis)
```
python -m atomic_action.figures.sae_curves --results-json $RESULTS/sae/olafworld.json --name olafworld --out $FIGURES
```
**`fig-7`** (analysis)
```
python -m atomic_action.figures.sae_curves --results-json $RESULTS/sae/videoflextok_192.json --name videoflextok_192 --out $FIGURES
```
**`fig-8`** (analysis): four panels; the LAMs on the fixed rule
```
python -m atomic_action.figures.pca_curves --combined --latent-key fixed --latents-root $LATENTS --out $FIGURES/fig13_pca_variance.png
```
**`fig-9`** (analysis): 10,000 rows, 10 games, seed 42 (the defaults); also Figure 10 (c, f)
```
python -m atomic_action.figures.embeddings --latents $LATENTS/retro_videoflextok --method umap --per-game --per-game-method umap --min-samples 20 --out $FIGURES/embeddings_retro_videoflextok
```
**`fig-10-adaworld`** (analysis)
```
python -m atomic_action.figures.embeddings --latents $LATENTS/retro_adaworld --latent-key fixed --method umap --out $FIGURES/embeddings_retro_adaworld
```
**`fig-10-olafworld`** (analysis)
```
python -m atomic_action.figures.embeddings --latents $LATENTS/retro_olafworld --latent-key fixed --method umap --out $FIGURES/embeddings_retro_olafworld --head align
```

## Tested

This release was checked in two ways before publication.

**The whole pipeline on smoke inputs** (`atomic-action reproduce all --smoke`).
Every step ran from raw data to rendered tables and figures:

| Stage | Input | Result | Time |
|---|---|---|---|
| `generate-retro` | the 4 games of `configs/smoke_games.txt`, 2 rollouts of 2,000 frames | 8 clips; `check-retro-cycles`: 800/800 cycles on-script | 62 s (CPU) |
| `download-p2p --limit 2` | the first two sessions of `configs/p2p_sessions.txt` | `annotation.proto` + `video.mp4` each | 24 s |
| AdaWorld, Olaf-World extraction (real and null, Retro and P2P) | the 8 clips; 400 frames per P2P session | 72-78 `per_action` and 100 `fixed` rows per clip; 399 pairs per session | 4 min (H100) |
| VideoFlexTok extraction and dequantisation | the 8 clips | 518 windows | 3.5 min (H100), plus the weight download on first use |
| Analyses, SAEs, visual content, tables, figures | everything above, 1-2 epochs | every step of every artifact; `atomic-action status` all `ok` | 7 min (H100) |

The smoke run checks that the code runs end to end, not the numbers. Its tables
show the published value next to each cell, but four games and two epochs do not
reproduce them, and cells with no smoke input (SAE k other than 1 and 4, the
13 P2P games outside the two sessions) are printed as missing. Software: Python
3.10, PyTorch 2.8 (VideoFlexTok, stable-retro 0.9.5) and 2.12 (LAMs, analyses),
NumPy 1.26/2.2, scikit-learn 1.6. The unit tests (`pytest`) pass in a clean
Python 3.9 environment with the base install.

**The published numbers from the paper's own latents.** The original
VideoFlexTok dump (547,314 windows, 193 games) was run through
`analyse-retro-videoflextok` (structure and entanglement stages, all six
prefix widths; 25 min on 32 CPU cores). All 77 cells it produces (Tables 16
and 17, and the VideoFlexTok cells of Tables 1, 19 and 20) equal the published
values to the printed precision. The other latent dumps of the paper were not
kept, so the remaining tables were checked only on the smoke inputs above.
