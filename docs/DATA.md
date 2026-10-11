# Data

The paper uses two datasets: a Retro corpus collected with this repository, and
a 291-session subset of Open Pixels2Play (P2P). Neither is redistributed here:
the Retro corpus is regenerated from game ROMs you supply, and the P2P sessions
are downloaded from Hugging Face. Paths below are the defaults; change them in
`configs/paths.yaml` (copy `configs/paths.example.yaml`), with
`ATOMIC_ACTION_<NAME>` environment variables, or per command with `--<name>`.
`atomic-action paths` shows what resolved.

## Retro (collected here)

**193 platformers** over five consoles (98 NES, 63 SNES, 24 Master System,
7 Game Boy, 1 Atari 2600), listed in `configs/retro_games.txt` and printed as
the paper's game list (Table 9). **20 rollouts of 4,000 frames** per game.

### 1. Install the emulator and import the ROMs

```bash
pip install -e '.[retro]'           # stable-retro, gymnasium, OpenCV, PyAV
python -m retro.import /path/to/your/roms
python -m atomic_action.data.generate_retro --list-games   # ROM status per game
```

ROMs are copyrighted and not included; you need legally obtained copies.
stable-retro matches them by checksum, so other dumps of the same game are
skipped. A game without an imported ROM is skipped with a message, which leaves
it out of every table.

### 2. Collect

```bash
atomic-action generate-retro                      # -> data/retro
atomic-action check-retro-cycles                  # every cycle must be on-script
```

`generate-retro` runs on CPU; `--workers N` parallelises over games.

### The controller

The corpus follows the random-action agent of GenieRedux (Savov et al., CVPR
2025), re-implemented in `atomic_action/data/generate_retro.py`:

- **Cycle.** Every 20 frames, the agent idles for 16 frames and then holds one
  randomly drawn action for 4 (the paper's Figure 4). The emulator advances in
  steps of 4 frames with the action held, and every frame is recorded, so a
  4,000-frame rollout is 1,000 agent steps at 60 fps.
- **Actions.** Each cycle draws one of `RIGHT, LEFT, UP, DOWN, jump, secondary`,
  with weight 1 each except `LEFT` at 0.5 (which keeps the agent from walking out
  of the level backwards). A button annotated `none` for a game in
  `configs/RetroAct.csv` is never drawn; `jump` reads the `ACTION_PRIMARY` column.
  The probabilities are renormalised per game and stored in `actions.json`.
- **Labels.** `RIGHT`, `LEFT`, `DOWN` (as `crouch`) and `jump` are the four
  classes of the paper. `UP` and `secondary` cycles are recorded but carry no
  class and are dropped by every analysis. The expected class split of a full
  corpus is right/left/crouch/jump = 30.9/15.5/22.7/30.9%; the paper's corpus
  measured 31.1/15.2/23.0/30.8% (Table 8, within).
- **Buttons.** `jump` is `A` on NES, Master System and Game Boy, `B` on SNES and
  `BUTTON` on the Atari 2600.
- **Episode end.** A rollout stops at the first terminal frame; it is not reset,
  so some rollouts are shorter than 4,000 frames.
- **Frames.** Padded to square with black bars, resized to 256x256 (area
  interpolation) and written as H.264 at 60 fps.
- **Seeds.** Each (game, rollout) has its own generator seeded from a hash of
  `--seed`, the game and the rollout index, so a rerun is identical. The paper's
  corpus was collected without a seed, so a rerun reproduces its distribution,
  not its frames.

**How the 193 games were chosen.** `select_from_retroact()` keeps the RetroAct
platformers whose control annotation fits the four-class scheme (262 games pass
the control filter, 246 are platformers), and the paper's corpus is the subset
whose ROM was imported (the 53 Genesis titles among the 246 were not). The
corpus is fixed by `configs/retro_games.txt`, not re-derived. The paper describes
the list as hand-curated from a looser rule (see `docs/IMPLEMENTATION_NOTES.md`);
the list itself is the same.

### Layout

```
data/retro/
└── retro_<game>_v0.0.0_retro/           e.g. retro_8eyes-nes_v0.0.0_retro
    ├── info.json
    └── 000000/
        └── <rollout:06d>/
            ├── frames.mp4               256x256, 60 fps
            └── actions.json             available_actions + one record per frame
```

`actions.json` holds `available_actions` (`index, name, weight, prob`) and one
`{src_id, tgt_id, action, extras}` record per frame, with `action` a 7-slot
vector over `NOOP, RIGHT, LEFT, UP, DOWN, ACTION_JUMP, ACTION_SECONDARY`: one-hot
for a held button, all zeros for a no-op frame.

### Frame pairs

The encoders see two frames per cycle. The source is always the last idle frame
(frame 15 of the cycle). Two target rules are stored in every latent file:

| rule | target | rows | used for |
|---|---|---|---|
| `per_action` (default) | 11 frames later for `jump`, 7 for `right`/`left`, 4 for `crouch` | the cycle after a `jump` is dropped | every Retro number of the main text |
| `fixed` | 4 frames later for every action | every labelled cycle | Table 6, Table 19, the SAE sweeps, Figures 8 and 10 (see `docs/IMPLEMENTATION_NOTES.md`) |

VideoFlexTok reads a 17-frame window instead (its 4x temporal compression gives
one latent frame per 4 frames): the 4 action frames plus the frames around
them, with `jump` windows advanced by 10 frames.

### The held-out-game split

`configs/heldout_games.txt` lists the 39 games held out for Q3 and
`configs/train_games.txt` the other 154. They were drawn once
(`numpy.random.default_rng(42)`, 20% of the sorted game ids;
`python -m atomic_action.analysis.splits`) and are read, never re-drawn: a run
without the file stops with an error.

## P2P (Open Pixels2Play)

Human Roblox gameplay with keyboard annotations (Yue et al., 2026,
arXiv:2601.04575). The paper uses **291 sessions captured at 640x480, 999,720
frame pairs, 15 games**, listed in `configs/p2p_sessions.txt`.

```bash
pip install -e '.[fetch]'
atomic-action download-p2p                 # -> data/open-p2p-subset
atomic-action download-p2p --limit 2       # two sessions, for a quick check
```

The sessions sit in the first four `dataset/batch_*.tar.gz` archives of
`elefantai/p2p-full-data` (revision `1553d6b`). The downloader streams each
archive and keeps only `annotation.proto` and `video.mp4` of the listed
sessions; the four archives are 53 GB compressed, so the download is
network-bound. The dataset is public and needs no token; see
`THIRD_PARTY_NOTICES.md` for its license.

```
data/open-p2p-subset/
└── <uuid>/
    ├── annotation.proto
    └── video.mp4
```

**The subset.** Only 640x480 sessions; a 1M-frame budget split across games as
evenly as possible, filled with whole sessions. The result is dominated by
three games (68% of samples; Table 7). Every consecutive frame pair is a sample
(stride 1).

**Labels.** Each frame carries the set of keys held, so the task is multi-label
over 10 labels: `w, d, a, none, LeftArrow, RightArrow, s, LeftShift, UpArrow, f`
(`none` = no reported key held). Other keys (under 0.1% of frames each) are
ignored. `annotation.proto` is decoded from the protobuf wire format; the field
map is in `atomic_action/extract/p2p.py`. Game names are normalised
(`blade ball` -> `blade-ball`, `be-a-t-rex` -> `be-a-trex`); one session has no
game name and is labelled `unknown`.

**Frames.** Each encoder gets its native input size (AdaWorld 256x256,
Olaf-World 272x480). Frames are scaled to cover the target and centre-cropped
(`--resize-mode cover`).

## Model code and checkpoints

```bash
scripts/fetch_upstream.sh      # AdaWorld, Olaf-World, ml-videoflextok at pinned commits -> third_party/
scripts/fetch_checkpoints.sh   # AdaWorld and Olaf-World LAM checkpoints at pinned revisions -> checkpoints/
```

VideoFlexTok (`EPFL-VILAB/videoflextok_d18_d28`) downloads its weights on first
use, at the pinned revision. Commits, revisions and licenses are listed in
`THIRD_PARTY_NOTICES.md`.

## Latent dumps

Stage 2 writes one `latent_actions.pt` per clip (Retro) or session (P2P) under
`data/latents/<dataset>_<encoder>/`; `docs/LATENTS.md` documents the schemas.
