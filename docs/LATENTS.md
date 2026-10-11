# Latent dump schemas

Stage 2 writes one `torch.save` file per Retro clip or P2P session under
`<latents_root>/<dump>/`, mirroring the input tree. `atomic_action.data.latents`
reads every schema below into one `LatentSet` (`Z`, one action label and one game
per row), so the analyses never branch on the encoder.

| dump | written by | file | row |
|---|---|---|---|
| `retro_adaworld`, `retro_adaworld_null` | `extract-retro-adaworld` | `<game>/<shard>/<clip>/latent_actions.pt` | one action cycle, 32-d |
| `retro_olafworld`, `retro_olafworld_null` | `extract-retro-olafworld` | same | one action cycle, 32-d per head |
| `retro_videoflextok_tokens` | `extract-retro-videoflextok` | `<game>/<shard>/<clip>/latents.pt` | one 17-frame window, FSQ token ids |
| `retro_videoflextok` | `convert-videoflextok` | `<game>/<shard>/<clip>/latent_actions.pt` | one window, 1536-d |
| `p2p_adaworld`, `p2p_olafworld` | `extract-p2p` | `<uuid>/latent_actions.pt` | one consecutive frame pair |

## AdaWorld and Olaf-World on Retro

```
{
  "action_names":    {index: emulator button name},
  "index_to_desc":   {index: "right" | "left" | "crouch" | "jump" | "other"},
  "n_cycles":        int,                      # on-script cycles in the clip
  "cycle_violations": {reason: count},         # off-script cycles, dropped
  "per_action": {"z_mu": (N, 32), "meta": [...]},
  "fixed":      {"z_mu": (M, 32), "meta": [...]},
}
```

Olaf-World nests the same two blocks under each head:
`{"align": {"per_action": ..., "fixed": ...}, "vae": {...}, ...}`. The paper
reports `align` (`--head align`).

Each `meta` record is `{cycle, action_index, desc, src_idx, tgt_idx}`: the frame
indices the encoder saw, so every row can be traced to two frames of
`frames.mp4`. The two frame-pair rules are described in `docs/DATA.md`; `fixed`
has one row per on-script cycle, `per_action` drops the cycle after each `jump`.
Rows labelled `other` (the `UP` and secondary buttons) are kept in the file and
dropped on load. A `_null` dump has the same rows with `tgt_idx == src_idx`,
plus, under `per_action`, the last cycle of a clip whose real target lies past
the last frame (at most one row per clip).

Dumps written before the rules were renamed store `code` (= `per_action`) and
`report` (= `fixed`); the loader accepts both names.

## VideoFlexTok on Retro

The tokenizer output (`latents.pt`) holds, per clip:

```
{
  "tokens":        [LongTensor (W, 3, 256)],   # FSQ ids: W windows x 3 kept latent frames x 256 tokens
  "kept_latents":  [0, 1, 2],
  "latent_to_frames": [[0], [1, 2, 3, 4], [5, 6, 7, 8]],
  "actions":       [[per-frame records of each window]],
  "action_descriptions": [...],
  "window_starts": [...], "window_is_jump": [...],
  "game": str, "num_frames": int, "n_windows": int, ...
}
```

A window covers 17 frames; after the 4x temporal compression, latent frame 2
covers the 4 action frames (frame 1 the 4 idle frames before them). `jump`
windows are shifted 10 frames forward. `convert-videoflextok` dequantises latent
frame 2 of every window into the flat schema

```
{"z_mu": (W, 1536), "actions": [{block, action, desc, src_idx, tgt_idx}, ...], "game": str}
```

with `z_mu[:, :192]` the 32-token prefix. Dequantisation inverts the FSQ index:
levels `(8, 8, 8, 5, 5, 5)` per channel, values on the grid in `[-1, 1]`. The
loader can also read `latents.pt` directly (same vectors) and, with
`--vft-latent-frame 1`, read latent frame 1 instead: the null-transition control.
Labels stored as raw button names (`down`, `action_jump`) are mapped to the four
classes on load.

## P2P

```
{
  "z_mu":            (N, 32),
  "keyboard_labels": (N, 10) int, multi-hot over keyboard_keys,
  "keyboard_keys":   ["w", "d", "a", "none", "LeftArrow", "RightArrow", "s", "LeftShift", "UpArrow", "f"],
  "src_frames":      (N,) source frame of each pair (target = source + 1),
  "pair_stride": int, "resize_mode": str, "frames_per_latent": 1,
  "game_name": str, "metadata": {...},
}
```

## Loading

```python
from atomic_action.data.latents import load_latents

latents = load_latents("data/latents/retro_adaworld", dataset="retro",
                       latent_key="per_action")          # or "fixed"
latents = load_latents("data/latents/retro_olafworld", head="align")
latents = load_latents("data/latents/p2p_adaworld", dataset="p2p")
latents.Z, latents.actions, latents.games, latents.multi_hot
```

The game of a Retro row is the clip's top-level directory
(`retro_<game>_v0.0.0_retro`); game lists in `configs/` use the emulator id
(`8Eyes-Nes`) and are matched through `atomic_action.data.taxonomy.canonical_game_id`.
A file that fails to load is counted and skipped; a dump whose files disagree in
width raises.
