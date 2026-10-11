"""Synthetic data generators for the smoke tests.

The real pipeline needs GPUs, model checkpoints and terabytes of gameplay video.
These builders fabricate the same *file layouts and schemas* at a scale that runs
in seconds on a laptop, so every stage from raw episode to rendered table can be
exercised in CI without a single byte of the real corpus.

The latents are not random noise. Each action class gets a small mean offset and
each game a much larger one, reproducing the paper's central structure — game
identity dominates, action identity is weak but present. That means a smoke test
can assert on the *direction* of a result (entanglement ratio above 1, game
probe beating action probe) rather than only on "it didn't crash".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from atomic_action.data.taxonomy import P2P_KEYS, RETRO_ACTIONS

#: Emulator button indices for the four Retro actions, matching the real dumps.
BUTTON_INDEX = {"right": 1, "left": 2, "crouch": 4, "jump": 5}

#: How much further apart two games sit than two actions. The published Retro
#: entanglement ratios are 1.18-1.38, so anything comfortably above 1 reproduces
#: the qualitative finding.
#:
#: Both offsets must stay well above :data:`LOW_RANK_SCALE`, or the shared
#: low-rank component drowns the planted structure and the fixtures stop
#: testing anything.
GAME_SEPARATION = 12.0
ACTION_SEPARATION = 3.0

#: Amplitude of a shared 4-dimensional component, so PCA sees an effective rank
#: far below the nominal latent width — as the real AdaWorld latents do.
LOW_RANK_SCALE = 1.0


def _structured_latents(
    n: int, dim: int, action_idx: np.ndarray, game_idx: int, n_actions: int, rng
) -> np.ndarray:
    """Latents whose dominant axis is game identity and whose weak axis is action."""
    Z = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)

    # Game offset occupies the leading dimensions; action offset a later, smaller
    # slice. Overlapping them would make the two factors inseparable by design.
    half = max(dim // 2, 1)
    game_dir = np.zeros(dim, dtype=np.float32)
    game_dir[game_idx % half] = GAME_SEPARATION
    Z += game_dir

    for a in range(n_actions):
        mask = action_idx == a
        if not mask.any():
            continue
        act_dir = np.zeros(dim, dtype=np.float32)
        act_dir[half + (a % max(dim - half, 1))] = ACTION_SEPARATION
        Z[mask] += act_dir

    basis = rng.normal(size=(4, dim)).astype(np.float32)
    coeffs = rng.normal(size=(n, 4)).astype(np.float32)
    return Z + LOW_RANK_SCALE * coeffs @ basis


def make_retro_latents(
    root: Path,
    n_games: int = 6,
    clips_per_game: int = 2,
    cycles_per_clip: int = 40,
    dim: int = 32,
    seed: int = 0,
    nested_head: Optional[str] = None,
    flat: bool = False,
) -> Path:
    """Write a Retro latent dump in the schema stage 2 produces.

    ``nested_head`` writes the Olaf-World layout (``vae``/``align`` above the
    selection rule); ``flat`` writes the VideoFlexTok converted layout
    (top-level ``z_mu`` plus an ``actions`` list).
    """
    import torch

    rng = np.random.default_rng(seed)
    root = Path(root)
    index_to_desc = {BUTTON_INDEX[a]: a for a in RETRO_ACTIONS}
    action_names = {BUTTON_INDEX[a]: a.upper() for a in RETRO_ACTIONS}

    for g in range(n_games):
        game = f"retro_testgame{g:02d}-nes_v0.0.0_retro"
        for c in range(clips_per_game):
            clip = root / game / "000000" / f"{c:06d}"
            clip.mkdir(parents=True, exist_ok=True)

            action_idx = rng.integers(0, len(RETRO_ACTIONS), size=cycles_per_clip)
            Z = _structured_latents(cycles_per_clip, dim, action_idx, g, len(RETRO_ACTIONS), rng)

            meta = []
            for i, a in enumerate(action_idx):
                desc = RETRO_ACTIONS[a]
                meta.append({
                    "cycle": i,
                    "action_index": BUTTON_INDEX[desc],
                    "desc": desc,
                    "src_idx": i * 20 + 15,
                    "tgt_idx": i * 20 + 19,
                })

            if flat:
                payload = {
                    "z_mu": torch.from_numpy(Z),
                    "z_var": None,
                    "z_rep": None,
                    "actions": [
                        {
                            "block": m["cycle"],
                            "action": [
                                1 if RETRO_ACTIONS[j] == m["desc"] else 0
                                for j in range(len(RETRO_ACTIONS))
                            ],
                            "desc": m["desc"],
                            "src_idx": m["src_idx"],
                            "tgt_idx": m["tgt_idx"],
                        }
                        for m in meta
                    ],
                }
            else:
                block = {
                    "per_action": {"z_mu": torch.from_numpy(Z[: int(cycles_per_clip * 0.8)]),
                             "meta": meta[: int(cycles_per_clip * 0.8)]},
                    "fixed": {"z_mu": torch.from_numpy(Z), "meta": meta},
                }
                payload = {
                    "action_names": action_names,
                    "index_to_desc": index_to_desc,
                    "n_cycles": cycles_per_clip,
                }
                if nested_head:
                    payload["vae"] = block
                    payload["align"] = block
                else:
                    payload.update(block)

            torch.save(payload, clip / "latent_actions.pt")
    return root


def make_p2p_latents(
    root: Path,
    n_sessions: int = 8,
    rows_per_session: int = 120,
    dim: int = 32,
    seed: int = 0,
) -> Path:
    """Write a P2P latent dump: multi-hot keyboard labels plus mouse state."""
    import torch

    rng = np.random.default_rng(seed)
    root = Path(root)

    for s in range(n_sessions):
        session = root / f"session{s:04d}"
        session.mkdir(parents=True, exist_ok=True)

        # `w` is held on about 43% of samples in the real subset.
        primary = rng.choice(len(P2P_KEYS), size=rows_per_session,
                             p=_p2p_key_distribution())
        labels = np.zeros((rows_per_session, len(P2P_KEYS)), dtype=np.int64)
        labels[np.arange(rows_per_session), primary] = 1
        # A quarter of frames hold a second key, which is what makes P2P
        # multi-label rather than multiclass.
        extra = rng.random(rows_per_session) < 0.25
        labels[extra, rng.integers(0, len(P2P_KEYS), size=int(extra.sum()))] = 1

        Z = _structured_latents(rows_per_session, dim, primary, s, len(P2P_KEYS), rng)

        torch.save(
            {
                "z_mu": torch.from_numpy(Z),
                "keyboard_labels": torch.from_numpy(labels),
                "keyboard_keys": list(P2P_KEYS),
                "mouse_buttons": torch.full((rows_per_session,), 2, dtype=torch.int64),
                "mouse_floats": torch.zeros((rows_per_session, 3)),
                "game_name": f"testgame{s % 3}",
                "metadata": {"id": f"session{s:04d}"},
            },
            session / "latent_actions.pt",
        )
    return root


def _p2p_key_distribution() -> np.ndarray:
    """Frequency prior over :data:`P2P_KEYS`, heavily skewed towards ``w``."""
    weights = np.array([40.0, 14.0, 12.0, 10.0, 8.0, 7.0, 5.0, 2.0, 1.5, 0.5])
    return weights / weights.sum()


def make_retro_episodes(
    root: Path,
    n_games: int = 2,
    clips_per_game: int = 1,
    cycles: int = 6,
    frame_size: int = 64,
    seed: int = 0,
) -> Path:
    """Write raw Retro episodes: ``actions.json`` plus a real ``frames.mp4``.

    This is what stage 2 consumes, so it exercises the cycle parser and the
    video decoder rather than just the tensor plumbing.
    """
    import cv2

    rng = np.random.default_rng(seed)
    root = Path(root)
    n_frames = cycles * 20

    available = [
        {"index": BUTTON_INDEX[a], "name": a.upper() if a != "crouch" else "DOWN",
         "weight": 1.0, "prob": 0.25}
        for a in RETRO_ACTIONS
    ]
    available[3]["name"] = "ACTION_JUMP"

    for g in range(n_games):
        game_dir = root / f"retro_testgame{g:02d}-nes_v0.0.0_retro"
        (game_dir).mkdir(parents=True, exist_ok=True)
        (game_dir / "info.json").write_text(
            json.dumps({"info": {"game": f"TestGame{g:02d}-Nes", "config": {}}})
        )

        for c in range(clips_per_game):
            clip = game_dir / "000000" / f"{c:06d}"
            clip.mkdir(parents=True, exist_ok=True)

            actions: List[dict] = []
            for i in range(n_frames):
                one_hot = [0] * 7
                cycle_pos = i % 20
                if cycle_pos >= 16:
                    desc = RETRO_ACTIONS[(i // 20) % len(RETRO_ACTIONS)]
                    one_hot[BUTTON_INDEX[desc]] = 1
                actions.append({
                    "src_id": i - 1, "tgt_id": i, "action": one_hot, "extras": {},
                })
            (clip / "actions.json").write_text(
                json.dumps({"available_actions": available, "actions": actions})
            )

            writer = cv2.VideoWriter(
                str(clip / "frames.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (frame_size, frame_size),
            )
            for _ in range(n_frames):
                writer.write(
                    rng.integers(0, 255, (frame_size, frame_size, 3), dtype=np.uint8)
                )
            writer.release()
    return root


#: Slot names of the action vector, per labelling convention. ``canonical``
#: is what the current extractor writes (per-game meanings resolved through
#: RetroAct.csv); ``buttons`` is a dump labelled with raw emulator buttons,
#: so a crouch is stored as ``down`` and only
#: :func:`~atomic_action.data.taxonomy.canonical_retro_action` recovers it.
VFT_SLOT_NAMES = {
    "canonical": ["crouch", "jump", "left", "right"],
    "buttons": ["noop", "right", "left", "up", "down", "jump", "action_secondary"],
}


def make_videoflextok_tokens(
    root: Path,
    n_games: int = 2,
    clips_per_game: int = 1,
    n_windows: int = 24,
    seed: int = 0,
    label_style: str = "canonical",
) -> Path:
    """Write a tokenised VideoFlexTok dump for the dequantisation stage."""
    import torch

    rng = np.random.default_rng(seed)
    root = Path(root)
    slot_names = VFT_SLOT_NAMES[label_style]
    descriptions = ["noop"] + slot_names
    # Jump windows carry the noop label in the raw annotations, so the names
    # cycled here are the non-jump ones; the converter restores "jump".
    cycled = [n for n in slot_names if n not in ("jump", "noop")]

    for g in range(n_games):
        for c in range(clips_per_game):
            clip = root / f"retro_testgame{g:02d}-nes_v0.0.0_retro" / "000000" / f"{c:06d}"
            clip.mkdir(parents=True, exist_ok=True)

            tokens = torch.from_numpy(
                rng.integers(0, 64000, size=(n_windows, 3, 256)).astype(np.int64)
            )
            is_jump = [(w % 4) == 2 for w in range(n_windows)]

            windows = []
            for w in range(n_windows):
                name = "noop" if is_jump[w] else cycled[w % len(cycled)]
                one_hot = [0] * len(slot_names)
                if name in slot_names:
                    one_hot[slot_names.index(name)] = 1
                frames = [
                    {"src_id": w * 20 + k, "tgt_id": w * 20 + k + 1,
                     "action": one_hot, "extras": {}, "action_name": name}
                    for k in range(4)
                ]
                windows.append([[frames[0]], frames, frames])

            torch.save(
                {
                    "tokens": [tokens],
                    "actions": windows,
                    "action_descriptions": descriptions,
                    "latent_to_frames": [[0], [1, 2, 3, 4], [5, 6, 7, 8]],
                    "kept_latents": [0, 1, 2],
                    "num_frames": 17,
                    "n_windows": n_windows,
                    "window_starts": [w * 20 for w in range(n_windows)],
                    "window_is_jump": is_jump,
                    "game": f"TestGame{g:02d}-Nes",
                    "source_video": str(clip / "frames.mp4"),
                },
                clip / "latents.pt",
            )
    return root
