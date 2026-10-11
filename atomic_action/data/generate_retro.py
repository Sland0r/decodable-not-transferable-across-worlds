"""Stage 1: collect the Retro corpus with a cycling random-action controller.

The paper's Retro corpus is 193 platformers over five consoles (98 NES, 63
SNES, 24 Master System, 7 Game Boy, 1 Atari 2600; ``configs/retro_games.txt``),
recorded as 20 rollouts of 4,000 frames per game. It was collected with the
random-action agent of GenieRedux; this module reimplements that agent's
behaviour directly on ``stable-retro`` so the repository has no dependency on
the GenieRedux framework. The controller, button remapping, frame
preprocessing and output schema are adapted from GenieRedux (Savov et al.,
CVPR 2025), MIT license.

Controller
    Every 20-frame cycle idles for 16 frames and then holds one randomly drawn
    action for the final 4. The idle prefix lets residual motion from the
    previous action settle, so the held action's visible effect dominates the
    frame pair the encoders see. The emulator advances in agent steps of
    :data:`FRAME_SKIP` frames with the action held, and *every* emulator frame
    is recorded, so a cycle is 4 idle steps plus 1 action step and a rollout of
    1,000 steps is 4,000 frames at the native 60 fps.

Action set
    The draw is over ``RIGHT, LEFT, UP, DOWN, ACTION_JUMP, ACTION_SECONDARY``,
    restricted per game by ``configs/RetroAct.csv``: a button annotated
    ``none`` for that game is never drawn (``ACTION_JUMP`` is the CSV's
    ``ACTION_PRIMARY`` column). Weights are 1 except ``LEFT`` at 0.5, which
    keeps the agent from walking backwards out of the level, renormalised over
    the game's available actions. ``UP`` and ``ACTION_SECONDARY`` cycles are
    recorded but map to no probed class, so stage 2 drops them.

Episode end
    A rollout stops at the first terminated/truncated step; it is not reset,
    so a rollout can be shorter than requested.

Seeding
    Each (game, rollout) draws from its own ``RandomState`` seeded by a stable
    hash of ``(--seed, game, rollout)``, so a rerun is bit-identical. The
    paper's corpus was collected unseeded and cannot be regenerated exactly;
    a rerun reproduces its distribution, not its frames.

Output, which is what stage 2 reads::

    <out>/retro_<game>_v0.0.0_retro/info.json
    <out>/retro_<game>_v0.0.0_retro/000000/<rollout:06d>/frames.mp4
    <out>/retro_<game>_v0.0.0_retro/000000/<rollout:06d>/actions.json

Frames are padded to square with black bars, resized to 256x256 with
``INTER_AREA`` and written as H.264 at 60 fps. ``actions.json`` holds
``available_actions`` (``index, name, weight, prob``) and one record per frame
``{src_id, tgt_id, action, extras}`` with ``actions[i]["tgt_id"] == i``.
``action`` is a 7-slot vector in :data:`ACTION_SLOTS` order: one-hot for a held
button and **all zeros for no-op** (the emulator itself is stepped with the
no-op button pattern). ``extras`` is the emulator's ``info`` dict on the last
frame of each agent step and empty otherwise.

ROMs are not redistributable; see ``docs/DATA.md`` for importing them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from ..config import REPO_ROOT, add_path_arguments, paths_from_args

# --------------------------------------------------------------------------
# Controller constants
# --------------------------------------------------------------------------

#: Slots of the stored action vector, in the order stage 2 expects.
ACTION_SLOTS: Tuple[str, ...] = (
    "NOOP", "RIGHT", "LEFT", "UP", "DOWN", "ACTION_JUMP", "ACTION_SECONDARY",
)
NOOP_INDEX = 0

#: Relative sampling weights; any slot not listed has weight 1.0.
ACTION_WEIGHTS: Dict[str, float] = {"LEFT": 0.5}

#: Emulator frames per agent step. All of them are recorded.
FRAME_SKIP = 4
IDLE_FRAMES = 16
ACTION_FRAMES = 4
CYCLE = IDLE_FRAMES + ACTION_FRAMES

DEFAULT_ROLLOUTS = 20
DEFAULT_FRAMES = 4000
DEFAULT_SEED = 0
IMAGE_SIZE: Tuple[int, int] = (256, 256)  # (width, height)
FPS = 60

#: Directory naming: ``retro_<game>_v<VERSION>_<SUFFIX>``, one instance shard.
VERSION = "0.0.0"
SUFFIX = "retro"
INSTANCE = 0

DEFAULT_GAMES_LIST = REPO_ROOT / "configs" / "retro_games.txt"

#: Per-console button for the two abstract action slots. Directions map to
#: themselves. Consoles missing here (Game Gear, GBC, ...) are skipped.
BUTTON_REMAP: Dict[str, Dict[str, str]] = {
    "atari2600": {"ACTION_JUMP": "BUTTON", "ACTION_SECONDARY": "BUTTON"},
    "nes": {"ACTION_JUMP": "A", "ACTION_SECONDARY": "B"},
    "snes": {"ACTION_JUMP": "B", "ACTION_SECONDARY": "Y"},
    "genesis": {"ACTION_JUMP": "C", "ACTION_SECONDARY": "B"},
    "sms": {"ACTION_JUMP": "A", "ACTION_SECONDARY": "B"},
    "gameboy": {"ACTION_JUMP": "A", "ACTION_SECONDARY": "B"},
    "32x": {"ACTION_JUMP": "B", "ACTION_SECONDARY": "Y"},
}

# --------------------------------------------------------------------------
# RetroAct annotations
# --------------------------------------------------------------------------

#: Action slot -> RetroAct.csv column. Only the primary button differs.
CSV_COLUMN: Dict[str, str] = {"ACTION_JUMP": "ACTION_PRIMARY"}

#: The control-scheme filter that, with ``genre == pl`` and an imported ROM,
#: selected the paper's 193 games from RetroAct (``re.search`` per column).
SELECTION_PATTERNS: Dict[str, str] = {
    "ACTION_JUMP": "jump",
    "DOWN": "none|crouch|climb",
    "UP": "climb|none",
    "LEFT": "left",
    "RIGHT": "right",
}
SELECTION_GENRES: Tuple[str, ...] = ("pl",)


def load_retroact(csv_path) -> Dict[str, Dict[str, str]]:
    """``lower-cased game id -> CSV row`` from RetroAct.csv."""
    rows: Dict[str, Dict[str, str]] = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("game"):
                rows[row["game"].strip().lower()] = row
    return rows


def select_from_retroact(rows: Mapping[str, Mapping[str, str]]) -> List[str]:
    """Games passing the control-scheme filter and the platformer genre.

    This is the annotation half of the corpus selection; the corpus is this
    list restricted to games whose ROM was imported.
    """
    selected = []
    for row in rows.values():
        if row.get("genre") not in SELECTION_GENRES:
            continue
        if all(
            re.search(pattern, row.get(CSV_COLUMN.get(slot, slot)) or "")
            for slot, pattern in SELECTION_PATTERNS.items()
        ):
            selected.append(row["game"])
    return sorted(selected)


def action_availability(row: Optional[Mapping[str, str]]) -> Dict[str, bool]:
    """``slot -> bool``: False iff the game's annotation for it is ``none``.

    A game or cell missing from the CSV counts as available.
    """
    availability = {}
    for slot in ACTION_SLOTS:
        value = (row or {}).get(CSV_COLUMN.get(slot, slot)) or ""
        availability[slot] = value.strip().lower() != "none"
    return availability


def sampling_distribution(
    availability: Mapping[str, bool],
    weights: Mapping[str, float] = ACTION_WEIGHTS,
) -> Tuple[List[int], List[float]]:
    """Drawable slot indices and their probabilities for one game.

    A slot is drawable iff it is not no-op, is available, and has weight > 0.
    If nothing is drawable, fall back to uniform over every non-no-op slot.
    """
    indices, raw = [], []
    for i, slot in enumerate(ACTION_SLOTS):
        if i == NOOP_INDEX:
            continue
        w = float(weights.get(slot, 1.0))
        if availability.get(slot, True) and w > 0:
            indices.append(i)
            raw.append(w)
    if not indices:
        warnings.warn("no drawable actions; falling back to uniform over all of them")
        indices = [i for i in range(len(ACTION_SLOTS)) if i != NOOP_INDEX]
        raw = [1.0] * len(indices)
    total = sum(raw)
    return indices, [w / total for w in raw]


def available_actions_record(
    indices: Sequence[int],
    probs: Sequence[float],
    weights: Mapping[str, float] = ACTION_WEIGHTS,
) -> List[dict]:
    """The ``available_actions`` list written to info.json and actions.json."""
    return [
        {"index": int(i), "name": ACTION_SLOTS[i],
         "weight": float(weights.get(ACTION_SLOTS[i], 1.0)), "prob": float(p)}
        for i, p in zip(indices, probs)
    ]


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------


def encode_label(index: int) -> List[int]:
    """Stored action vector: all zeros for no-op, one-hot otherwise."""
    vec = [0] * len(ACTION_SLOTS)
    if index != NOOP_INDEX:
        vec[index] = 1
    return vec


def controller(
    n_steps: int,
    rng,
    indices: Sequence[int],
    probs: Sequence[float],
    frame_skip: int = FRAME_SKIP,
    idle_frames: int = IDLE_FRAMES,
    action_frames: int = ACTION_FRAMES,
) -> Iterator[int]:
    """Yield the slot index to hold for each agent step.

    Cycle lengths are given in frames and converted to steps, so with the
    defaults a cycle is 4 no-op steps then 1 step of a freshly drawn action.
    The draw consumes one ``rng.choice`` per cycle.
    """
    idle_steps = idle_frames // frame_skip
    action_steps = max(1, action_frames // frame_skip)
    cycle_steps = idle_steps + action_steps
    current = NOOP_INDEX
    for step in range(n_steps):
        phase = step % cycle_steps
        if idle_steps > 0 and phase == 0:
            current = NOOP_INDEX
        elif phase == idle_steps:
            current = int(rng.choice(indices, p=probs))
        yield current


def rollout_seed(base_seed: int, game: str, rollout: int) -> int:
    """32-bit seed from a stable hash of ``(base_seed, game, rollout)``."""
    key = f"{base_seed}/{game}/{rollout}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def platform_of(game: str) -> str:
    """``8Eyes-Nes`` -> ``nes``."""
    return game.rsplit("-", 1)[-1].lower()


def button_patterns(env_buttons: Sequence[Optional[str]], platform: str) -> List[List[int]]:
    """Emulator button pattern for every slot of :data:`ACTION_SLOTS`.

    Raises ``ValueError`` if the console is not supported or a mapped button
    does not exist on it.
    """
    if platform not in BUTTON_REMAP:
        raise ValueError(f"no button mapping for console '{platform}'")
    remap = BUTTON_REMAP[platform]
    buttons = list(env_buttons)
    patterns = []
    for slot in ACTION_SLOTS:
        pattern = [0] * len(buttons)
        if slot != "NOOP":
            name = remap.get(slot, slot)
            if name not in buttons:
                raise ValueError(f"{slot} -> {name} is not a button of {buttons}")
            pattern[buttons.index(name)] = 1
        patterns.append(pattern)
    return patterns


# --------------------------------------------------------------------------
# Frames and video
# --------------------------------------------------------------------------


def pad_to_aspect(image, target_size: Tuple[int, int] = IMAGE_SIZE):
    """Pad with black bars to the aspect ratio of ``target_size`` (width, height)."""
    import numpy as np

    height, width = image.shape[:2]
    target_w, target_h = target_size
    target_ratio = target_w / target_h
    if width / height > target_ratio:
        new_h = int(width / target_ratio)
        top = (new_h - height) // 2
        pad = ((top, new_h - height - top), (0, 0))
    else:
        new_w = int(height * target_ratio)
        left = (new_w - width) // 2
        pad = ((0, 0), (left, new_w - width - left))
    pad = pad + ((0, 0),) * (image.ndim - 2)
    return np.pad(image, pad, mode="constant", constant_values=0)


def preprocess_frame(frame, size: Tuple[int, int] = IMAGE_SIZE):
    """Pad to square, then area-resize to ``size`` (width, height)."""
    import cv2

    return cv2.resize(pad_to_aspect(frame, size), size, interpolation=cv2.INTER_AREA)


class VideoWriter:
    """H.264 writer taking RGB frames.

    Prefers PyAV's libx264 with the settings the paper's videos were encoded
    with (yuv420p, x264 defaults, every frame a keyframe). Falls back to
    OpenCV's ``avc1`` and, failing that, to ``mp4v`` with a warning.
    """

    def __init__(self, path: Path, size: Tuple[int, int] = IMAGE_SIZE, fps: int = FPS):
        self.path = Path(path)
        self.size = size
        self.backend = None
        try:
            import av

            self._container = av.open(str(self.path), mode="w")
            stream = self._container.add_stream("libx264", rate=fps)
            stream.width, stream.height = size
            stream.pix_fmt = "yuv420p"
            stream.codec_context.options = {"g": "1", "keyint_min": "1", "sc_threshold": "0"}
            self._stream = stream
            self._av = av
            self.backend = "pyav-libx264"
            return
        except Exception:
            pass

        import cv2

        for fourcc, name in (("avc1", "opencv-avc1"), ("mp4v", "opencv-mp4v")):
            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
            if writer.isOpened():
                self._writer = writer
                self.backend = name
                break
            writer.release()
        if self.backend is None:
            raise RuntimeError(f"no usable video encoder for {self.path}")
        if self.backend == "opencv-mp4v":
            warnings.warn(
                "H.264 is unavailable (install PyAV: pip install av); writing MPEG-4 "
                "Part 2 (mp4v) instead. Frames differ from the paper's encoding."
            )

    def write(self, frame_rgb) -> None:
        if self.backend == "pyav-libx264":
            av_frame = self._av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            self._container.mux(self._stream.encode(av_frame))
        else:
            self._writer.write(frame_rgb[:, :, ::-1])

    def close(self) -> None:
        if self.backend == "pyav-libx264":
            self._container.mux(self._stream.encode(None))
            self._container.close()
        elif self.backend is not None:
            self._writer.release()


# --------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------


def _jsonable(value):
    """Emulator ``info`` values as plain JSON types."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def game_dirname(game: str) -> str:
    return f"retro_{game.replace(' ', '_').lower()}_v{VERSION}_{SUFFIX}"


def run_rollout(env, n_steps: int, rng, indices, probs, patterns, writer,
                size: Tuple[int, int] = IMAGE_SIZE) -> List[dict]:
    """Play one rollout from reset, writing frames; return the per-frame records."""
    import numpy as np

    env.reset()
    records: List[dict] = []
    for slot in controller(n_steps, rng, indices, probs):
        buttons = np.array(patterns[slot], dtype=np.int64)
        label = encode_label(slot)
        done = False
        for sub in range(FRAME_SKIP):
            obs, _, terminated, truncated, info = env.step(buttons)
            done = bool(terminated or truncated)
            last = done or sub == FRAME_SKIP - 1
            writer.write(preprocess_frame(obs, size))
            records.append({
                "src_id": len(records) - 1,
                "tgt_id": len(records),
                "action": label,
                "extras": _jsonable(dict(info)) if last else {},
            })
            if done:
                break
        if done:
            break
    return records


def generate_game(game: str, out_root: Path, rollouts: int, frames: int,
                  seed: int, fps: int, overwrite: bool, retroact_csv: Path) -> Tuple[int, str]:
    """Collect every rollout of one game. Returns ``(sessions on disk, note)``."""
    import numpy as np
    import retro

    try:
        retro.data.get_romfile_path(game, retro.data.Integrations.STABLE)
    except FileNotFoundError:
        return 0, "skipped: ROM not imported"

    row = load_retroact(retroact_csv).get(game.lower())
    availability = action_availability(row)
    indices, probs = sampling_distribution(availability)
    available = available_actions_record(indices, probs)
    n_steps = frames // FRAME_SKIP

    env = retro.make(game, retro.State.DEFAULT, render_mode="rgb_array")
    try:
        try:
            patterns = button_patterns(env.buttons, platform_of(game))
        except ValueError as exc:
            return 0, f"skipped: {exc}"

        game_dir = out_root / game_dirname(game)
        game_dir.mkdir(parents=True, exist_ok=True)
        info = {
            "info": {
                "game": game,
                "config": {
                    "n_skip_frames": FRAME_SKIP,
                    "image_size": list(IMAGE_SIZE),
                    "valid_action_combos": list(ACTION_SLOTS),
                    "button_remap": BUTTON_REMAP[platform_of(game)],
                    "action_availability": availability,
                    "annotation_fpath": Path(retroact_csv).name,
                    "seed": seed,
                },
                "metadata": _jsonable(dict(env.metadata)),
                "action_space": [len(ACTION_SLOTS)],
                "observation_space": list(env.observation_space.shape),
                "action_space_type": env.use_restricted_actions.value,
                "action_captions": [[s] for s in ACTION_SLOTS],
                "available_actions": available,
                "action_weights": dict(ACTION_WEIGHTS),
                "n_idle_frames": IDLE_FRAMES,
                "n_action_frames": ACTION_FRAMES,
                "store_last_sub_frame_only": False,
                "output_fps": fps,
            },
            "name": f"retro_{game.lower()}",
            "version": VERSION,
            "generator_config": {
                "n_instances": 1,
                "n_sessions": rollouts,
                "n_steps_max": n_steps,
                "output_mode": "video",
            },
        }
        (game_dir / "info.json").write_text(json.dumps(info, indent=1))

        done = 0
        for r in range(rollouts):
            clip_dir = game_dir / f"{INSTANCE:06d}" / f"{r:06d}"
            if (clip_dir / "actions.json").exists() and not overwrite:
                done += 1
                continue
            clip_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.RandomState(rollout_seed(seed, game, r))
            writer = VideoWriter(clip_dir / "frames.mp4", IMAGE_SIZE, fps)
            try:
                records = run_rollout(env, n_steps, rng, indices, probs, patterns, writer)
            finally:
                writer.close()
            # Written last, so its presence marks a finished rollout.
            (clip_dir / "actions.json").write_text(json.dumps(
                {"available_actions": available, "actions": records}, indent=1))
            done += 1
            print(f"[gen] {game} rollout {r}: {len(records)} frames ({writer.backend})",
                  flush=True)
        return done, "ok"
    finally:
        env.close()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def read_games_list(path) -> List[str]:
    return [
        line.strip() for line in Path(path).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.data.generate_retro",
        description="Collect the Retro corpus with the 16 no-op + 4 action "
                    "random controller (defaults reproduce the paper's settings).",
    )
    p.add_argument("--out", default=None, metavar="DIR",
                   help="destination root (default: paths.retro_root)")
    p.add_argument("--games", nargs="*", default=None,
                   help="stable-retro game ids (overrides --games-list)")
    p.add_argument("--games-list", default=str(DEFAULT_GAMES_LIST), metavar="FILE",
                   help="file with one game id per line (default: configs/retro_games.txt)")
    p.add_argument("--rollouts", type=int, default=DEFAULT_ROLLOUTS,
                   help=f"rollouts per game (default: {DEFAULT_ROLLOUTS})")
    p.add_argument("--frames", "--steps", dest="frames", type=int, default=DEFAULT_FRAMES,
                   help=f"maximum recorded frames per rollout, a multiple of {FRAME_SKIP} "
                        f"(default: {DEFAULT_FRAMES}, i.e. {DEFAULT_FRAMES // FRAME_SKIP} "
                        f"agent steps of {FRAME_SKIP} frames)")
    p.add_argument("--start-game", type=int, default=0)
    p.add_argument("--end-game", type=int, default=None)
    p.add_argument("--fps", type=int, default=FPS, help="video frame rate (default: 60)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="base seed; each (game, rollout) gets a hash-derived seed")
    p.add_argument("--workers", type=int, default=1,
                   help="games collected in parallel, one emulator per process")
    p.add_argument("--overwrite", action="store_true",
                   help="regenerate rollouts whose actions.json already exists")
    p.add_argument("--list-games", action="store_true",
                   help="print the selected games with ROM status and drawable "
                        "actions, then exit")
    add_path_arguments(p)
    return p


def _list_games(games: Sequence[str], retroact_csv: Path) -> int:
    import retro

    rows = load_retroact(retroact_csv)
    n_ok = 0
    for game in games:
        try:
            retro.data.get_romfile_path(game, retro.data.Integrations.STABLE)
            status = "ok     "
            n_ok += 1
        except FileNotFoundError:
            status = "no-rom "
        indices, probs = sampling_distribution(action_availability(rows.get(game.lower())))
        drawn = " ".join(f"{ACTION_SLOTS[i]}:{p:.3f}" for i, p in zip(indices, probs))
        note = "" if game.lower() in rows else "  (not in RetroAct.csv)"
        print(f"{status}{game:48s} {drawn}{note}")
    print(f"\n{n_ok}/{len(games)} game(s) have an imported ROM")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = paths_from_args(args)

    if importlib.util.find_spec("retro") is None:
        raise SystemExit(
            "ERROR: stable-retro is not installed.\n"
            "    pip install 'atomic-action[retro]'\n"
            "ROMs must then be imported separately; see docs/DATA.md."
        )

    games = list(args.games) if args.games else read_games_list(args.games_list)
    games = games[args.start_game : args.end_game]
    if not games:
        raise SystemExit("ERROR: no games selected.")

    if args.list_games:
        return _list_games(games, paths.retroact_csv)

    if args.frames <= 0 or args.frames % FRAME_SKIP:
        raise SystemExit(f"ERROR: --frames must be a positive multiple of {FRAME_SKIP}.")

    out_root = Path(args.out) if args.out else paths.retro_root
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[gen] {len(games)} game(s) x {args.rollouts} rollout(s) x <= {args.frames} "
          f"frames -> {out_root}", flush=True)

    jobs = [(g, out_root, args.rollouts, args.frames, args.seed, args.fps,
             args.overwrite, paths.retroact_csv) for g in games]
    results: List[Tuple[str, int, str]] = []
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        # stable-retro allows one emulator per process, so parallelism is over
        # games in separate processes.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for job, (count, note) in zip(jobs, pool.map(_generate_job, jobs)):
                results.append((job[0], count, note))
                print(f"[gen] {job[0]}: {count} rollout(s), {note}", flush=True)
    else:
        for job in jobs:
            count, note = _generate_job(job)
            results.append((job[0], count, note))
            print(f"[gen] {job[0]}: {count} rollout(s), {note}", flush=True)

    skipped = [(g, n) for g, c, n in results if n != "ok"]
    total = sum(c for _, c, _ in results)
    print(f"[gen] done: {total} rollout(s) across {len(results) - len(skipped)} "
          f"game(s) -> {out_root}")
    if skipped:
        print(f"[gen] {len(skipped)} game(s) skipped:", file=sys.stderr)
        for game, note in skipped:
            print(f"    {game}: {note}", file=sys.stderr)
    return 0 if total else 1


def _generate_job(job) -> Tuple[int, str]:
    return generate_game(*job)


if __name__ == "__main__":
    raise SystemExit(main())
