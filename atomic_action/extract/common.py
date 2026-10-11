"""Frame-pair construction shared by every Retro extraction stage.

The Retro clips are recorded against a fixed 20-frame script: 16 no-op frames
followed by 4 frames holding a single button, repeating. That script is a
precondition, not an assumption: :func:`cycle_violation` checks all 20 frames of
every cycle and :func:`load_action_cycles` drops (or, under ``strict``, refuses)
any cycle that drifts from it. Which two frames of
that script get handed to an encoder is the single most consequential choice in
stage 2 -- it decides what "an action" even looks like in the latent -- so the
rules live here and every extractor imports them. If AdaWorld and Olaf-World
cut different pairs, their columns in Tables 2 and 3 (``tab:probes``,
``tab:crossgame``) would not be comparable.

The source frame is always the last idle frame (index 15 of the cycle). Two
target rules are built for every clip (appendix "How far apart the two frames
are", ``app:pairrule``):

``per_action``
    The target sits a per-action distance after the source (:data:`DELTA`): 11
    frames for ``jump``, 7 for ``right``/``left``, 4 for ``crouch``. Every Retro
    number in the paper's main text uses this rule. The cycle after a ``jump``
    is dropped, because the jump target lies inside it.
``fixed``
    A fixed 4-frame spacing for every action (target = frame 19 of the cycle).
    Every labelled cycle contributes a row. Used for the pair-rule comparison
    (Table 6, ``tab:pairrule``) and for the analyses the paper runs at fixed
    spacing: the SAE sweeps (Tables 10-11), the LAM rows of the PCA table and
    figure (Table 19, Figure 8), the Retro LAM cells of the visual-content table
    (Table 21) and the LAM panels of Figure 10.

Both are written into every ``latent_actions.pt`` so the analyses can switch
between them (``--latent-key``) without re-running an encoder.

This module also holds the two pieces of plumbing every extractor needs: the
``sys.path`` dance for the un-vendored upstream repositories, and checkpoint
resolution with an opt-in HuggingFace fallback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:  # pragma: no cover - torch is a stage-2-only dependency
    import torch

#: Frames per action cycle in the Retro generator's script.
CYCLE = 20

#: First frame of the cycle on which the button is held.
ACTION_START = 16

#: Leading no-op frames of a cycle -- the "16 none" half of the script.
IDLE_FRAMES = ACTION_START

#: Frames the button is held for -- the "4 actions" half of the script.
ACTION_HOLD = CYCLE - ACTION_START

#: Last idle frame of the cycle; always the source frame of a pair.
IDLE_END = ACTION_START - 1

#: Target offsets from :data:`ACTION_START` used by the ``per_action`` rule, i.e.
#: source-to-target spacings of 7 (right/left), 4 (crouch) and 11 (jump) frames.
#: They follow the offsets in AdaWorld's released extraction script.
DELTA: Dict[str, int] = {"right": 6, "left": 6, "crouch": 3, "jump": 10, "other": 4}

#: Emulator button name -> the action description :data:`DELTA` is keyed on.
#: Anything else (start, select, secondary fire, ...) collapses to ``other`` and
#: is dropped downstream by :func:`atomic_action.data.taxonomy.is_retro_action`.
BUTTON_TO_DESC: Dict[str, str] = {
    "RIGHT": "right",
    "LEFT": "left",
    "DOWN": "crouch",
    "ACTION_JUMP": "jump",
}

#: The two target rules, in the order they are written to disk.
RULES: Tuple[str, ...] = ("per_action", "fixed")

Resolution = Union[int, Tuple[int, int]]


# --------------------------------------------------------------------------
# Cycle parsing
# --------------------------------------------------------------------------


#: The drop reasons :func:`cycle_violation` can report, in the order a malformed
#: cycle is checked against them. Stable keys, so per-clip tallies stay
#: comparable across runs.
VIOLATIONS: Tuple[str, ...] = (
    "short_cycle",
    "idle_frame_active",
    "noop_action_frame",
    "action_not_one_hot",
    "action_not_held",
    "unknown_action_index",
)


def cycle_violation(
    actions: Sequence[dict],
    start: int,
    noop: Sequence[int],
    index_to_desc: Dict[int, str],
) -> Optional[str]:
    """Check the 20 frames at ``start`` against the ``16 none + 4 actions`` script.

    Returns ``None`` when the cycle is well-formed, otherwise one of
    :data:`VIOLATIONS`. Every condition the pair builder later relies on is
    checked here -- that the source frame ``start + 15`` really is idle, and that
    a single button is held across the whole tail -- so a clip whose script
    drifted is dropped rather than silently contributing mislabelled latents.
    """
    window = actions[start : start + CYCLE]
    if len(window) < CYCLE:
        return "short_cycle"

    noop = list(noop)
    if any(list(window[off]["action"]) != noop for off in range(IDLE_FRAMES)):
        return "idle_frame_active"

    held = list(window[ACTION_START]["action"])
    if held == noop:
        return "noop_action_frame"
    if sum(held) != 1:
        return "action_not_one_hot"
    if any(list(window[off]["action"]) != held for off in range(ACTION_START + 1, CYCLE)):
        return "action_not_held"
    if held.index(1) not in index_to_desc:
        return "unknown_action_index"

    return None


def load_action_cycles(
    actions_json: dict,
    strict: bool = False,
) -> Tuple[List[Tuple[int, int, str]], Dict[int, str], Dict[int, str], Dict[str, int]]:
    """Split one ``actions.json`` into usable action cycles.

    The raw generator writes::

        {"available_actions": [{"index": int, "name": str, ...}, ...],
         "actions":           [{"src_id", "tgt_id", "action": [0/1] * 7,
                                "extras": {}}, ...]}

    with ``actions[i]["tgt_id"] == i``, so the list index *is* the frame index
    and cycles can be cut positionally.

    Returns ``(cycles, index_to_desc, action_names, violations)`` where each
    cycle is ``(cycle_num, action_index, desc)`` and ``violations`` counts the
    cycles dropped for each reason in :data:`VIOLATIONS`. With ``strict`` the
    first malformed cycle raises instead, which is what the preflight check uses
    to fail loudly on a dataset that is not on the 16 + 4 script.
    """
    available = actions_json.get("available_actions")
    if not available:
        raise ValueError("actions.json has no 'available_actions'")

    action_names: Dict[int, str] = {}
    index_to_desc: Dict[int, str] = {}
    for entry in available:
        idx = int(entry["index"])
        name = str(entry["name"])
        action_names[idx] = name
        index_to_desc[idx] = BUTTON_TO_DESC.get(name, "other")

    actions = actions_json.get("actions") or []
    if not actions:
        raise ValueError("actions.json has no 'actions'")
    noop = [0] * len(actions[0]["action"])

    cycles: List[Tuple[int, int, str]] = []
    violations: Dict[str, int] = {}
    for cycle_num, start in enumerate(range(0, len(actions) - CYCLE + 1, CYCLE)):
        reason = cycle_violation(actions, start, noop, index_to_desc)
        if reason is not None:
            if strict:
                raise ValueError(
                    f"cycle {cycle_num} (frames {start}..{start + CYCLE - 1}) is not "
                    f"{IDLE_FRAMES} no-op + {ACTION_HOLD} action frames: {reason}"
                )
            violations[reason] = violations.get(reason, 0) + 1
            continue
        active_idx = list(actions[start + ACTION_START]["action"]).index(1)
        cycles.append((cycle_num, active_idx, index_to_desc[active_idx]))

    return cycles, index_to_desc, action_names, violations


def build_pairs(
    cycles: Sequence[Tuple[int, int, str]],
    rule: str,
    null_transition: bool = False,
) -> List[Dict[str, object]]:
    """Turn cycles into ``(src_idx, tgt_idx)`` pairs under one target rule.

    Each entry is ``{cycle, action_index, desc, src_idx, tgt_idx}`` and is
    stored verbatim as the ``meta`` record of the corresponding latent row, so
    any downstream disagreement can be traced back to specific frames.

    ``null_transition`` collapses the target onto the source, i.e. the encoder is
    handed the same frame twice. This is the control the
    probe results need: a latent built from a pair with *no* transition in it can
    carry no transition information, so whatever an action probe still decodes
    from it is decoding the single frame that precedes the button press, not the
    button press. Cycle selection, the row order and the labels are untouched,
    so a null dump has the rows of the real dump of the same rule, with one
    exception: when the last cycle of a clip has a ``per_action`` target past
    the clip's last frame, the real dump loses that row (its target cannot be
    decoded) and the null dump keeps it. That is at most one row per clip, and
    it is how the paper's null dumps were made.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")

    pairs: List[Dict[str, object]] = []
    ignore_next = False

    for cycle_num, action_idx, desc in cycles:
        if ignore_next:
            ignore_next = False
            continue

        start = cycle_num * CYCLE
        src = start + IDLE_END
        if rule == "fixed":
            tgt = start + ACTION_START + 3
        else:
            tgt = start + ACTION_START + DELTA[desc]
            if desc == "jump":
                # +10 lands past the end of this cycle, so the following cycle's
                # source frame already shows the jump. Drop it rather than
                # mislabel it. Note "next" means the next *kept* cycle: no-op
                # cycles were already removed by load_action_cycles.
                ignore_next = True

        pairs.append(
            {
                "cycle": cycle_num,
                "action_index": action_idx,
                "desc": desc,
                "src_idx": src,
                # The jump skip above still runs under ``per_action`` even
                # when the target is collapsed, so that a null dump drops the
                # same cycles the real one does and the rows stay aligned.
                "tgt_idx": src if null_transition else tgt,
            }
        )

    return pairs


# --------------------------------------------------------------------------
# Frame decoding
# --------------------------------------------------------------------------


def decode_frames(
    mp4_path: str,
    wanted_indices: Sequence[int],
    resolution: Resolution,
) -> Dict[int, "torch.Tensor"]:
    """Decode only the requested frames of a clip into ``(H, W, C)`` tensors.

    Returns ``{frame index: float32 tensor in [0, 1]}``. Decoding is sequential
    up to ``max(wanted_indices)`` because seeking per frame is slower than
    reading through the clip; frames outside the request are
    read and discarded without conversion.

    The resize is skipped when the source already matches, which for Retro is
    always: the clips are rendered at 256x256 and every extractor asks for 256,
    so this path is a no-op copy for both encoders. Olaf-World's LAM was trained
    at 272x480; the paper runs it on Retro at 256x256 (Table 5).
    """
    import cv2
    import numpy as np
    import torch

    wanted = set(int(i) for i in wanted_indices)
    if not wanted:
        return {}
    last = max(wanted)

    target_hw = resolution if isinstance(resolution, tuple) else (resolution, resolution)

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise IOError(f"cannot open {mp4_path}")

    frames: Dict[int, "torch.Tensor"] = {}
    try:
        i = 0
        while i <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if i in wanted:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if frame.shape[:2] != tuple(target_hw):
                    frame = cv2.resize(
                        frame,
                        (target_hw[1], target_hw[0]),
                        interpolation=cv2.INTER_CUBIC,
                    )
                frames[i] = torch.from_numpy(np.ascontiguousarray(frame)).float() / 255.0
            i += 1
    finally:
        cap.release()

    return frames


# --------------------------------------------------------------------------
# Dataset walking
# --------------------------------------------------------------------------


def select_games(
    data_root: Union[str, Path],
    games: Optional[Sequence[str]] = None,
    games_from: Optional[Union[str, Path]] = None,
    start_game: int = 0,
    end_game: Optional[int] = None,
) -> List[str]:
    """Resolve the ordered game list a job should cover.

    ``games_from`` takes the list from another dump's directory layout, which is
    how a second encoder is restricted to exactly the games the first one
    finished. ``start_game``/``end_game`` slice the sorted list so a SLURM array
    task can own a contiguous block.
    """
    if games:
        selected = list(games)
    else:
        source = Path(games_from) if games_from else Path(data_root)
        if not source.is_dir():
            raise FileNotFoundError(f"no such directory: {source}")
        selected = sorted(d.name for d in source.iterdir() if d.is_dir())
    return selected[start_game:end_game]


def clips_for_game(data_root: Union[str, Path], game: str) -> List[Path]:
    """Clip directories of one game, i.e. ``<data_root>/<game>/<shard>/<clip>``."""
    return sorted(p.parent for p in (Path(data_root) / game).glob("*/*/actions.json"))


def iter_clips(
    data_root: Union[str, Path],
    games: Optional[Sequence[str]] = None,
    games_from: Optional[Union[str, Path]] = None,
    start_game: int = 0,
    end_game: Optional[int] = None,
) -> Iterator[Tuple[str, Path]]:
    """Yield ``(game, clip_dir)`` for every clip in the selected games."""
    for game in select_games(data_root, games, games_from, start_game, end_game):
        for clip_dir in clips_for_game(data_root, game):
            yield game, clip_dir


def read_clip_actions(clip_dir: Union[str, Path]) -> dict:
    """Load one clip's ``actions.json``, erroring if the clip is incomplete."""
    clip_dir = Path(clip_dir)
    actions_path = clip_dir / "actions.json"
    if not actions_path.exists():
        raise FileNotFoundError(f"missing actions.json in {clip_dir}")
    with open(actions_path) as fh:
        return json.load(fh)


def clip_video_path(clip_dir: Union[str, Path]) -> Path:
    """The clip's video, preferring the original render over the rebuilt one.

    A clip may carry ``frames_recreated.mp4``, a video rebuilt from per-frame
    JPEGs, instead of ``frames.mp4``; the original render wins when both are
    present so that re-encoding artefacts never enter the latents.
    """
    clip_dir = Path(clip_dir)
    for name in ("frames.mp4", "frames_recreated.mp4"):
        candidate = clip_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no frames.mp4 in {clip_dir}")


# --------------------------------------------------------------------------
# Upstream model code (not vendored)
# --------------------------------------------------------------------------


def add_upstream_path(root: Union[str, Path], *subdirs: str) -> Path:
    """Put an un-vendored upstream checkout on ``sys.path``.

    The AdaWorld and Olaf-World sources are fetched by ``scripts/fetch_upstream.sh``
    rather than copied into this repository, so their licences stay with them.
    ``subdirs`` names the package directory inside the checkout (AdaWorld keeps
    the LAM under ``worldmodel/``); every candidate that exists is prepended.
    """
    root = Path(root).expanduser()
    candidates = [root / s for s in subdirs] + [root]
    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    return root


def upstream_import_error(name: str, root: Union[str, Path], exc: BaseException) -> SystemExit:
    """A message that tells the user what to actually do about a failed import."""
    return SystemExit(
        f"ERROR: could not import the {name} model code from {root}.\n"
        f"  Upstream sources are not vendored in this repository. Fetch them with:\n"
        f"      scripts/fetch_upstream.sh\n"
        f"  or point at an existing checkout with --{'adaworld' if 'Ada' in name else 'olafworld'}-root.\n"
        f"  Original error: {exc}"
    )


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------


#: Hugging Face revisions of the checkpoints the paper used, pinned so a later
#: upload cannot change what is downloaded.
HF_REVISIONS: Dict[str, str] = {
    "Little-Podi/AdaWorld": "ae42b514c30fe80d9384528dcdd0f19e8d8a3909",
    "YuxinJ/Olaf-World": "9bc978f2079f51fa21ffd8a3b4640d8680c0a76b",
    "EPFL-VILAB/videoflextok_d18_d28": "b08f2d168ce208b54b15e55d427ca1fb5910168c",
}


def resolve_checkpoint(
    path: Union[str, Path],
    repo_id: str,
    filename: str,
    local_dir: Union[str, Path],
    allow_download: bool = False,
) -> str:
    """Return a local checkpoint path, downloading only when told to.

    Compute nodes on most clusters have no outbound network, so a silent
    HuggingFace fetch turns into a confusing mid-job failure. The download is
    therefore opt-in via ``--allow-download``; without it a missing checkpoint is
    an immediate, explicit error.
    """
    path = Path(path).expanduser()
    if path.exists():
        return str(path)

    if not allow_download:
        raise SystemExit(
            f"ERROR: checkpoint not found: {path}\n"
            f"  Pass --allow-download to fetch '{filename}' from https://huggingface.co/{repo_id},\n"
            f"  or download it on a login node and point --ckpt at it."
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            f"ERROR: --allow-download needs huggingface_hub (pip install huggingface_hub). {exc}"
        ) from exc

    local_dir = Path(local_dir).expanduser()
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {repo_id}/{filename} -> {local_dir}", flush=True)
    return hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir),
                           revision=HF_REVISIONS.get(repo_id))


def add_common_arguments(parser) -> None:
    """CLI flags shared by the three Retro extractors."""
    parser.add_argument("--data-root", default=None, metavar="DIR",
                        help="Retro dataset root (default: paths.retro_root)")
    parser.add_argument("--save-dir", default=None, metavar="DIR",
                        help="output root for latent_actions.pt")
    parser.add_argument("--games", nargs="*", default=None,
                        help="game directory names; default = all under --data-root")
    parser.add_argument("--games-from", default=None, metavar="DIR",
                        help="take the game list from the subdirectories of this path")
    parser.add_argument("--start-game", type=int, default=0,
                        help="first game index of this job's slice (SLURM array)")
    parser.add_argument("--end-game", type=int, default=None,
                        help="one past the last game index of this job's slice")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="frame pairs per encoder call")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--null-transition", action="store_true",
                        help="encode the source frame twice instead of the "
                             "(source, target) pair: the null-transition control. "
                             "Write it to its own --save-dir; rows stay aligned "
                             "with the real dump")
    parser.add_argument("--strict-cycles", action="store_true",
                        help=f"fail a clip outright when any cycle is not "
                             f"{IDLE_FRAMES} no-op + {ACTION_HOLD} action frames "
                             "(default: drop that cycle and tally it)")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-encode clips whose output already exists")


def relative_clip_path(clip_dir: Union[str, Path], data_root: Union[str, Path]) -> Path:
    """``<game>/<shard>/<clip>`` for mirroring the input tree into an output tree."""
    return Path(clip_dir).relative_to(Path(data_root))


__all__ = [
    "ACTION_HOLD",
    "ACTION_START",
    "BUTTON_TO_DESC",
    "CYCLE",
    "DELTA",
    "HF_REVISIONS",
    "IDLE_END",
    "IDLE_FRAMES",
    "RULES",
    "VIOLATIONS",
    "add_common_arguments",
    "add_upstream_path",
    "build_pairs",
    "clip_video_path",
    "clips_for_game",
    "cycle_violation",
    "decode_frames",
    "iter_clips",
    "load_action_cycles",
    "read_clip_actions",
    "relative_clip_path",
    "resolve_checkpoint",
    "select_games",
    "upstream_import_error",
]
