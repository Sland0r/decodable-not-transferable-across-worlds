"""Preflight check that a Retro dump really is on the ``16 none + 4 actions`` script.

Every pair rule in :mod:`atomic_action.extract.common` is positional: the source
frame is cycle-relative 15 because the first 16 frames are meant to be no-ops,
and the ``per_action`` targets step past the 4 held frames into the next cycle. If a
clip's script drifts, nothing crashes -- the encoders simply produce latents
labelled with a button that was not the one being pressed. So this stage reads
only ``actions.json`` (no video, no GPU, no checkpoint) and reports, per game:

    clips, cycles, cycles kept, and a tally of every
    :data:`~atomic_action.extract.common.VIOLATIONS` reason

Exit status is 1 if any cycle is off-script, so it can gate an extraction job.
Run it before ``extract-retro-adaworld`` on a new dump or a new game slice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

from ..config import add_path_arguments, paths_from_args
from .common import (
    ACTION_HOLD,
    CYCLE,
    IDLE_FRAMES,
    VIOLATIONS,
    clips_for_game,
    load_action_cycles,
    read_clip_actions,
    relative_clip_path,
    select_games,
)


def check_clip(clip_dir: Path) -> Dict[str, int]:
    """Tally one clip's cycles into ``{n_cycles, kept, <violation>: count}``.

    Uses the same parser the extractors use, so a clip that passes here is a
    clip whose every cycle will survive :func:`load_action_cycles`.
    """
    actions_json = read_clip_actions(clip_dir)
    cycles, _, _, violations = load_action_cycles(actions_json)

    n_actions = len(actions_json.get("actions") or [])
    stats = {"n_cycles": n_actions // CYCLE, "kept": len(cycles)}
    stats.update(violations)
    return stats


def _accumulate(into: Dict[str, int], stats: Dict[str, int]) -> None:
    for key, value in stats.items():
        into[key] = into.get(key, 0) + value


def _format(stats: Dict[str, int]) -> str:
    bad = " ".join(f"{r}={stats[r]}" for r in VIOLATIONS if stats.get(r))
    return (
        f"{stats.get('kept', 0)}/{stats.get('n_cycles', 0)} cycles on-script"
        + (f"  [{bad}]" if bad else "")
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m atomic_action.extract.check_cycles",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-root", default=None, metavar="DIR",
                        help="Retro dataset root (default: paths.retro_root)")
    parser.add_argument("--games", nargs="*", default=None,
                        help="game directory names; default = all under --data-root")
    parser.add_argument("--games-from", default=None, metavar="DIR",
                        help="take the game list from the subdirectories of this path")
    parser.add_argument("--start-game", type=int, default=0,
                        help="first game index of this job's slice")
    parser.add_argument("--end-game", type=int, default=None,
                        help="one past the last game index of this job's slice")
    parser.add_argument("--max-clips-per-game", type=int, default=None, metavar="N",
                        help="sample only the first N clips of each game (default: all)")
    parser.add_argument("--report", default=None, metavar="FILE",
                        help="also write the per-game tally as JSON")
    add_path_arguments(parser)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = paths_from_args(args)

    data_root = Path(args.data_root) if args.data_root else paths.retro_root
    games = select_games(
        data_root, args.games, args.games_from, args.start_game, args.end_game
    )
    if not games:
        print("no games selected", file=sys.stderr)
        return 1

    print(f"checking {len(games)} game(s) under {data_root}")
    print(f"expected script: {IDLE_FRAMES} no-op frames + {ACTION_HOLD} action "
          f"frames, repeating every {CYCLE}\n", flush=True)

    per_game: Dict[str, Dict[str, int]] = {}
    total: Dict[str, int] = {}
    n_clips = 0
    n_errors = 0

    for gi, game in enumerate(games, 1):
        clip_dirs = clips_for_game(data_root, game)
        if args.max_clips_per_game is not None:
            clip_dirs = clip_dirs[: args.max_clips_per_game]

        game_stats: Dict[str, int] = {}
        for clip_dir in clip_dirs:
            try:
                stats = check_clip(clip_dir)
            except Exception as exc:
                rel = relative_clip_path(clip_dir, data_root)
                print(f"    ERROR {rel}: {exc}", file=sys.stderr, flush=True)
                n_errors += 1
                continue
            _accumulate(game_stats, stats)
            n_clips += 1

        game_stats["clips"] = len(clip_dirs)
        per_game[game] = game_stats
        _accumulate(total, game_stats)
        print(f"[{gi}/{len(games)}] {game}  ({len(clip_dirs)} clips)  "
              f"{_format(game_stats)}", flush=True)

    off_script = sum(total.get(r, 0) for r in VIOLATIONS)
    print(f"\n{n_clips} clip(s), {_format(total)}")
    if n_errors:
        print(f"{n_errors} clip(s) could not be read", file=sys.stderr)

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(
            {"data_root": str(data_root), "cycle": CYCLE,
             "idle_frames": IDLE_FRAMES, "action_hold": ACTION_HOLD,
             "total": total, "per_game": per_game}, indent=2, sort_keys=True))
        print(f"report -> {report_path}")

    if off_script or n_errors:
        print("FAIL: dataset is not uniformly on the 16 + 4 script", file=sys.stderr)
        return 1
    print("OK: every cycle is 16 no-op frames followed by 4 held-button frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
