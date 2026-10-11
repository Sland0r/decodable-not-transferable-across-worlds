"""``atomic-action``: one front door over the pipeline stages.

Every command is also runnable as ``python -m atomic_action.<module>``. Beyond
the stages themselves, ``reproduce`` runs the exact command chain behind a table
or figure (:mod:`atomic_action.reproduce`), ``paths`` shows where every input
and output resolves to, and ``status`` shows which paper artifacts have results
on disk.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Dict, List, Optional, Sequence

from .config import add_path_arguments, paths_from_args

#: Subcommand -> (module implementing ``main(argv)``, one-line summary).
#: Table and figure numbers follow the camera-ready.
COMMANDS: Dict[str, tuple] = {
    "reproduce": ("atomic_action.reproduce",
                  "run the command chain behind a table or figure (see --list)"),
    "generate-retro": ("atomic_action.data.generate_retro",
                       "stage 1: collect the Retro corpus (193 games x 20 x 4,000 frames)"),
    "download-p2p": ("atomic_action.data.download_p2p",
                     "stage 1: download the 291-session Open-P2P subset"),
    "check-retro-cycles": ("atomic_action.extract.check_cycles",
                           "stage 1 check: every cycle is 16 no-op + 4 action frames"),
    "extract-retro-adaworld": ("atomic_action.extract.retro_adaworld",
                               "stage 2: AdaWorld latents from Retro clips"),
    "extract-retro-olafworld": ("atomic_action.extract.retro_olafworld",
                                "stage 2: Olaf-World latents from Retro clips"),
    "extract-retro-videoflextok": ("atomic_action.extract.retro_videoflextok",
                                   "stage 2: VideoFlexTok FSQ tokens from Retro clips"),
    "convert-videoflextok": ("atomic_action.extract.videoflextok_to_latents",
                             "stage 2: dequantise VideoFlexTok tokens into latents"),
    "extract-p2p": ("atomic_action.extract.p2p",
                    "stage 2: AdaWorld or Olaf-World latents from P2P sessions"),
    "analyse": ("atomic_action.analysis.run",
                "stage 3: PCA, Fisher, probes, per-game probes, entanglement"),
    "visual": ("atomic_action.analysis.visual",
               "stage 3: visual content prediction (Table 21)"),
    "sae": ("atomic_action.analysis.sae",
            "stage 3: top-k SAE sweep (Tables 10-11, Figures 2, 5-7)"),
    "split-games": ("atomic_action.analysis.splits",
                    "write the held-out game list (committed in configs/)"),
    "tables": ("atomic_action.report.tables",
               "stage 4: render Tables 1-21 with the published values"),
    "fig-ladder": ("atomic_action.figures.ladder", "stage 4: Figure 1"),
    "fig-sae": ("atomic_action.figures.sae_curves", "stage 4: Figures 2, 5-7"),
    "fig-umap-game-action": ("atomic_action.figures.umap_game_action", "stage 4: Figure 3"),
    "fig-pca": ("atomic_action.figures.pca_curves", "stage 4: Figure 8"),
    "fig-embeddings": ("atomic_action.figures.embeddings", "stage 4: Figures 9, 10"),
}


def _usage() -> str:
    names = list(COMMANDS) + ["paths", "status"]
    width = max(len(c) for c in names)
    lines = ["Commands:"]
    lines += [f"  {c:<{width}}  {summary}" for c, (_, summary) in COMMANDS.items()]
    lines += [
        f"  {'paths':<{width}}  show where every input and output resolves to",
        f"  {'status':<{width}}  show which paper artifacts have results on disk",
    ]
    return "\n".join(lines)


def cmd_paths(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="atomic-action paths")
    add_path_arguments(p)
    args = p.parse_args(argv)
    print(paths_from_args(args).describe())
    print("\n'ok' marks a path that exists; '--' one that does not yet.")
    return 0


def cmd_status(argv: Sequence[str]) -> int:
    from .reproduce import ARTIFACTS, STATIC, STEPS, outputs_exist

    p = argparse.ArgumentParser(prog="atomic-action status")
    add_path_arguments(p)
    args = p.parse_args(argv)
    paths = paths_from_args(args)

    print(f"Results root: {paths.results_root}\n")
    for artifact, step_names in ARTIFACTS.items():
        if artifact in STATIC:
            print(f"  [static] {artifact:<9} {STATIC[artifact]}")
            continue
        done = [n for n in step_names if outputs_exist(STEPS[n], paths)]
        mark = "ok" if len(done) == len(step_names) else "--"
        missing = [n for n in step_names if n not in done]
        tail = f"  missing: {', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''}" if missing else ""
        print(f"  [{mark}] {artifact:<9} {len(done)}/{len(step_names)} step(s){tail}")
    print("\nRun what is missing with: atomic-action reproduce <artifact>")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv or argv[0] in ("-h", "--help", "help"):
        print("usage: atomic-action <command> [options]\n")
        print(_usage())
        print("\nEvery command also accepts --help. See docs/REPRODUCTION.md.")
        return 0

    command, rest = argv[0], argv[1:]
    if command == "paths":
        return cmd_paths(rest)
    if command == "status":
        return cmd_status(rest)

    entry = COMMANDS.get(command)
    if entry is None:
        print(f"error: unknown command {command!r}\n", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        return 2

    try:
        module = importlib.import_module(entry[0])
    except ImportError as exc:
        missing = getattr(exc, "name", None) or ""
        if missing.startswith("atomic_action"):
            raise
        # Extraction stages import heavy optional dependencies; say which one.
        print(
            f"error: {command!r} needs {missing or 'a dependency'} which is not installed "
            f"({exc}).\nSee the install section of README.md for the extra that provides it.",
            file=sys.stderr,
        )
        return 1

    return int(module.main(rest) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
