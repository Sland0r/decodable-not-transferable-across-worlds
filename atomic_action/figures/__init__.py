"""Stage 4: the computed figures of the paper.

Every module here is a standalone entry point (``python -m
atomic_action.figures.<name>``) that reads a latent dump written by stage 2 and
writes PNGs under ``paths.figures_root``. Nothing in this package computes a
number that a table also reports -- the figures call into
:mod:`atomic_action.analysis` and :mod:`atomic_action.models` for that, so a
curve in a figure and a cell in a table can never disagree.

The package root holds only the CLI plumbing the dump-reading figure modules
share: naming a latent dump on the command line and loading it into a
:class:`~atomic_action.data.latents.LatentSet`. Keeping it here means
``--dump retro_adaworld`` means the same thing to every figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from ..config import Paths, add_path_arguments, paths_from_args
from ..data.latents import DEFAULT_LATENT_KEY, PAIR_RULES, LatentSet, load_latents

#: ``--dump`` shorthand -> (:class:`~atomic_action.config.Paths` property,
#: dataset kind). The property is not resolved here so that a ``--latents-root``
#: override on the command line still redirects every dump at once.
DUMPS: Dict[str, Tuple[str, str]] = {
    "retro_adaworld": ("retro_adaworld", "retro"),
    "retro_olafworld": ("retro_olafworld", "retro"),
    "retro_videoflextok": ("retro_videoflextok", "retro"),
    "retro_videoflextok_tokens": ("retro_videoflextok_tokens", "retro"),
    "p2p_adaworld": ("p2p_adaworld", "p2p"),
    "p2p_olafworld": ("p2p_olafworld", "p2p"),
}


def add_latent_arguments(parser) -> None:
    """Attach the "which latents" flags, plus every ``Paths`` override.

    ``--latents`` (an explicit directory) rather than ``--latents-root``,
    because the latter is already taken by the :class:`Paths` override that
    moves the whole dump tree.
    """
    group = parser.add_argument_group("latents")
    group.add_argument(
        "--dump",
        choices=sorted(DUMPS),
        default=None,
        help="named latent dump, resolved against the configured latents_root",
    )
    group.add_argument(
        "--latents",
        default=None,
        metavar="DIR",
        help="explicit latent dump directory (overrides --dump)",
    )
    group.add_argument(
        "--dataset",
        choices=("retro", "p2p"),
        default=None,
        help="label taxonomy; inferred from the dump name when omitted",
    )
    group.add_argument(
        "--latent-key",
        choices=PAIR_RULES,
        default=DEFAULT_LATENT_KEY,
        help="frame-pair selection rule inside the dump (default: %(default)s)",
    )
    group.add_argument(
        "--head",
        choices=("align", "vae"),
        default=None,
        help="Olaf-World head to read (default: align, the head the paper reports)",
    )
    group.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="read only the first N latent files (quick runs)",
    )
    group.add_argument(
        "--max-features",
        type=int,
        default=None,
        metavar="N",
        help="keep only the first N latent dimensions (e.g. 192 for VideoFlexTok 32x6)",
    )
    add_path_arguments(parser)


def resolve_dump(args, paths: Optional[Paths] = None) -> Tuple[Path, str, str]:
    """``(directory, dataset, display name)`` for the dump named on the CLI."""
    paths = paths or paths_from_args(args)

    latents = getattr(args, "latents", None)
    dump = getattr(args, "dump", None)

    if latents:
        root = Path(latents).expanduser()
        name = root.name
        # Inferred from the directory name, so --latents needs no --dataset for
        # a conventionally-named dump; an unconventional one needs the flag.
        if "p2p" in name:
            dataset = "p2p"
        else:
            dataset = "retro"
    elif dump:
        attr, dataset = DUMPS[dump]
        root = Path(getattr(paths, attr))
        name = dump
    else:
        raise SystemExit(
            "ERROR: no latents selected. Pass --latents DIR, or --dump NAME with "
            f"NAME one of {sorted(DUMPS)}."
        )

    return root, getattr(args, "dataset", None) or dataset, name


def load_dump(
    root: Path,
    dataset: str = "retro",
    latent_key: str = DEFAULT_LATENT_KEY,
    head: Optional[str] = None,
    max_files: Optional[int] = None,
    max_features: Optional[int] = None,
) -> LatentSet:
    """Load one dump, applying the optional dimension truncation."""
    latents = load_latents(
        str(root),
        dataset=dataset,
        latent_key=latent_key,
        head=head,
        max_files=max_files,
    )
    return latents.truncate(max_features)


def latents_from_args(args, paths: Optional[Paths] = None) -> Tuple[LatentSet, str]:
    """``(LatentSet, display name)`` from a namespace built by :func:`add_latent_arguments`."""
    root, dataset, name = resolve_dump(args, paths)
    latents = load_dump(
        root,
        dataset=dataset,
        latent_key=getattr(args, "latent_key", DEFAULT_LATENT_KEY),
        head=getattr(args, "head", None),
        max_files=getattr(args, "max_files", None),
        max_features=getattr(args, "max_features", None),
    )
    return latents, name


__all__ = [
    "DUMPS",
    "add_latent_arguments",
    "latents_from_args",
    "load_dump",
    "resolve_dump",
]
