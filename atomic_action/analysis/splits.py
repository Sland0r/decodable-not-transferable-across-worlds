"""The held-out-game split, drawn once and committed.

The within-environment probes use a shuffled 80/20 split over *rows*
(:func:`atomic_action.analysis.probes.train_test_indices`), so rows of the same
game land on both sides. The held-out-game split cannot be solved by recognising
the game: 39 of the 193 Retro games go to the test side whole, and nothing from
them is seen in training.

The draw is ``numpy.random.default_rng(42).choice`` over the *sorted* unique
game ids of ``configs/retro_games.txt``, without replacement, holding out 20%.
Its result is committed as ``configs/heldout_games.txt`` (and its complement as
``configs/train_games.txt``), and every run reads those files rather than
re-drawing. Every draw owns a dedicated generator; no global RNG is touched.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..config import REPO_ROOT
from ..data.taxonomy import canonical_game_id

#: Fraction of *games* -- not rows -- on the test side. 0.2 of the 193-game
#: Retro corpus rounds to 39, which is the count the appendix quotes.
DEFAULT_HELD_OUT_FRACTION = 0.2

#: The seed every split in the repository is drawn with.
DEFAULT_SEED = 42

#: Committed alongside the code and read by every held-out run. It was produced
#: with::
#:
#:     python -m atomic_action.analysis.splits
HELD_OUT_GAMES_FILE = REPO_ROOT / "configs" / "heldout_games.txt"

#: The complement of :data:`HELD_OUT_GAMES_FILE` over :data:`RETRO_GAMES_FILE`:
#: the 154 games the cross-environment probe is trained on.
#: ``--games-list configs/train_games.txt --split random`` fits the
#: within-environment probe on exactly these games, so the within and cross
#: columns differ in what is tested and not in what was seen. Derived, never
#: drawn: produce it with::
#:
#:     python -m atomic_action.analysis.splits --train-complement
TRAIN_GAMES_FILE = REPO_ROOT / "configs" / "train_games.txt"

#: The curated 193-game Retro corpus, which is what stage 1 collects and
#: therefore the population the draw is over.
RETRO_GAMES_FILE = REPO_ROOT / "configs" / "retro_games.txt"

#: The ``--split`` choices:
#:
#: ``random``
#:     a shuffled 80/20 over rows (within-environment probes).
#: ``heldout_matched``
#:     the 39 held-out games are the test side; the train side is the identical
#:     80% subsample of the 154 training games that a ``--games-list
#:     configs/train_games.txt --split random`` run trains on. This is the Q3
#:     protocol: one fitted probe scored on two test sets.
#: ``heldout``
#:     the same 39 test games, trained on *every* row of the 154 training games.
#:     Used for the pair-rule comparison in the appendix.
#:
#: Anything that is not ``random`` carries a suffix in its output filename.
SPLITS: Tuple[str, ...] = ("random", "heldout", "heldout_matched")


# --------------------------------------------------------------------------
# The draw
# --------------------------------------------------------------------------


def held_out_games(
    games: Iterable[str],
    frac: float = DEFAULT_HELD_OUT_FRACTION,
    seed: int = DEFAULT_SEED,
) -> List[str]:
    """Draw the held-out game ids, sorted and deterministic.

    ``games`` is any iterable of game ids; duplicates are collapsed, so a
    per-row game column can be passed straight in. The return is sorted, which
    makes it a stable thing to write to disk and diff -- the *draw* order
    carries no information.

    Deterministic in the strong sense: the same ``(sorted unique ids, frac,
    seed)`` gives the same list on any machine and in any process state, because
    the generator is created here and used for nothing else.
    """
    if not 0.0 < frac < 1.0:
        raise ValueError(f"frac must be in (0, 1), got {frac}")
    unique = sorted({str(g) for g in games})
    if len(unique) < 2:
        raise ValueError(
            f"need at least 2 games to hold any out, got {len(unique)}"
        )

    rng = np.random.default_rng(seed)
    # Same clamp as grouped_test_indices: at least one game held out, and at
    # least one left to train on, so a two-game smoke dump still splits.
    n_held = min(max(1, int(round(len(unique) * frac))), len(unique) - 1)
    picked = rng.choice(len(unique), size=n_held, replace=False)
    return sorted(unique[int(i)] for i in picked)


def held_out_indices(
    groups: Sequence[str], held: Iterable[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """``(train_idx, test_idx)`` for a per-row game column and a held-out list.

    Matches the contract of
    :func:`atomic_action.analysis.probes.train_test_indices`: two disjoint
    ``int64`` index arrays over ``range(len(groups))``, together covering every
    row, train first. Unlike that function the membership is decided by the game
    a row came from, so no game appears on both sides.

    Held-out ids that no row carries are ignored -- the committed list is the
    record of the draw over the full corpus, and a dump restricted to a subset
    of games (``--max-files``, a smoke corpus) must still split rather than
    raise.
    """
    labels = [str(g) for g in groups]
    if not labels:
        raise ValueError("no rows to split")
    wanted = {str(g) for g in held}
    if not wanted:
        raise ValueError("the held-out game list is empty")

    # Canonical on both sides: the committed list spells a game `8Eyes-Nes` and
    # the dump spells it `retro_8eyes-nes_v0.0.0_retro`. A literal comparison
    # matches nothing and the caller reads that as "wrong corpus".
    wanted_canon = {canonical_game_id(g) for g in wanted}
    is_test = np.fromiter(
        (canonical_game_id(g) in wanted_canon for g in labels),
        dtype=bool, count=len(labels),
    )
    train_idx = np.nonzero(~is_test)[0].astype(np.int64, copy=False)
    test_idx = np.nonzero(is_test)[0].astype(np.int64, copy=False)
    if train_idx.size == 0 or test_idx.size == 0:
        # Either every game in the dump was held out or none of them was; both
        # give an unusable probe, and failing here says why rather than letting
        # it surface as an empty DataLoader deep in the training loop.
        present = sorted(set(labels))
        raise ValueError(
            f"the held-out list leaves {train_idx.size} train and {test_idx.size} "
            f"test rows over {len(present)} game(s) present in the dump; "
            "the list and the dump do not overlap usefully"
        )
    return train_idx, test_idx


def held_out_indices_matched(
    groups: Sequence[str],
    held: Iterable[str],
    test_ratio: Optional[float] = None,
    seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """``held_out_indices``, but training on only the 80% a within run trains on.

    :func:`held_out_indices` gives the cross-environment probe *every* row of
    the training games. The within-environment probe it is compared against is
    fitted on the 80% of those same rows that its own random split leaves, so
    the two differ in training-set size as well as in what they are tested on,
    and the drop between them mixes the two effects. This function removes the
    first difference: the train side is the identical 80% subsample, so the only
    thing separating the two columns is which rows they are scored on.

    The subsample is not merely the same size -- it is the same rows in the same
    order. ``held_out_indices`` returns its train side ascending, so position
    ``i`` of that array is row ``i`` of a dump filtered to the training games
    with :meth:`~atomic_action.data.latents.LatentSet.filter_games`; feeding its
    length to :func:`~atomic_action.analysis.probes.train_test_indices` under the
    same seed therefore selects exactly what a ``--games-list <train games>
    --split random`` run selects. The permutation order is preserved rather than
    re-sorted, so minibatch composition matches too and the two runs fit the same
    weights. That is the point: the pair of numbers is one probe read twice, not
    two probes that ought to agree.

    The equality holds only while no row is dropped between here and the fit.
    :func:`~atomic_action.analysis.probes.torch_probe` drops rows whose label is
    negative -- an action outside ``--classes`` -- and re-bases the index pair
    onto what survives, which would shift the subsample relative to a within run
    that never had those rows to begin with. On Retro under the full four-class
    vocabulary nothing is dropped, and the check that it stayed that way is
    ``n_train`` in the payload: it must equal the within run's ``n_train``
    exactly, not approximately.
    """
    from .probes import DEFAULT_TEST_RATIO, train_test_indices

    train_all, test_idx = held_out_indices(groups, held)
    ratio = DEFAULT_TEST_RATIO if test_ratio is None else test_ratio
    sub, _ = train_test_indices(train_all.size, test_ratio=ratio, seed=seed)
    return train_all[sub], test_idx


# --------------------------------------------------------------------------
# The committed list
# --------------------------------------------------------------------------


def read_game_list(path: Path) -> Optional[List[str]]:
    """Read a one-id-per-line game list, or ``None`` if the file is not there.

    Blank lines and ``#`` comments are skipped, the same convention as
    ``configs/retro_games.txt`` and ``generate_retro.py --games-list``.
    """
    path = Path(path)
    if not path.exists():
        return None
    names = [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return sorted(set(names))


def read_held_out_games(path: Path = HELD_OUT_GAMES_FILE) -> Optional[List[str]]:
    """Read the committed held-out list, or ``None`` if it has not been written."""
    return read_game_list(path)


def write_held_out_games(
    games: Sequence[str],
    path: Path = HELD_OUT_GAMES_FILE,
    frac: float = DEFAULT_HELD_OUT_FRACTION,
    seed: int = DEFAULT_SEED,
    n_total: Optional[int] = None,
) -> Path:
    """Write the held-out list with a header recording how it was drawn.

    The header is the point of the file as much as the ids are: a list of game
    names with no seed, fraction or corpus size next to it cannot be checked
    against a later re-draw.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# Held-out games for the group-aware probe split (--split heldout).",
        "# Drawn by atomic_action.analysis.splits.held_out_games:",
        f"#   seed={seed} frac={frac}"
        + (f" of {n_total} games" if n_total is not None else ""),
        f"# {len(games)} games, sorted. Committed: re-running the draw is not how",
        "# this list is reproduced -- reading this file is.",
    ]
    path.write_text("\n".join(header + sorted(str(g) for g in games)) + "\n")
    return path


def write_train_games(
    corpus: Sequence[str],
    held: Sequence[str],
    path: Path = TRAIN_GAMES_FILE,
) -> List[str]:
    """Write the complement of ``held`` over ``corpus`` and return it.

    The complement is taken over :func:`canonical_game_id`, for the reason given
    there: the corpus file and the held-out file are both written in emulator
    ids, but nothing guarantees a third caller's list is, and a complement that
    silently keeps a held-out game would put that game on both sides of the
    comparison the file exists to make.

    Not a draw. There is exactly one source of randomness in this module and it
    already ran; this file is a function of its output, so re-deriving it can
    never disagree with :data:`HELD_OUT_GAMES_FILE`.
    """
    held_canon = {canonical_game_id(g) for g in held}
    train = sorted(
        {str(g) for g in corpus if canonical_game_id(g) not in held_canon}
    )
    if not train:
        raise ValueError("the held-out list covers the whole corpus")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# Training games for the held-out-game split: the complement of",
        "# configs/heldout_games.txt over configs/retro_games.txt.",
        "# Derived by atomic_action.analysis.splits.write_train_games -- not drawn.",
        f"# {len(train)} of {len(set(str(g) for g in corpus))} games, sorted.",
        "# Used as --games-list for the matched within-environment probe, so that",
        "# the within and cross columns share a training corpus.",
    ]
    path.write_text("\n".join(header + train) + "\n")
    return train


def resolve_held_out_games(
    games: Iterable[str],
    path: Path = HELD_OUT_GAMES_FILE,
) -> Tuple[List[str], str]:
    """The committed held-out list, plus the path it was read from.

    Raises rather than re-drawing when the file is missing or shares no game
    with the dump: a silently re-drawn split would not be the split the paper
    reports.
    """
    from_file = read_held_out_games(path)
    if from_file is None:
        raise FileNotFoundError(
            f"{path} does not exist. The held-out split is a committed list; "
            "restore configs/heldout_games.txt from the repository."
        )
    if not from_file:
        raise ValueError(f"{path} lists no games")
    present_canon = {canonical_game_id(g) for g in games}
    if not present_canon & {canonical_game_id(g) for g in from_file}:
        raise ValueError(
            f"none of the {len(from_file)} games in {path} occur in this dump "
            f"(dump has e.g. {sorted(set(map(str, games)))[:3]}). The held-out "
            "split is defined for the Retro corpus only."
        )
    return from_file, str(path)


def resolve_split(
    split: str,
    games: Sequence[str],
    path: Path = HELD_OUT_GAMES_FILE,
    seed: int = DEFAULT_SEED,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Dict[str, object]]:
    """Turn a ``--split`` value into an index pair plus a provenance record.

    Returns ``(None, meta)`` for ``"random"``: a ``None`` index pair means the
    probe draws its own shuffled 80/20 row split.
    """
    if split == "random":
        return None, {"split": "random"}
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    held, source = resolve_held_out_games(games, path=path)
    if split == "heldout_matched":
        train_idx, test_idx = held_out_indices_matched(games, held, seed=seed)
    else:
        train_idx, test_idx = held_out_indices(games, held)
    present = sorted(set(str(g) for g in games))
    meta: Dict[str, object] = {
        "split": split,
        "heldout_source": source,
        "heldout_games": held,
        "n_heldout_games": len(held),
        # How much of the committed list this particular dump could honour. A
        # gap here is the signal that the dump is missing games, which changes
        # what the test set means.
        "n_heldout_games_present": len(
            {canonical_game_id(g) for g in held}
            & {canonical_game_id(g) for g in present}
        ),
        "n_games_present": len(present),
        "n_train_rows": int(train_idx.size),
        "n_test_rows": int(test_idx.size),
    }
    # What the train side is, spelled out, because it is the whole difference
    # between the two held-out splits and it is not visible in the row counts
    # alone.
    meta["train_side"] = (
        "the 80% subsample the matched within-environment run trains on"
        if split == "heldout_matched"
        else "every labelled row of the training games"
    )
    return (train_idx, test_idx), meta


# --------------------------------------------------------------------------
# CLI: draw the list once and commit it
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.analysis.splits",
        description="Draw the held-out-game list and write it to "
        "configs/heldout_games.txt. Run once, then commit the file; every "
        "--split heldout run reads it from then on.",
    )
    p.add_argument("--games-list", default=str(RETRO_GAMES_FILE),
                   help="one game id per line; the population the draw is over "
                        f"(default: {RETRO_GAMES_FILE})")
    p.add_argument("--out", default=str(HELD_OUT_GAMES_FILE),
                   help=f"destination (default: {HELD_OUT_GAMES_FILE})")
    p.add_argument("--frac", type=float, default=DEFAULT_HELD_OUT_FRACTION,
                   help="fraction of games held out (default: 0.2, i.e. 39 of 193)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--train-complement", action="store_true",
                   help="do not draw anything: read the committed held-out list "
                        "and write its complement over --games-list to "
                        f"{TRAIN_GAMES_FILE}. That file is the --games-list of "
                        "the matched within-environment probe, which has to be "
                        "trained on the same games as the cross-environment one "
                        "for the two columns to be comparable")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing list. Off by default: the "
                        "committed list is a record, and silently redrawing it "
                        "would invalidate every number already reported against it")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    corpus = read_game_list(Path(args.games_list))
    if not corpus:
        raise SystemExit(f"ERROR: no game ids in {args.games_list}")

    if args.train_complement:
        held = read_held_out_games()
        if not held:
            raise SystemExit(
                f"ERROR: {HELD_OUT_GAMES_FILE} does not exist. The complement is "
                "derived from the committed draw; draw it first."
            )
        train = write_train_games(corpus, held)
        print(
            f"wrote {TRAIN_GAMES_FILE}: {len(train)} of {len(corpus)} games "
            f"({len(held)} held out)",
            flush=True,
        )
        return 0

    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(
            f"ERROR: {out} already exists. It is a committed record of a draw; "
            "pass --force only if you mean to invalidate every result produced "
            "against it."
        )

    held = held_out_games(corpus, frac=args.frac, seed=args.seed)
    write_held_out_games(
        held, path=out, frac=args.frac, seed=args.seed, n_total=len(corpus)
    )
    print(f"wrote {out}: {len(held)} of {len(corpus)} games held out", flush=True)
    for game in held:
        print(f"  {game}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
