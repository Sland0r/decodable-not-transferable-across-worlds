"""Stage 3 driver: run every latent-space analysis over one latent dump.

One invocation covers one (dataset, encoder) cell and writes the results tree
that :mod:`atomic_action.report.tables` reads (camera-ready numbering)::

    composition/<dataset>_<model>.json        Table 7 (P2P corpus)
    structure/<dataset>_<model>.json          Tables 1, 16, 19, 20
    probes/<dataset>_<model>_h<N>[_<split>].json
                                              Tables 1-4, 6, 8, 14, 15
    probes/p2p_<model>_sklearn.json           Tables 2 (P2P linear), 14
    per_game/<dataset>_<model>_h<N>.json      Tables 12, 13, 18
    entanglement/<dataset>_<model>.json       Tables 4, 17, 20

``<model>`` carries ``_fixed`` for the fixed frame-pair rule, ``_d<N>`` for a
``--sweep-features`` width and ``_gamesubset`` for a ``--games-list`` run. The
exact invocation behind each table is in :mod:`atomic_action.reproduce`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from ..data.latents import DEFAULT_LATENT_KEY, PAIR_RULES, LatentSet, load_latents
from ..data.taxonomy import P2P_KEYS, RETRO_ACTIONS, canonical_game_id
from .entanglement import entanglement_from_multilabel, entanglement_test
from .probes import per_game_probe, sklearn_multilabel_probe, torch_probe
from .splits import HELD_OUT_GAMES_FILE, SPLITS, read_game_list, resolve_split
from .structure import analyse_structure

STAGES = ("composition", "structure", "probes", "per_game", "entanglement")

#: Filename marker for a run restricted to a game subset (``--games-list``).
#: Every stage carries it, not only the probes: the subset changes the rows each
#: table is computed over, so an unsuffixed structure, per-game or entanglement
#: file would silently overwrite the full-corpus one it is not comparable with.
GAME_SUBSET_SUFFIX = "_gamesubset"


def action_classes(dataset: str) -> Sequence[str]:
    """Class ordering for one dataset."""
    return P2P_KEYS if dataset == "p2p" else RETRO_ACTIONS


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float))


def run_composition(
    latents: LatentSet, dataset: str, out: Path, model: str,
    suffix: str = "", games_meta: Optional[Dict[str, object]] = None,
) -> dict:
    """Label and game composition of one dump (the P2P corpus table).

    P2P: the share of samples on which each key is held (a sample may hold
    several), the mean number of keys per sample, and the samples per game.
    Retro: the share of each action class among labelled rows, and the rows per
    game.
    """
    labelled = latents.labelled()
    games, counts = np.unique(np.asarray(labelled.games), return_counts=True)
    n = len(labelled)
    payload: Dict[str, object] = {
        "n_samples": int(n),
        "n_games": int(games.size),
        "game_samples": {str(g): int(c) for g, c in
                         sorted(zip(games, counts), key=lambda gc: -gc[1])},
    }
    if dataset == "p2p":
        hot = labelled.multi_hot.astype(np.int64)
        payload["key_share"] = {k: float(hot[:, i].mean()) for i, k in enumerate(P2P_KEYS)}
        # ``none`` counts as one label, so this is the sum of the key shares.
        payload["mean_keys_per_sample"] = float(hot.sum(axis=1).mean())
    else:
        y = labelled.action_indices(action_classes(dataset))
        payload["class_share"] = {
            c: float((y == i).mean()) for i, c in enumerate(action_classes(dataset))
        }
    if games_meta:
        payload.update(games_meta)
    _write(out / "composition" / f"{dataset}_{model}{suffix}.json", payload)
    return payload


def run_structure(
    latents: LatentSet, dataset: str, out: Path, model: str,
    classes: Optional[Sequence[str]] = None,
    suffix: str = "", games_meta: Optional[Dict[str, object]] = None,
) -> dict:
    """PCA, Fisher and action centroids for one dump."""
    labelled = latents.labelled()
    if dataset == "p2p":
        # P2P rows can hold several keys; Fisher needs one class per row,
        # so the single-key subset defines the action classes here.
        hot = labelled.multi_hot
        single = hot.sum(axis=1) == 1
        y = np.where(single, hot.argmax(axis=1), -1)
        classes = P2P_KEYS
    else:
        classes = classes or action_classes(dataset)
        y = labelled.action_indices(classes)

    # PCA uses every row; the labelled subset only constrains Fisher.
    result = analyse_structure(latents.Z, y=None, classes=None, source=latents.source)
    supervised = analyse_structure(labelled.Z, y=y, classes=classes, source=labelled.source)
    result.fisher_per_dim = supervised.fisher_per_dim
    result.fisher_best_dim = supervised.fisher_best_dim
    result.fisher_best_score = supervised.fisher_best_score
    result.centroid_distances = supervised.centroid_distances
    result.centroid_labels = supervised.centroid_labels
    result.extra.update(supervised.extra)

    payload = result.to_dict()
    if games_meta:
        payload.update(games_meta)
    _write(out / "structure" / f"{dataset}_{model}{suffix}.json", payload)
    return payload


def run_probes(
    latents: LatentSet,
    dataset: str,
    out: Path,
    model: str,
    hidden_layers: Sequence[int],
    epochs: int,
    seed: int,
    device: Optional[str],
    classes: Optional[Sequence[str]] = None,
    split: str = "random",
    heldout_games: Path = HELD_OUT_GAMES_FILE,
    suffix: str = "",
    games_meta: Optional[Dict[str, object]] = None,
    run_meta: Optional[Dict[str, object]] = None,
) -> Dict[int, dict]:
    """Pooled action probe, plus the game probe on the same vectors."""
    labelled = latents.labelled()
    multilabel = dataset == "p2p"

    if multilabel:
        y = labelled.multi_hot
        key_names = P2P_KEYS
    else:
        y = labelled.action_indices(classes or action_classes(dataset))
        key_names = None

    game_y, _ = labelled.game_indices()
    # The game names (not the integer codes the game probe is trained on) key
    # the per-held-out-game breakdown.
    game_names = np.asarray(labelled.games)
    results: Dict[int, dict] = {}

    # Under a held-out split every probe of the run gets the same index pair,
    # computed from the committed list in configs/heldout_games.txt.
    # ``labelled.games`` is post---games-list, so the two compose: the held-out
    # list is intersected with the games that survived the restriction.
    if multilabel and split != "random":
        raise SystemExit(
            "ERROR: the held-out-game splits are defined for Retro only; "
            "P2P probes use --split random."
        )
    indices, split_meta = resolve_split(split, labelled.games, path=heldout_games)
    grouped = indices is not None
    probe_groups = game_names if grouped else None

    for h in hidden_layers:
        action = torch_probe(
            labelled.Z, y, hidden_layers=h, multilabel=multilabel,
            epochs=epochs, seed=seed, device=device, key_names=key_names,
            label=f"{dataset}/{model}/action/h{h}",
            groups=probe_groups, indices=indices,
        )
        payload = action.to_dict()
        # Which frame-pair rule and head produced these rows, so every cell is
        # self-describing.
        if run_meta:
            payload.update(run_meta)
        if split != "random":
            payload.update(split_meta)
        if games_meta:
            payload.update(games_meta)

        # The game probe is the comparison that carries the paper's argument, so
        # it is trained on exactly the same vectors and split as the action probe.
        if not grouped and np.unique(game_y).size >= 2:
            game = torch_probe(
                labelled.Z, game_y, hidden_layers=h, multilabel=False,
                epochs=epochs, seed=seed, device=device,
                label=f"{dataset}/{model}/game/h{h}",
            )
            payload["game_accuracy"] = game.accuracy
            payload["game_n_classes"] = game.n_classes
        else:
            payload["game_accuracy"] = None

        # The row restriction comes first: it says which rows exist at all, and
        # the split suffixes then say how those rows were divided.
        file_suffix = suffix + ("" if split == "random" else f"_{split}")
        _write(out / "probes" / f"{dataset}_{model}_h{h}{file_suffix}.json", payload)
        results[h] = payload

    # The P2P linear numbers (Tables 2 and 14) come from the convex logistic
    # fit, not SGD.
    if multilabel:
        sk = sklearn_multilabel_probe(
            labelled.Z, labelled.multi_hot, key_names=P2P_KEYS, seed=seed,
            label=f"p2p/{model}/sklearn",
        )
        sk_payload = sk.to_dict()
        if run_meta:
            sk_payload.update(run_meta)
        if games_meta:
            sk_payload.update(games_meta)
        _write(out / "probes" / f"p2p_{model}_sklearn{suffix}.json", sk_payload)
        results["sklearn"] = sk_payload

    return results


def run_per_game(
    latents: LatentSet,
    dataset: str,
    out: Path,
    model: str,
    hidden_layers: Sequence[int],
    epochs: int,
    seed: int,
    device: Optional[str],
    min_samples: int,
    classes: Optional[Sequence[str]] = None,
    suffix: str = "",
    games_meta: Optional[Dict[str, object]] = None,
) -> Dict[int, dict]:
    """An independent probe per game (Tables 12, 13, 18)."""
    labelled = latents.labelled()
    multilabel = dataset == "p2p"
    y = (
        labelled.multi_hot
        if multilabel
        else labelled.action_indices(classes or action_classes(dataset))
    )

    results: Dict[int, dict] = {}
    for h in hidden_layers:
        summary = per_game_probe(
            labelled.Z, y, labelled.games, hidden_layers=h, multilabel=multilabel,
            min_samples=min_samples, key_names=P2P_KEYS if multilabel else None,
            epochs=epochs, seed=seed, device=device,
            label=f"{dataset}/{model}/h{h}",
        )
        payload = summary.to_dict()

        # Table 13 reports the across-game mean of each multi-label metric.
        if multilabel:
            for field in ("exact_match", "hamming", "baseline"):
                values = [
                    r.to_dict()[field]
                    for r in summary.per_game.values()
                    if r.to_dict().get(field) is not None
                ]
                payload[f"mean_{field}"] = float(np.mean(values)) if values else None

        if games_meta:
            payload.update(games_meta)
        _write(out / "per_game" / f"{dataset}_{model}_h{h}{suffix}.json", payload)
        results[h] = payload
    return results


def run_entanglement(
    latents: LatentSet, dataset: str, out: Path, model: str, seed: int,
    samples_per_group: int, classes: Optional[Sequence[str]] = None,
    suffix: str = "", games_meta: Optional[Dict[str, object]] = None,
) -> dict:
    """Entanglement ratio (Tables 4, 17, 20)."""
    labelled = latents.labelled()
    game_y, _ = labelled.game_indices()

    if dataset == "p2p":
        result = entanglement_from_multilabel(
            labelled.Z, labelled.multi_hot, game_y, seed=seed,
            samples_per_group=samples_per_group, source=labelled.source,
        )
    else:
        result = entanglement_test(
            labelled.Z, labelled.action_indices(classes or action_classes(dataset)),
            game_y, seed=seed,
            samples_per_group=samples_per_group, source=labelled.source,
        )

    payload = result.to_dict()
    if games_meta:
        payload.update(games_meta)
    _write(out / "entanglement" / f"{dataset}_{model}{suffix}.json", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.analysis.run",
        description="Run the latent-space analyses over one extracted latent dump.",
    )
    p.add_argument("--latents", required=True, help="latent dump directory (stage 2 output)")
    p.add_argument("--dataset", default="retro", choices=["retro", "p2p"])
    p.add_argument("--model", required=True,
                   help="label for the output files, e.g. adaworld, olafworld, "
                        "videoflextok_1536, videoflextok_192")
    p.add_argument("--results", default="results", help="results root (default: results)")
    p.add_argument("--stages", nargs="*", default=list(STAGES), choices=list(STAGES))
    p.add_argument("--latent-key", default=DEFAULT_LATENT_KEY, choices=list(PAIR_RULES),
                   help="frame-pair rule of a Retro AdaWorld/Olaf-World dump "
                        "(default: %(default)s). Results of the fixed rule get a "
                        "_fixed suffix on the model label, so the two rules never "
                        "overwrite each other")
    p.add_argument("--head", default=None, choices=["align", "vae"],
                   help="Olaf-World head (default: the aligned one)")
    p.add_argument("--vft-latent-frame", type=int, default=None,
                   help="VideoFlexTok token dumps only: retained latent frame to "
                        "read as the latent action. Default (2) is the action "
                        "block, i.e. every published number; 1 is the pre-action "
                        "latent, the null-transition control")
    p.add_argument("--max-features", type=int, default=None,
                   help="truncate latents to the first N dims (192 = VideoFlexTok 32x6)")
    p.add_argument("--sweep-features", type=int, nargs="*", default=None,
                   help="run the whole analysis once per listed width, from a single "
                        "load of the dump. Output labels get a _d<N> suffix. For the "
                        "VideoFlexTok token ladder: --sweep-features 48 96 192 384 768 1536 "
                        "(8/16/32/64/128/256 tokens x 6 FSQ channels). Overrides "
                        "--max-features.")
    p.add_argument("--hidden-layers", type=int, nargs="*",
                   default=[0, 1, 2],
                   help="probe depths to fit: 0 = linear, N = MLP-N (default: 0 1 2)")
    p.add_argument("--split", default="random", choices=list(SPLITS),
                   help="'random' (default): a shuffled 80/20 over rows, the "
                        "within-environment protocol. 'heldout_matched': the 39 "
                        "games of configs/heldout_games.txt are the test set, and "
                        "the probe trains on exactly the 80%% subsample of the 154 "
                        "training games that a '--games-list "
                        "configs/train_games.txt --split random' run trains on, so "
                        "within and cross are one fitted probe scored on two test "
                        "sets (Q3). 'heldout': the same 39 test games, trained on "
                        "every row of the 154 training games (pair-rule "
                        "comparison). Held-out results get a _<split> suffix and "
                        "record the games they held out")
    p.add_argument("--heldout-games", type=Path, default=HELD_OUT_GAMES_FILE,
                   help="held-out game list for the held-out splits "
                        "(default: configs/heldout_games.txt)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--games-list", default=None,
                   help="restrict the run to the game ids in this file, one per "
                        "line, '#' comments allowed (configs/train_games.txt for "
                        "the within-environment cell of Q3). Every output gets a "
                        f"{GAME_SUBSET_SUFFIX} suffix and records the list it was "
                        "restricted to")
    p.add_argument("--min-samples", type=int, default=20,
                   help="skip games with fewer rows than this in per-game mode")
    p.add_argument("--samples-per-group", type=int, default=1000,
                   help="entanglement subsample cap per (game, action) group")
    p.add_argument("--max-files", type=int, default=None, help="load only the first N dump files")
    p.add_argument("--quiet", action="store_true")
    return p


def run_cell(
    latents: LatentSet, args, out: Path, model: str,
    suffix: str = "", games_meta: Optional[Dict[str, object]] = None,
) -> None:
    """Every requested stage for one (dump, width) cell.

    ``suffix`` and ``games_meta`` travel together: both are empty unless
    ``--games-list`` restricts the run.
    """
    classes = action_classes(args.dataset)

    if "composition" in args.stages:
        run_composition(latents, args.dataset, out, model, suffix=suffix, games_meta=games_meta)

    if "structure" in args.stages:
        run_structure(latents, args.dataset, out, model, classes,
                      suffix=suffix, games_meta=games_meta)
        if not args.quiet:
            print("[analysis] structure done", flush=True)

    if "probes" in args.stages:
        run_probes(latents, args.dataset, out, model, args.hidden_layers,
                   args.epochs, args.seed, args.device, classes,
                   split=args.split, heldout_games=args.heldout_games,
                   suffix=suffix, games_meta=games_meta,
                   run_meta={"latent_key": args.latent_key, "head": args.head})
        if not args.quiet:
            print("[analysis] probes done", flush=True)

    if "per_game" in args.stages:
        run_per_game(latents, args.dataset, out, model, args.hidden_layers,
                     args.epochs, args.seed, args.device, args.min_samples, classes,
                     suffix=suffix, games_meta=games_meta)
        if not args.quiet:
            print("[analysis] per-game done", flush=True)

    if "entanglement" in args.stages:
        run_entanglement(latents, args.dataset, out, model, args.seed,
                         args.samples_per_group, classes,
                         suffix=suffix, games_meta=games_meta)
        if not args.quiet:
            print("[analysis] entanglement done", flush=True)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.results)

    # One load serves every width in a sweep: loading and dequantising the
    # VideoFlexTok token dump dominates the run time, and truncate() returns a
    # view, so the ladder costs no extra memory.
    base = load_latents(
        args.latents,
        dataset=args.dataset,
        latent_key=args.latent_key,
        head=args.head,
        max_files=args.max_files,
        vft_latent_frame=args.vft_latent_frame,
    )

    # The game subset is applied before anything downstream sees the rows.
    games_meta: Dict[str, object] = {}
    if args.games_list:
        wanted = read_game_list(Path(args.games_list))
        if wanted is None:
            raise SystemExit(f"ERROR: --games-list {args.games_list} does not exist")
        if not wanted:
            raise SystemExit(f"ERROR: no game ids in {args.games_list}, only comments")
        # Canonical on both sides: the lists are written in emulator ids
        # (`8Eyes-Nes`), a dump row carries the directory name
        # (`retro_8eyes-nes_v0.0.0_retro`).
        present = {canonical_game_id(g) for g in base.games}
        kept = sorted(present & {canonical_game_id(g) for g in wanted})
        if not kept:
            raise SystemExit(
                f"ERROR: none of the {len(wanted)} ids in {args.games_list} name a "
                f"game in this dump (dump has e.g. {sorted(set(base.games))[:3]}). "
                "The two were built from different id conventions; a silent empty "
                "run would look exactly like a very bad result."
            )
        base = base.filter_games(wanted)
        # Which list, how long it was, and how much of it this dump could honour.
        games_meta = {
            "games_list": str(args.games_list),
            "n_games_list": len(wanted),
            "n_games_kept": len(kept),
        }
        if not args.quiet:
            print(f"[analysis] --games-list {args.games_list}: kept {len(kept)} of "
                  f"{len(present)} games, {len(base)} rows", flush=True)

    suffix = GAME_SUBSET_SUFFIX if games_meta else ""

    model = args.model + ("_fixed" if args.latent_key == "fixed" else "")
    if args.sweep_features:
        cells = [(f"{model}_d{d}", d) for d in args.sweep_features]
    else:
        cells = [(model, args.max_features)]

    for model, dim in cells:
        latents = base.truncate(dim)
        if not args.quiet:
            print(f"[analysis] {args.dataset}/{model}: {latents.summary()}", flush=True)
        t0 = time.time()
        run_cell(latents, args, out, model, suffix=suffix, games_meta=games_meta)
        if not args.quiet:
            print(f"[analysis] {model} complete in {time.time() - t0:.0f}s", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
