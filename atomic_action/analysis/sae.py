"""SAE sweep driver: is action information in superposition, or absent?

The SAE analysis of Q1 (``subsec:present``; detailed results in the appendix,
``sec:sae_entanglement``). For each sparsity level ``k`` this trains a top-k
sparse autoencoder on a latent dump, then measures three things on the resulting
over-complete basis, separately for *game* and *action* labels:

* probe accuracy (linear and MLP) — Table 10 (``tab:sae_sweep``) and Figures
  5-7 (``fig:adaworld_accuracy``, ``fig:olafworld_accuracy``,
  ``fig:videoflextok_accuracy``)
* Pearson correlation between individual features and class indicators —
  Table 11 (``tab:sae_corr_fisher``)
* per-feature Fisher score — Table 11 and Figure 2 (``fig:fisher_lams``)

Each is also computed on the raw (non-SAE) latents so the figures can show the
sparse basis against its own baseline. The result is a single JSON per dump that
:mod:`atomic_action.figures.sae_curves` renders.

The finding this produces on Retro: game statistics climb with ``k`` on the two
LAMs (the information was there, spread across directions; VideoFlexTok starts
saturated), while action probe accuracy stays flat and action Fisher stays near
zero at every ``k``. The sparse basis linearises game identity but surfaces no
comparably action-selective features.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..config import add_path_arguments, paths_from_args
from ..data.latents import DEFAULT_LATENT_KEY, PAIR_RULES, load_latents
from ..data.taxonomy import RETRO_ACTIONS
from ..models.sae import (
    DEFAULT_K_VALUES,
    default_feature_dim,
    encode_dataset,
    feature_fisher_scores,
    feature_label_correlation,
    top_k_summary,
    train_sae,
)
from .probes import torch_probe

#: Probe depths reported per k. 0 is the linear probe, 3 the "MLP" series.
PROBE_DEPTHS: Sequence[int] = (0, 3)

#: How many of the best features the "mean" statistic averages over.
TOP_FEATURES = 10


def _label_stats(features: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Correlation and Fisher summaries of ``features`` against ``labels``."""
    corr = feature_label_correlation(features, labels)
    fisher = feature_fisher_scores(features, labels)
    corr_mean, corr_max = top_k_summary(corr, TOP_FEATURES)
    fisher_mean, fisher_max = top_k_summary(fisher, TOP_FEATURES)
    return {
        "corr_mean_top": corr_mean,
        "corr_max": corr_max,
        "fisher_mean_top": fisher_mean,
        "fisher_max": fisher_max,
    }


def _probe_accuracies(
    features: np.ndarray,
    labels: np.ndarray,
    depths: Sequence[int],
    epochs: int,
    seed: int,
    device: Optional[str],
) -> Dict[str, float]:
    """Probe accuracy at each depth, keyed ``"linear"`` / ``"mlp"``."""
    out: Dict[str, float] = {}
    for depth in depths:
        name = "linear" if depth == 0 else "mlp"
        try:
            result = torch_probe(
                features,
                labels,
                hidden_layers=depth,
                epochs=epochs,
                seed=seed,
                device=device,
            )
            out[name] = result.accuracy
        except ValueError:
            out[name] = float("nan")
    return out


def run_sae_sweep(
    Z: np.ndarray,
    action_labels: np.ndarray,
    game_labels: np.ndarray,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
    feature_dim: Optional[int] = None,
    epochs: int = 100,
    probe_epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    subtract_mean: bool = True,
    seed: int = 42,
    device: Optional[str] = None,
    probe_depths: Sequence[int] = PROBE_DEPTHS,
    verbose: bool = True,
) -> dict:
    """Train one SAE per ``k`` and collect every per-``k`` statistic.

    Returns a JSON-serialisable dict with a ``raw`` block (the baseline
    reference lines in Figures 2 and 5-7) and a ``sweep`` list, one entry per
    ``k``.
    """
    Z = np.asarray(Z, dtype=np.float32)
    feature_dim = feature_dim or default_feature_dim(Z.shape[1])
    k_values = [int(k) for k in k_values]

    raw = {
        "game": {
            **_label_stats(Z, game_labels),
            **_probe_accuracies(Z, game_labels, probe_depths, probe_epochs, seed, device),
        },
        "action": {
            **_label_stats(Z, action_labels),
            **_probe_accuracies(Z, action_labels, probe_depths, probe_epochs, seed, device),
        },
    }

    sweep: List[dict] = []
    for k in k_values:
        if k > feature_dim:
            continue
        if verbose:
            print(f"[sae] k={k} (F={feature_dim}) ...", flush=True)

        fit = train_sae(
            Z,
            k=k,
            feature_dim=feature_dim,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            subtract_mean=subtract_mean,
            seed=seed,
            device=device,
        )
        feats = encode_dataset(fit.model, Z, device=device)

        entry = {
            "k": k,
            **fit.to_dict(),
            "game": {
                **_label_stats(feats, game_labels),
                **_probe_accuracies(
                    feats, game_labels, probe_depths, probe_epochs, seed, device
                ),
            },
            "action": {
                **_label_stats(feats, action_labels),
                **_probe_accuracies(
                    feats, action_labels, probe_depths, probe_epochs, seed, device
                ),
            },
        }
        sweep.append(entry)

        if verbose:
            print(
                f"       recon EV={fit.explained_variance:.4f} dead={fit.dead_features} "
                f"game_lin={entry['game'].get('linear', float('nan')):.3f} "
                f"act_lin={entry['action'].get('linear', float('nan')):.3f}",
                flush=True,
            )

    return {
        "feature_dim": feature_dim,
        "latent_dim": int(Z.shape[1]),
        "config": {
            "epochs": epochs,
            "probe_epochs": probe_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "subtract_mean": subtract_mean,
            "seed": seed,
            "k_values": k_values,
            "probe_depths": list(probe_depths),
        },
        "raw": raw,
        "sweep": sweep,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _action_labels(latents, dataset: str) -> np.ndarray:
    """Integer action class per row, or ``-1`` where there is no single class.

    The sweep's correlation, Fisher and probe steps all want one class per row.
    Retro has that. A P2P row is a multi-hot over ten keys, so the single-key
    subset defines the classes, as
    :func:`atomic_action.analysis.run.run_structure` does for Fisher.
    """
    if dataset != "p2p":
        return latents.action_indices(RETRO_ACTIONS)
    hot = latents.multi_hot
    if hot is None:
        raise SystemExit(
            "ERROR: --dataset p2p but the dump carries no keyboard labels; "
            "check that --latents points at a P2P extraction."
        )
    single = hot.sum(axis=1) == 1
    return np.where(single, hot.argmax(axis=1), -1).astype(np.int64)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.analysis.sae",
        description="Train top-k SAEs over a latent dump and measure how much "
        "action and game structure the sparse basis exposes (Tables 10-11, "
        "Figures 2, 5-7).",
    )
    p.add_argument("--latents", required=True, help="latent dump directory (stage 2 output)")
    p.add_argument("--dataset", default="retro", choices=["retro", "p2p"])
    p.add_argument("--latent-key", default=DEFAULT_LATENT_KEY, choices=list(PAIR_RULES),
                   help="frame-pair rule of a Retro AdaWorld/Olaf-World dump "
                        "(default: %(default)s; the paper's SAE sweeps use fixed)")
    p.add_argument("--head", default=None, choices=["align", "vae"],
                   help="Olaf-World head; default picks the aligned one")
    p.add_argument("--max-features", type=int, default=None,
                   help="truncate latents to the first N dims (192 for VideoFlexTok 32x6)")
    p.add_argument("--k", type=int, nargs="*", default=list(DEFAULT_K_VALUES),
                   help=f"sparsity levels to sweep (default: {list(DEFAULT_K_VALUES)})")
    p.add_argument("--feature-dim", type=int, default=None,
                   help="SAE width; default follows the paper's SAE appendix "
                        "(256 for 32-d, 512 for 192-d)")
    p.add_argument("--epochs", type=int, default=100, help="SAE training epochs")
    p.add_argument("--probe-epochs", type=int, default=50, help="probe training epochs")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--no-mean-centering", dest="subtract_mean", action="store_false",
                   help="keep the SAE's input mean at zero instead of the data "
                        "mean (the k=1 ablation in the paper's SAE appendix)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--max-files", type=int, default=None,
                   help="load only the first N dump files, for quick runs")
    p.add_argument("--max-samples", type=int, default=None,
                   help="subsample rows before fitting, for quick runs")
    p.add_argument("--out", required=True, help="destination JSON")
    p.add_argument("--quiet", action="store_true")
    add_path_arguments(p)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    paths_from_args(args)  # validates the override set even when unused here

    latents = load_latents(
        args.latents,
        dataset=args.dataset,
        latent_key=args.latent_key,
        head=args.head,
        max_files=args.max_files,
    ).labelled()
    latents = latents.truncate(args.max_features)

    all_actions = _action_labels(latents, args.dataset)
    if args.max_samples is not None and len(latents) > args.max_samples:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(latents), args.max_samples, replace=False)
        Z = latents.Z[idx]
        actions = all_actions[idx]
        games = latents.game_indices()[0][idx]
    else:
        Z = latents.Z
        actions = all_actions
        games = latents.game_indices()[0]

    if not args.quiet:
        print(f"[sae] {latents.summary()}", flush=True)

    result = run_sae_sweep(
        Z,
        action_labels=actions,
        game_labels=games,
        k_values=args.k,
        feature_dim=args.feature_dim,
        epochs=args.epochs,
        probe_epochs=args.probe_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        subtract_mean=args.subtract_mean,
        seed=args.seed,
        device=args.device,
        verbose=not args.quiet,
    )
    result["source"] = latents.source
    result["n_samples"] = int(len(latents))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    if not args.quiet:
        print(f"[sae] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
