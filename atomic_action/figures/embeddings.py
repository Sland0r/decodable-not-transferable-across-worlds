"""Figures 9-10: t-SNE and UMAP projections of the latent action spaces.

Every panel is the same scatter plot drawn twice, once coloured by action and
once by game. Read side by side they carry the paper's qualitative claim: the
latents cluster by game, and no action colour holds a region of its own.

* **Figure 9** (``fig:per_game_umap``) — per-game VideoFlexTok UMAP
  (``--per-game``): within a single game the actions form clusters in some
  games and none in others.
* **Figure 10** (``fig:retro_umap_grid``) — the global UMAP of each encoder on
  Retro, coloured by action and by game. The t-SNE and PCA panels, the P2P
  dumps and the VideoFlexTok 32x6 truncation are drawn by the same code; the
  paper states that the t-SNE, P2P and 32x6 projections show the same
  structure but does not include them.

t-SNE and UMAP are stochastic and sensitive to their neighbourhood parameters,
so ``--sweep`` also draws the grid across a range of those parameters. The
single-setting defaults reproduce the published panels.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402

from ..data.latents import LatentSet  # noqa: E402
from ..data.taxonomy import RETRO_ACTIONS  # noqa: E402
from . import add_latent_arguments, latents_from_args  # noqa: E402

DEFAULT_SEED = 42
DEFAULT_MAX_SAMPLES = 10000

#: Above this width t-SNE gets a PCA pre-reduction; without it the distance
#: computation dominates the runtime and the embedding barely changes.
TSNE_PCA_DIMS = 50

#: Parameter grids for ``--sweep``.
SWEEP_UMAP_NEIGHBOURS: Sequence[int] = (15, 50, 100)
SWEEP_UMAP_MIN_DIST: Sequence[float] = (0.1, 0.5, 0.8)
SWEEP_TSNE_PERPLEXITY: Sequence[int] = (5, 30, 50, 100)
SWEEP_PCA_PAIRS: Sequence[Tuple[int, int]] = ((0, 1), (0, 2), (1, 2), (0, 3))

#: Beyond 20 classes ``tab20`` starts repeating, so the palette switches to a
#: continuous map. Retro has 4 actions and the figures cap games at 10.
PALETTE_SWITCH = 20


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------


def run_pca(Z: np.ndarray, n_components: int = 2, seed: int = DEFAULT_SEED):
    pca = PCA(n_components=min(n_components, *Z.shape), random_state=seed)
    return pca.fit_transform(Z), pca


def run_tsne(Z: np.ndarray, perplexity: float = 30, seed: int = DEFAULT_SEED) -> np.ndarray:
    if Z.shape[1] > TSNE_PCA_DIMS:
        Z = PCA(n_components=min(TSNE_PCA_DIMS, *Z.shape), random_state=seed).fit_transform(Z)
    # `max_iter` replaced `n_iter` in scikit-learn 1.5; the value is the library
    # default.
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, max_iter=1000)
    return tsne.fit_transform(Z)


def _stub_triton() -> None:
    """Keep ``import umap`` from segfaulting on a CPU node.

    umap-learn's package __init__ imports ParametricUMAP, which imports
    TensorFlow, which (in some environments) drags in torchvision ->
    torch._dynamo -> triton. Loading triton's native module on a machine with
    no GPU can segfault the interpreter, while the same import succeeds on a
    GPU machine. Nothing downstream of a figure needs triton, and torch guards
    its own import of it with ``except ImportError``, so binding the name to
    None turns the crash into the fallback torch already handles.

    A process that has already imported triton successfully is left alone.
    """
    import sys

    sys.modules.setdefault("triton", None)


def run_umap(
    Z: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    n_components: int = 2,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    _stub_triton()
    try:
        import umap
    except ImportError as exc:
        raise ImportError(
            "umap-learn is required for UMAP figures. Install it with:\n"
            "    pip install 'atomic-action[umap]'"
        ) from exc
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=seed,
    )
    return reducer.fit_transform(Z)


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------


def scatter_plot(
    coords: np.ndarray,
    labels: Sequence[Optional[str]],
    title: str,
    out_path: Path,
    dot_size: float = 50,
    legend_fontsize: float = 16,
    fig_width: float = 20,
    fig_height: float = 12,
    title_fontsize: float = 20,
    dpi: int = 150,
) -> Optional[Path]:
    """Scatter ``coords`` coloured by ``labels``, with a manual class legend."""
    keep = [i for i, lab in enumerate(labels) if lab is not None]
    if not keep:
        return None
    coords = coords[keep]
    values = [str(labels[i]) for i in keep]

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(values)
    classes = list(encoder.classes_)
    n = len(classes)

    cmap = plt.colormaps["tab20" if n <= PALETTE_SWITCH else "gist_rainbow"].resampled(n)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.scatter(coords[:, 0], coords[:, 1], c=encoded, cmap=cmap,
               alpha=0.5, s=dot_size, linewidths=0)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=cmap(i / max(n - 1, 1)),
                   markersize=legend_fontsize * 1.2, label=cls)
        for i, cls in enumerate(classes)
    ]
    ax.legend(handles=handles, title="Label", bbox_to_anchor=(1.02, 1),
              loc="upper left", fontsize=legend_fontsize, ncol=max(1, n // 30))

    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# Selection helpers
# --------------------------------------------------------------------------


def subsample(latents: LatentSet, max_samples: int, seed: int) -> LatentSet:
    if len(latents) <= max_samples:
        return latents
    idx = np.random.default_rng(seed).choice(len(latents), max_samples, replace=False)
    return LatentSet(
        Z=latents.Z[idx],
        actions=[latents.actions[i] for i in idx],
        games=[latents.games[i] for i in idx],
        multi_hot=None if latents.multi_hot is None else latents.multi_hot[idx],
        source=latents.source,
        files=latents.files,
    )


def limit_games(latents: LatentSet, max_games: Optional[int], seed: int) -> LatentSet:
    """Keep a random subset of games, so the game legend stays readable."""
    if not max_games:
        return latents
    games = sorted(set(latents.games))
    if len(games) <= max_games:
        return latents
    chosen = set(np.random.default_rng(seed).choice(games, max_games, replace=False))
    keep = [i for i, g in enumerate(latents.games) if g in chosen]
    return LatentSet(
        Z=latents.Z[keep],
        actions=[latents.actions[i] for i in keep],
        games=[latents.games[i] for i in keep],
        multi_hot=None if latents.multi_hot is None else latents.multi_hot[keep],
        source=latents.source,
        files=latents.files,
    )


def action_labels(latents: LatentSet) -> List[Optional[str]]:
    """Colour labels for the action panels.

    P2P rows can hold several keys at once, so the label is the joined key set;
    that is what makes the P2P action panels visibly unstructured.
    """
    if not latents.is_multilabel:
        return list(latents.actions)
    from ..data.taxonomy import P2P_KEYS

    out: List[Optional[str]] = []
    for row in latents.multi_hot:
        pressed = [k for k, v in zip(P2P_KEYS, row) if v]
        out.append("+".join(sorted(pressed)) if pressed else "none")
    return out


# --------------------------------------------------------------------------
# Drivers
# --------------------------------------------------------------------------


def render_global(
    latents: LatentSet,
    out_dir: Path,
    methods: Sequence[str] = ("pca", "tsne", "umap"),
    seed: int = DEFAULT_SEED,
    **style,
) -> Dict[str, Path]:
    """The action and game panels per method (Figure 10 uses the UMAP pair)."""
    written: Dict[str, Path] = {}
    actions = action_labels(latents)
    games = list(latents.games)

    embeddings: Dict[str, np.ndarray] = {}
    if "pca" in methods:
        embeddings["pca"], _ = run_pca(latents.Z, seed=seed)
    if "tsne" in methods:
        embeddings["tsne"] = run_tsne(latents.Z, seed=seed)
    if "umap" in methods:
        embeddings["umap"] = run_umap(latents.Z, seed=seed)

    display = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}
    for method, coords in embeddings.items():
        for kind, labels in (("actions", actions), ("games", games)):
            noun = "action" if kind == "actions" else "game"
            path = scatter_plot(
                coords, labels,
                title=f"{display[method]} — colored by {noun}",
                out_path=out_dir / f"{method}_{kind}.png",
                **style,
            )
            if path:
                written[f"{method}_{kind}"] = path
    return written


def render_per_game(
    latents: LatentSet,
    out_dir: Path,
    method: str = "umap",
    min_samples: int = 20,
    seed: int = DEFAULT_SEED,
    **style,
) -> Dict[str, Path]:
    """Figure 9: one embedding per game, coloured by action."""
    written: Dict[str, Path] = {}
    target = out_dir / "per_game" / method
    actions = action_labels(latents)

    for game, idx in sorted(latents.by_game().items()):
        n = len(idx)
        if n < min_samples:
            continue
        Z_g = latents.Z[idx]
        labels_g = [actions[i] for i in idx]
        try:
            if method == "pca":
                coords, _ = run_pca(Z_g, seed=seed)
            elif method == "tsne":
                coords = run_tsne(Z_g, perplexity=max(2, min(30, n // 3)), seed=seed)
            else:
                coords = run_umap(Z_g, n_neighbors=max(2, min(15, n - 1)), seed=seed)
        except (ValueError, ImportError) as exc:
            print(f"[fig14] {game}: skipped ({exc})")
            continue

        # The two spaces before "(n=" reproduce the published caption exactly.
        title = f"{game}\n{method.upper()} — colored by action  (n={n})"
        path = scatter_plot(coords, labels_g, title, target / f"{game}_{method}.png", **style)
        if path:
            written[game] = path
    return written


def render_sweep(
    latents: LatentSet,
    out_dir: Path,
    methods: Sequence[str] = ("pca", "tsne", "umap"),
    colour_by: Sequence[str] = ("action", "game"),
    seed: int = DEFAULT_SEED,
    **style,
) -> Dict[str, Path]:
    """Parameter sweeps, for checking that a conclusion is not an artefact."""
    written: Dict[str, Path] = {}
    label_sets = {"action": action_labels(latents), "game": list(latents.games)}

    for method in methods:
        target = out_dir / "sweep" / method
        if method == "umap":
            for nn in SWEEP_UMAP_NEIGHBOURS:
                for md in SWEEP_UMAP_MIN_DIST:
                    coords = run_umap(latents.Z, n_neighbors=nn, min_dist=md, seed=seed)
                    for kind in colour_by:
                        p = scatter_plot(
                            coords, label_sets[kind],
                            f"UMAP (n_neighbors={nn}, min_dist={md}) — colored by {kind}",
                            target / f"umap_nn{nn}_md{md}_{kind}.png", **style)
                        if p:
                            written[p.name] = p
        elif method == "tsne":
            for perp in SWEEP_TSNE_PERPLEXITY:
                if perp >= len(latents):
                    continue
                coords = run_tsne(latents.Z, perplexity=perp, seed=seed)
                for kind in colour_by:
                    p = scatter_plot(
                        coords, label_sets[kind],
                        f"t-SNE (perplexity={perp}) — colored by {kind}",
                        target / f"tsne_perp{perp}_{kind}.png", **style)
                    if p:
                        written[p.name] = p
        else:
            max_pc = max(max(pair) for pair in SWEEP_PCA_PAIRS) + 1
            coords_all, _ = run_pca(latents.Z, n_components=max_pc, seed=seed)
            for i, j in SWEEP_PCA_PAIRS:
                if max(i, j) >= coords_all.shape[1]:
                    continue
                pair = coords_all[:, [i, j]]
                for kind in colour_by:
                    p = scatter_plot(
                        pair, label_sets[kind],
                        f"PCA (PC{i + 1} vs PC{j + 1}) — colored by {kind}",
                        target / f"pca_pc{i + 1}pc{j + 1}_{kind}.png", **style)
                    if p:
                        written[p.name] = p
    return written


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.figures.embeddings",
        description="Figures 9-10: t-SNE and UMAP projections coloured by action and by game.",
    )
    p.add_argument("--out", default=None, metavar="DIR", help="output directory")
    p.add_argument("--method", default="all", choices=["pca", "tsne", "umap", "all"])
    p.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES)
    p.add_argument("--max-games", type=int, default=10,
                   help="subsample this many games so the legend stays readable")
    p.add_argument("--filter-actions", default=",".join(RETRO_ACTIONS),
                   help="comma-separated action names to keep ('' keeps everything)")
    p.add_argument("--per-game", action="store_true", help="Figure 9: one plot per game")
    p.add_argument("--per-game-method", default="umap", choices=["pca", "tsne", "umap"])
    p.add_argument("--min-samples", type=int, default=20)
    p.add_argument("--sweep", action="store_true", help="also emit the parameter sweeps")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--dot-size", type=float, default=50)
    p.add_argument("--legend-fontsize", type=float, default=16)
    p.add_argument("--fig-width", type=float, default=20)
    p.add_argument("--fig-height", type=float, default=12)
    p.add_argument("--title-fontsize", type=float, default=20)
    p.add_argument("--dpi", type=int, default=150)
    add_latent_arguments(p)
    return p


def main(argv=None) -> int:
    from ..config import paths_from_args

    args = build_parser().parse_args(argv)
    paths = paths_from_args(args)
    latents, name = latents_from_args(args, paths)

    if args.filter_actions and not latents.is_multilabel:
        keep_names = {a.strip() for a in args.filter_actions.split(",") if a.strip()}
        keep = [i for i, a in enumerate(latents.actions) if a in keep_names]
        if not keep:
            raise SystemExit(
                f"ERROR: no rows left after --filter-actions {args.filter_actions!r}. "
                f"Labels present: {sorted({a for a in latents.actions if a})}"
            )
        latents = LatentSet(
            Z=latents.Z[keep],
            actions=[latents.actions[i] for i in keep],
            games=[latents.games[i] for i in keep],
            source=latents.source,
            files=latents.files,
        )

    latents = subsample(latents, args.max_samples, args.seed)
    latents = limit_games(latents, args.max_games, args.seed)
    print(f"[fig] {name}: {latents.summary()}")

    out_dir = Path(args.out) if args.out else paths.figures_root / f"embeddings_{name}"
    style = dict(
        dot_size=args.dot_size,
        legend_fontsize=args.legend_fontsize,
        fig_width=args.fig_width,
        fig_height=args.fig_height,
        title_fontsize=args.title_fontsize,
        dpi=args.dpi,
    )
    methods = ("pca", "tsne", "umap") if args.method == "all" else (args.method,)

    written = render_global(latents, out_dir, methods, seed=args.seed, **style)
    if args.per_game:
        written.update(
            render_per_game(latents, out_dir, args.per_game_method,
                            args.min_samples, args.seed, **style)
        )
    if args.sweep:
        written.update(render_sweep(latents, out_dir, methods, seed=args.seed, **style))

    print(f"[fig] wrote {len(written)} plot(s) under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
