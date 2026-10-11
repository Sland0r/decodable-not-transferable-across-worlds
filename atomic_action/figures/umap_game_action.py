"""Figure 3: VideoFlexTok latents cluster by game; actions separate only within one.

Panels (a) and (b) are one UMAP embedding of the same selection as the
appendix's global projection (Figure 10 (c, f): the four action classes,
10,000 rows subsampled with seed 42, then 10 games drawn with seed 42),
coloured by game and by action. Panel (c) embeds the rows of one of those games on their own. The game
key numbers each game by its position in ``configs/retro_games.txt`` (the
paper's game list).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ..config import REPO_ROOT
from ..data.taxonomy import RETRO_ACTIONS
from . import load_dump
from .embeddings import (
    DEFAULT_MAX_SAMPLES,
    DEFAULT_SEED,
    PALETTE_SWITCH,
    action_labels,
    limit_games,
    run_umap,
    subsample,
)

#: The game of panel (c) in the paper (number 82 of the game list).
DEFAULT_ZOOM_GAME = "retro_jetsonsinvasionoftheplanetpirates-snes_v0.0.0_retro"


def _game_numbers() -> dict:
    lines = (REPO_ROOT / "configs" / "retro_games.txt").read_text().splitlines()
    ids = [l.strip() for l in lines if l.strip() and not l.lstrip().startswith("#")]
    return {g.lower(): i + 1 for i, g in enumerate(ids)}


def _game_label(game: str, numbers: dict) -> str:
    gid = game.removeprefix("retro_").removesuffix("_retro").removesuffix("_v0.0.0")
    return str(numbers.get(gid.lower(), gid))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m atomic_action.figures.umap_game_action",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--latents", required=True, help="VideoFlexTok Retro latent dump")
    p.add_argument("--out", required=True, help="output PNG")
    p.add_argument("--zoom-game", default=DEFAULT_ZOOM_GAME,
                   help="game of panel (c); falls back to the largest selected game")
    p.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES)
    p.add_argument("--max-games", type=int, default=10)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import LabelEncoder

    latents = load_dump(Path(args.latents), dataset="retro", max_files=args.max_files)
    keep = set(RETRO_ACTIONS)
    rows = [i for i, a in enumerate(latents.actions) if a in keep]
    latents = type(latents)(Z=latents.Z[rows], actions=[latents.actions[i] for i in rows],
                            games=[latents.games[i] for i in rows], source=latents.source,
                            files=latents.files)
    latents = subsample(latents, args.max_samples, args.seed)
    latents = limit_games(latents, args.max_games, args.seed)
    print(f"[fig3] {latents.summary()}", flush=True)

    by_game = latents.by_game()
    zoom = args.zoom_game
    if zoom not in by_game:
        zoom = max(by_game, key=lambda g: len(by_game[g]))
        print(f"[fig3] {args.zoom_game} not in the selection; panel (c) shows {zoom}")
    idx = by_game[zoom]
    actions = action_labels(latents)
    games = list(latents.games)
    actions_zoom = [actions[i] for i in idx]

    coords = run_umap(latents.Z, seed=args.seed)
    coords_zoom = run_umap(latents.Z[idx], n_neighbors=max(2, min(15, len(idx) - 1)),
                           seed=args.seed)

    def palette(values):
        enc = LabelEncoder()
        coded = enc.fit_transform([str(v) for v in values])
        classes = list(enc.classes_)
        cmap = plt.colormaps["tab20" if len(classes) <= PALETTE_SWITCH
                             else "gist_rainbow"].resampled(len(classes))
        return coded, classes, cmap

    act_codes, act_classes, act_cmap = palette(actions)
    game_codes, game_classes, game_cmap = palette(games)
    zoom_codes, zoom_classes, zoom_cmap = palette(actions_zoom)

    plt.rcParams.update({"font.size": 7})
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.95))

    def panel(ax, xy, codes, cmap, n_classes, size, title):
        ax.scatter(xy[:, 0], xy[:, 1], c=codes, cmap=cmap, vmin=0, vmax=max(n_classes - 1, 1),
                   alpha=0.8, s=size, linewidths=0)
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.margins(0.07)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

    n_games = len(game_classes)
    panel(axes[0], coords, game_codes, game_cmap, n_games, 5, f"(a) {n_games} games, by game")
    panel(axes[1], coords, act_codes, act_cmap, len(act_classes), 5,
          f"(b) {n_games} games, by action")
    panel(axes[2], coords_zoom, zoom_codes, zoom_cmap, len(zoom_classes), 26,
          "(c) one game alone, by action")

    def handle(cmap, i, n, label, size):
        return plt.Line2D([0], [0], marker="o", color="w", markersize=size,
                          markerfacecolor=cmap(i / max(n - 1, 1)), label=label)

    axes[2].legend(handles=[handle(act_cmap, i, len(act_classes), c, 4.5)
                            for i, c in enumerate(act_classes)],
                   loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                   fontsize=6.5, handletextpad=0.2, borderpad=0.15, labelspacing=0.35)
    fig.tight_layout(pad=0.4, w_pad=1.4)
    # Added after tight_layout, so the key takes width from the margin rather
    # than from the panels.
    numbers = _game_numbers()
    axes[0].legend(handles=[handle(game_cmap, i, n_games, _game_label(c, numbers), 4.0)
                            for i, c in enumerate(game_classes)],
                   loc="upper right", bbox_to_anchor=(-0.015, 1.0), frameon=False,
                   fontsize=6, handletextpad=0.2, borderpad=0.15, labelspacing=0.45)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400, bbox_inches="tight")
    print(f"[fig3] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
