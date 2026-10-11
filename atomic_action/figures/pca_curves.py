"""Figure 8: cumulative PCA explained variance across latent representations.

Four curves in the paper (``fig:pca``), one per representation: AdaWorld
(32-d), Olaf-World (32-d), VideoFlexTok at full width, and VideoFlexTok
truncated to 32x6 = 192 dims. Each carries 80% and 95% reference lines.

The figure is the visual form of the component counts of Table 1
(``tab:present``) and the curves of Table 19 (``tab:pca``): AdaWorld saturates
within a handful of components (4 of 32 carry 99% of the variance on Retro), so
its nominal 32-dimensional action space is effectively about 4-dimensional,
while VideoFlexTok keeps climbing and actually uses its capacity.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..analysis.structure import cumulative_explained_variance  # noqa: E402
from . import add_latent_arguments, latents_from_args, load_dump  # noqa: E402

#: Reference levels drawn on every panel, as ``(percentage, colour)``.
REFERENCE_LINES: Sequence[Tuple[float, str]] = ((80.0, "red"), (95.0, "orange"))

FIGSIZE = (8.0, 4.0)
DPI = 150


def curve(Z: np.ndarray) -> np.ndarray:
    """Cumulative explained variance in percent, one entry per component."""
    return cumulative_explained_variance(Z).cumulative_variance * 100.0


def plot_curves(
    entries: Sequence[Tuple[str, np.ndarray]],
    out_path: Path,
    title: Optional[str] = None,
    figsize: Sequence[float] = FIGSIZE,
    dpi: int = DPI,
) -> Path:
    """Draw one panel holding every ``(label, cumulative_percent)`` in ``entries``."""
    fig, ax = plt.subplots(figsize=tuple(figsize))
    for label, explained in entries:
        ax.plot(
            range(1, len(explained) + 1),
            explained,
            marker="o",
            markersize=8,
            linewidth=2.5,
            label=label,
        )
    for level, colour in REFERENCE_LINES:
        ax.axhline(level, color=colour, linestyle="--", label=f"{level:.0f}%")

    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Cumulative explained variance (%)")
    if title:
        ax.set_title(title)
    ax.legend()
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_grid(
    panels: Sequence[Tuple[str, np.ndarray]],
    out_path: Path,
    ncols: int = 2,
    dpi: int = DPI,
) -> Path:
    """Draw one panel per entry in a grid, as the paper presents Figure 8."""
    n = len(panels)
    ncols = min(ncols, max(n, 1))
    nrows = int(np.ceil(n / ncols)) if n else 1

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(FIGSIZE[0] * ncols, FIGSIZE[1] * nrows), squeeze=False
    )
    for idx, (label, explained) in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        ax.plot(range(1, len(explained) + 1), explained, marker="o",
                markersize=5, linewidth=2.0, label=label)
        for level, colour in REFERENCE_LINES:
            ax.axhline(level, color=colour, linestyle="--", label=f"{level:.0f}%")
        ax.set_xlabel("Number of PCA components")
        ax.set_ylabel("Cumulative explained variance (%)")
        ax.legend(fontsize=8)

    # Blank out any unused cell so an odd panel count still reads cleanly.
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.figures.pca_curves",
        description="Figure 8: cumulative PCA explained-variance curves.",
    )
    p.add_argument("--out", default=None, metavar="PATH",
                   help="output PNG (default: <figures_root>/fig13_pca_variance*.png)")
    p.add_argument("--label", default=None,
                   help="legend label for the single-panel mode (default: dump name)")
    p.add_argument("--combined", action="store_true",
                   help="draw one panel per --dump in a grid, as in the paper")
    p.add_argument("--dumps", nargs="*", default=None,
                   help="dump names for --combined (default: the four the paper uses)")
    p.add_argument("--dpi", type=int, default=DPI)
    add_latent_arguments(p)
    return p


#: The four panels of Figure 8, as ``(dump name, truncation, label)``.
PAPER_PANELS: Sequence[Tuple[str, Optional[int], str]] = (
    ("retro_adaworld", None, "AdaWorld"),
    ("retro_olafworld", None, "Olaf-World"),
    ("retro_videoflextok", None, "VideoFlexTok (256x6)"),
    ("retro_videoflextok", 192, "VideoFlexTok (32x6)"),
)


def main(argv=None) -> int:
    from ..config import paths_from_args

    args = build_parser().parse_args(argv)
    paths = paths_from_args(args)

    if args.combined:
        panels: List[Tuple[str, np.ndarray]] = []
        wanted = args.dumps or [name for name, _, _ in PAPER_PANELS]
        specs = [p for p in PAPER_PANELS if p[0] in wanted] if not args.dumps else [
            (d, args.max_features, d) for d in args.dumps
        ]
        for dump, trunc, label in specs:
            from . import DUMPS

            attr, dataset = DUMPS[dump]
            root = Path(getattr(paths, attr))
            if not root.exists():
                print(f"[fig13] skipping {label}: {root} not found")
                continue
            latents = load_dump(
                root, dataset=dataset, latent_key=args.latent_key,
                head=args.head, max_files=args.max_files, max_features=trunc,
            )
            panels.append((label, curve(latents.Z)))
        if not panels:
            raise SystemExit("ERROR: no latent dumps were found; run stage 2 first.")
        out = Path(args.out) if args.out else paths.figures_root / "fig13_pca_variance.png"
        print(f"[fig13] wrote {plot_grid(panels, out, dpi=args.dpi)}")
        return 0

    latents, name = latents_from_args(args, paths)
    label = args.label or name
    out = Path(args.out) if args.out else paths.figures_root / f"fig13_pca_variance_{name}.png"
    print(f"[fig13] {latents.summary()}")
    print(f"[fig13] wrote {plot_curves([(label, curve(latents.Z))], out, dpi=args.dpi)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
