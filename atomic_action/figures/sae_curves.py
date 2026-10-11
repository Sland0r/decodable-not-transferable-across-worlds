"""Figures 2 and 5-7: SAE statistics as a function of the top-k sparsity level.

Three families, all plotted against ``k``:

* **probe accuracy** (Figures 5-7, ``fig:adaworld_accuracy``,
  ``fig:olafworld_accuracy``, ``fig:videoflextok_accuracy``) — game and action,
  linear and MLP;
* **Pearson correlation** — mean over the top-10 features and max (plotted per
  encoder; the paper reports these numbers in Table 11, ``tab:sae_corr_fisher``,
  and does not show the plot);
* **Fisher score** — the same two statistics (Figure 2, ``fig:fisher_lams``, for
  the two LAMs; Table 11 for the numbers).

All three families carry horizontal reference lines for the raw, non-SAE latents,
which is what makes them readable as an answer to "did the sparse basis find
anything the original basis hid?". On the two LAMs the game curves rise above
their raw lines as ``k`` grows; the action curves stay close to theirs.

The reference matters most on VideoFlexTok, where it decides the sign of the
result: against the 192-d latent the SAE actually encodes, linear action
accuracy meets and from ``k=8`` exceeds raw, and only against the 8x wider
1536-d latent does it look like a loss. Read the raw line, not the curve's
height.

Input is the JSON written by ``python -m atomic_action.analysis.sae``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DPI = 150
FIGSIZE = (8.0, 5.0)

#: ``(label suffix, JSON key)`` per statistic family.
CORRELATION_SERIES = (("mean |corr| SAE (top 10)", "corr_mean_top"), ("max |corr| SAE", "corr_max"))
FISHER_SERIES = (("mean Fisher SAE (top 10)", "fisher_mean_top"), ("max Fisher SAE", "fisher_max"))

LABEL_STYLE = {
    "game": {"colour": "tab:blue", "marker": "o", "linestyle": "-"},
    "action": {"colour": "tab:red", "marker": "s", "linestyle": "--"},
}


def _load(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(
            f"ERROR: {path} not found. Produce it first with:\n"
            f"    python -m atomic_action.analysis.sae --latents <dump> --out {path}"
        )
    return json.loads(path.read_text())


def _positions(ks: Sequence[int]) -> np.ndarray:
    """Evenly spaced x positions.

    ``k`` doubles at each step, so plotting against the raw value crushes the
    small-``k`` end where the interesting behaviour is. The published figures use
    categorical spacing with the real values as tick labels.
    """
    return np.arange(len(ks), dtype=float)


def plot_probe_accuracy(results: dict, out_path: Path, dump_name: str, dpi: int = DPI) -> Path:
    """Figures 5-7: game and action probe accuracy vs ``k``."""
    sweep = results["sweep"]
    ks = [entry["k"] for entry in sweep]
    x = _positions(ks)

    raw = results.get("raw", {})

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for label in ("game", "action"):
        style = LABEL_STYLE[label]
        for probe, dashed in (("linear", False), ("mlp", True)):
            values = [entry[label].get(probe, float("nan")) for entry in sweep]
            ax.plot(
                x, values,
                label=f"{label.capitalize()} – {probe.upper() if probe == 'mlp' else 'Linear'}",
                marker=style["marker"],
                linestyle=":" if dashed and label == "game" else style["linestyle"],
                color=style["colour"],
                alpha=1.0 if probe == "linear" else 0.65,
            )
            # The raw-latent reference is the whole point of the action panel: the
            # question is not how high the SAE curve sits but whether it sits above
            # or below the representation the SAE was trained on.
            baseline = raw.get(label, {}).get(probe)
            if baseline is not None and baseline == baseline:
                ax.axhline(
                    baseline,
                    color=style["colour"],
                    linestyle="-." if probe == "linear" else ":",
                    linewidth=1.0,
                    alpha=0.55 if probe == "linear" else 0.4,
                    label=f"{label.capitalize()} – {'Linear' if probe == 'linear' else 'MLP'} RAW",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("K (top-k features)")
    # `torch_probe` fits for a fixed number of epochs and scores once, at the end,
    # on a held-out test split.
    ax.set_ylabel("Held-out accuracy (final epoch)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Probe accuracy vs K\n{dump_name}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _plot_vs_raw(
    results: dict,
    series: Sequence[tuple],
    ylabel: str,
    title: str,
    out_path: Path,
    dpi: int = DPI,
) -> Path:
    """Shared body for the correlation and Fisher figures."""
    sweep = results["sweep"]
    raw = results.get("raw", {})
    ks = [entry["k"] for entry in sweep]
    x = _positions(ks)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    statistic_linestyles = ("-", "--", ":")
    for label in ("game", "action"):
        style = LABEL_STYLE[label]
        for i, (suffix, key) in enumerate(series):
            ax.plot(
                x, [entry[label].get(key, float("nan")) for entry in sweep],
                label=f"{label.capitalize()} - {suffix}",
                marker=style["marker"],
                linestyle=statistic_linestyles[i],
                color=style["colour"],
                alpha=1.0 if i == 0 else 0.75 if i == 1 else 0.55,
            )
            baseline = raw.get(label, {}).get(key)
            if baseline is not None and baseline == baseline:
                ax.axhline(
                    baseline,
                    color=style["colour"],
                    linestyle=("-.", (0, (5, 2)), (0, (1, 2)))[i],
                    linewidth=1.0,
                    alpha=0.7,
                    label=f"{label.capitalize()} - {suffix.replace('SAE', 'RAW')}",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("K (top-k features)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_correlation(results: dict, out_path: Path, dump_name: str, dpi: int = DPI) -> Path:
    """SAE vs raw Pearson correlation with class indicators (numbers in Table 11)."""
    return _plot_vs_raw(
        results, CORRELATION_SERIES, "|corr|",
        f"SAE vs RAW correlations vs K\n{dump_name}", out_path, dpi,
    )


def plot_fisher(results: dict, out_path: Path, dump_name: str, dpi: int = DPI) -> Path:
    """SAE vs raw per-feature Fisher scores, one encoder (numbers in Table 11)."""
    return _plot_vs_raw(
        results, FISHER_SERIES, "Fisher",
        f"SAE vs RAW Fisher vs K\n{dump_name}", out_path, dpi,
    )


def plot_fisher_pair(
    panels: Sequence[tuple],
    out_path: Path,
    dpi: int = DPI,
) -> Path:
    """Figure 2: the two LAM Fisher panels side by side.

    ``panels`` is ``(display name, results dict)`` per panel. This is the same
    data as :func:`plot_fisher`, laid out for a two-column figure that lands at
    roughly half text width per panel: one shared legend instead of two, no
    per-panel title block, and type sized so it survives the reduction.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(9.6, 3.5), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, (name, results) in zip(axes, panels):
        sweep = results["sweep"]
        raw = results.get("raw", {})
        ks = [entry["k"] for entry in sweep]
        x = _positions(ks)
        for label in ("game", "action"):
            style = LABEL_STYLE[label]
            for i, (suffix, key) in enumerate(FISHER_SERIES):
                ax.plot(
                    x, [entry[label].get(key, float("nan")) for entry in sweep],
                    label=f"{label} {suffix.split(' SAE')[0]}, SAE",
                    marker=style["marker"], markersize=4,
                    linestyle=style["linestyle"] if i == 0 else "--",
                    color=style["colour"], alpha=1.0 if i == 0 else 0.6,
                )
                baseline = raw.get(label, {}).get(key)
                if baseline is not None and baseline == baseline:
                    ax.axhline(
                        baseline, color=style["colour"],
                        linestyle="-." if i == 0 else ":",
                        linewidth=1.0, alpha=0.7,
                        label=f"{label} {suffix.split(' SAE')[0]}, raw",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in ks], fontsize=10)
        ax.set_xlabel("$k$ (top-$k$ features)", fontsize=11)
        ax.set_title(name, fontsize=12)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0.0)

    axes[0].set_ylabel("Fisher discriminant", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=(0, 0.12, 1, 1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_all(results: dict, out_dir: Path, dump_name: str, dpi: int = DPI) -> List[Path]:
    return [
        plot_probe_accuracy(results, out_dir / f"sae_probe_accuracy_{dump_name}.png", dump_name, dpi),
        plot_correlation(results, out_dir / f"sae_correlation_{dump_name}.png", dump_name, dpi),
        plot_fisher(results, out_dir / f"sae_fisher_{dump_name}.png", dump_name, dpi),
    ]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.figures.sae_curves",
        description="Figures 2, 5-7: SAE probe accuracy, correlation and Fisher vs top-k.",
    )
    p.add_argument("--results-json",
                   help="output of `python -m atomic_action.analysis.sae`")
    p.add_argument("--out", default=None, metavar="DIR", help="output directory")
    p.add_argument("--name", default=None,
                   help="dump name used in figure titles (default: from the JSON stem)")
    p.add_argument("--fisher-pair", nargs="+", metavar="NAME=JSON", default=None,
                   help="render the two-panel Fisher figure (Figure 2) from these "
                        "results files instead of the per-encoder set, e.g. "
                        "--fisher-pair AdaWorld=<dir>/adaworld.json "
                        "Olaf-World=<dir>/olafworld.json")
    p.add_argument("--pair-out", default="sae_fisher_lams.png",
                   help="filename for --fisher-pair, written under --out")
    p.add_argument("--raw-ref", nargs="+", metavar="NAME=JSON", default=None,
                   help="take the raw-latent reference lines of --fisher-pair from "
                        "the `raw` block of these SAE results files instead of the "
                        "sweeps' own, one per panel NAME. The paper's Figure 2 draws "
                        "the sweeps on fixed-spacing latents and the references on "
                        "per-action latents (`atomic-action sae --latent-key "
                        "per_action --k` writes the raw block only); the sweep "
                        "curves themselves are never touched.")
    p.add_argument("--dpi", type=int, default=DPI)
    return p


def main(argv=None) -> int:
    from ..config import load_paths

    args = build_parser().parse_args(argv)

    if args.fisher_pair:
        out_dir = Path(args.out) if args.out else load_paths().figures_root
        panels = []
        for spec in args.fisher_pair:
            name, _, json_path = spec.partition("=")
            if not json_path:
                raise SystemExit(f"ERROR: --fisher-pair wants NAME=JSON, got {spec!r}")
            panels.append((name, _load(Path(json_path))))
        if args.raw_ref:
            refs = {}
            for spec in args.raw_ref:
                name, _, json_path = spec.partition("=")
                if not json_path:
                    raise SystemExit(f"ERROR: --raw-ref wants NAME=JSON, got {spec!r}")
                refs[name] = _load(Path(json_path))["raw"]
            for name, results in panels:
                if name not in refs:
                    raise SystemExit(f"ERROR: --raw-ref has no entry for panel {name!r}")
                # Replaced wholesale, not merged, so all four reference lines of
                # a panel come from one source.
                results["raw"] = {lab: dict(refs[name][lab]) for lab in ("game", "action")}
        written = plot_fisher_pair(panels, out_dir / args.pair_out, args.dpi)
        print(f"[sae-fig] wrote {written}")
        return 0

    if not args.results_json:
        raise SystemExit("ERROR: --results-json is required unless --fisher-pair is given")
    path = Path(args.results_json)
    results = _load(path)
    name = args.name or path.stem
    out_dir = Path(args.out) if args.out else load_paths().figures_root

    for written in render_all(results, out_dir, name, args.dpi):
        print(f"[sae-fig] wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
