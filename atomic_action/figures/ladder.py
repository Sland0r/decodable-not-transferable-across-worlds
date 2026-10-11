"""Figure 1: action accuracy along the Q1/Q2/Q3 ladder, for the three encoders.

Every bar is read from a probe result under ``--results``; nothing is
recomputed. A missing file is an error rather than a gap in the plot.

``Q1``
    the null-transition linear probe (grey) against the real latent's linear
    probe (colour); the real bar is the *within* cell of Q3.
``Q2`` / ``Q3``
    one fitted probe per encoder and depth (linear, MLP-2), scored on the held-
    back 20% of its 154 training games (Q2) and on the 39 held-out games (Q3).
    The two payloads must report the same ``n_train``, i.e. one fit.

The grey band spans the majority baselines of the random-split and held-out
test sets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ENCODERS = (
    ("adaworld", "AdaWorld", "#4C72B0"),
    ("olafworld", "Olaf-World", "#DD8452"),
    ("videoflextok", "VideoFlexTok", "#55A868"),
)

#: Result-file stem of each encoder's random-split and null runs.
MAIN_NAME = {"videoflextok": "retro_videoflextok_d1536"}
NULL_NAME = {"videoflextok": "retro_videoflextok_null"}

STYLE = {
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
}


def _load(results: Path, rel: str) -> dict:
    path = results / rel
    if not path.exists():
        raise SystemExit(f"ERROR: missing result file {path}; run `atomic-action reproduce fig-1`")
    return json.loads(path.read_text())


def within_cross(results: Path, depths: Sequence[int] = (0, 2)) -> Dict[str, Dict[int, Tuple[float, float]]]:
    """``{model: {depth: (within %, cross %)}}`` from one fit per cell."""
    out: Dict[str, Dict[int, Tuple[float, float]]] = {}
    for model, _, _ in ENCODERS:
        out[model] = {}
        for h in depths:
            w = _load(results, f"probes/retro_{model}_h{h}_gamesubset.json")
            c = _load(results, f"probes/retro_{model}_h{h}_heldout_matched.json")
            if w["n_train"] != c["n_train"]:
                raise SystemExit(
                    f"ERROR: {model} h{h}: n_train differs ({w['n_train']} vs {c['n_train']}); "
                    "the within and cross cells must be one fitted probe"
                )
            out[model][h] = (100 * w["accuracy"], 100 * c["accuracy"])
    return out


def baseline_band(results: Path) -> Tuple[float, float]:
    """Min and max majority baseline over the random-split and held-out test sets."""
    values = []
    for model, _, _ in ENCODERS:
        main = MAIN_NAME.get(model, f"retro_{model}")
        values.append(100 * _load(results, f"probes/{main}_h0.json")["baseline"])
        values.append(100 * _load(results, f"probes/retro_{model}_h0_heldout_matched.json")["baseline"])
    return min(values), max(values)


def plot_ladder(results: Path, out: Path) -> Path:
    plt.rcParams.update(STYLE)
    wc = within_cross(results)
    base_lo, base_hi = baseline_band(results)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True,
                             gridspec_kw=dict(wspace=0.14))
    x = np.arange(len(ENCODERS))
    width = 0.34
    colours = [c for _, _, c in ENCODERS]
    bars = []

    ax = axes[0]
    null = [100 * _load(results, f"probes/{NULL_NAME.get(m, f'retro_{m}_null')}_h0.json")["accuracy"]
            for m, _, _ in ENCODERS]
    real = [wc[m][0][0] for m, _, _ in ENCODERS]
    bars += [(ax, ax.bar(x - width / 2, null, width, color="0.78")),
             (ax, ax.bar(x + width / 2, real, width, color=colours))]
    ax.set_title("Q1 Action Presence", loc="left", pad=5, fontsize=8.5)

    for ax, col, title in ((axes[1], 0, "Q2 Seen Environments"),
                           (axes[2], 1, "Q3 Unseen Environments")):
        lin = [wc[m][0][col] for m, _, _ in ENCODERS]
        mlp = [wc[m][2][col] for m, _, _ in ENCODERS]
        bars += [(ax, ax.bar(x - width / 2, lin, width, alpha=0.45, color=colours)),
                 (ax, ax.bar(x + width / 2, mlp, width, color=colours))]
        ax.set_title(title, loc="left", pad=5, fontsize=8.5)

    for ax in axes:
        ax.axhspan(base_lo, base_hi, color="0.88", zorder=0)
        ax.set_xticks(x, [p for _, p, _ in ENCODERS], rotation=18, ha="right")
        ax.set_ylim(0, 95)
    # Label the bar containers only; ax.patches would include the baseline band.
    for ax, container in bars:
        ax.bar_label(container, fmt="%.0f", padding=1.5, fontsize=6.5, color="0.25")
    axes[0].set_ylabel("Retro action accuracy (%)")
    axes[2].annotate("majority baseline", xy=(2.48, base_hi + 1.5),
                     fontsize=6.5, color="0.35", ha="right", va="bottom")

    grey = plt.Rectangle((0, 0), 1, 1, color="0.78")
    dark = plt.Rectangle((0, 0), 1, 1, color="0.35")
    pale = plt.Rectangle((0, 0), 1, 1, color="0.35", alpha=0.45)
    axes[0].legend([grey, dark], ["null transition", "real latent"], loc="upper left",
                   frameon=False, borderpad=0.2, labelspacing=0.25)
    for ax in axes[1:]:
        ax.legend([pale, dark], ["linear", "MLP-2"], loc="upper left",
                  frameon=False, borderpad=0.2, labelspacing=0.25)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m atomic_action.figures.ladder",
                                description="Figure 1: the Q1/Q2/Q3 accuracy ladder.")
    p.add_argument("--results", required=True, help="results root")
    p.add_argument("--out", required=True, help="output PNG (a PDF is written beside it)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"[fig1] wrote {plot_ladder(Path(args.results), Path(args.out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
