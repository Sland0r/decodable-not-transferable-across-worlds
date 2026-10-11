"""Entanglement test: does action or game identity move the latent more?

Produces the entanglement block of **Table 20** (``tab:fisher``), the ratio
column of Table 4 (``tab:pergame_cross``) and the token-prefix sweep of Table 17
(``tab:vft_entangle``). The test compares two average pairwise L2 distances:

1. *same action, different game* — hold the action fixed, vary the environment.
2. *different action, same game* — hold the environment fixed, vary the action.

If latent actions were context-invariant action primitives, (1) would be small
and (2) large, giving a ratio well below 1. A ratio above 1 means swapping the
game moves the representation further than swapping the action, i.e. the space
is organised by visual context.

The estimator averages over *pairs of groups* rather than over raw sample pairs.
That keeps a handful of very large games from dominating the mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence

import numpy as np

#: Cap on samples drawn per group before computing the pairwise distance block.
#: The full cross product is O(n1*n2); 1000 keeps a single pair under a second
#: while leaving the mean distance estimate stable to ~1e-3.
DEFAULT_SAMPLES_PER_GROUP = 1000


@dataclass
class EntanglementResult:
    """One row-triple of Table 20 for a single model/dataset combination."""

    same_action_diff_game: float
    diff_action_same_game: float
    ratio: float
    n_pairs_same_action: int
    n_pairs_diff_action: int
    source: str = ""

    def to_dict(self) -> dict:
        return {
            "same_action_diff_game": self.same_action_diff_game,
            "diff_action_same_game": self.diff_action_same_game,
            "ratio": self.ratio,
            "n_pairs_same_action": self.n_pairs_same_action,
            "n_pairs_diff_action": self.n_pairs_diff_action,
            "source": self.source,
        }


def _mean_pairwise_distance(
    A: np.ndarray, B: np.ndarray, rng: np.random.Generator, cap: int
) -> float:
    """Mean L2 distance between every row of ``A`` and every row of ``B``."""
    if A.shape[0] > cap:
        A = A[rng.choice(A.shape[0], cap, replace=False)]
    if B.shape[0] > cap:
        B = B[rng.choice(B.shape[0], cap, replace=False)]

    # (n1, 1, d) - (1, n2, d) would materialise n1*n2*d floats; the expanded
    # square form costs n1*n2 instead, which matters at cap=1000.
    sq_a = (A**2).sum(axis=1)[:, None]
    sq_b = (B**2).sum(axis=1)[None, :]
    sq = np.maximum(sq_a + sq_b - 2.0 * (A @ B.T), 0.0)
    return float(np.sqrt(sq).mean())


def _group(
    Z: np.ndarray, actions: Sequence[int], games: Sequence[int]
) -> Dict[int, Dict[int, np.ndarray]]:
    """Index ``Z`` as ``game -> action -> submatrix``."""
    buckets: Dict[int, Dict[int, List[int]]] = {}
    for i, (a, g) in enumerate(zip(actions, games)):
        if a < 0:
            continue
        buckets.setdefault(int(g), {}).setdefault(int(a), []).append(i)
    return {
        g: {a: Z[np.asarray(idx, dtype=np.int64)] for a, idx in per_action.items()}
        for g, per_action in buckets.items()
    }


def entanglement_test(
    Z: np.ndarray,
    actions: Sequence[int],
    games: Sequence[int],
    samples_per_group: int = DEFAULT_SAMPLES_PER_GROUP,
    seed: int = 42,
    min_group_size: int = 2,
    source: str = "",
) -> EntanglementResult:
    """Compute the two average distances and their ratio (Table 20).

    Parameters
    ----------
    Z:
        ``(N, D)`` latent matrix.
    actions, games:
        Length-``N`` integer labels. Rows with a negative action label (outside
        the taxonomy) are ignored.
    samples_per_group:
        Per-group subsample cap; see :data:`DEFAULT_SAMPLES_PER_GROUP`.
    min_group_size:
        Groups smaller than this are skipped, since a 1-sample "distribution"
        contributes a distance dominated by that single draw.
    """
    Z = np.asarray(Z, dtype=np.float64)
    rng = np.random.default_rng(seed)
    grouped = _group(Z, actions, games)

    # --- 1. same action, different game --------------------------------------
    by_action: Dict[int, Dict[int, np.ndarray]] = {}
    for g, per_action in grouped.items():
        for a, block in per_action.items():
            if block.shape[0] >= min_group_size:
                by_action.setdefault(a, {})[g] = block

    same_action_dists: List[float] = []
    for a, per_game in by_action.items():
        for g1, g2 in combinations(sorted(per_game), 2):
            same_action_dists.append(
                _mean_pairwise_distance(per_game[g1], per_game[g2], rng, samples_per_group)
            )

    # --- 2. different action, same game --------------------------------------
    diff_action_dists: List[float] = []
    for g, per_action in grouped.items():
        usable = {a: b for a, b in per_action.items() if b.shape[0] >= min_group_size}
        for a1, a2 in combinations(sorted(usable), 2):
            diff_action_dists.append(
                _mean_pairwise_distance(usable[a1], usable[a2], rng, samples_per_group)
            )

    mean_same = float(np.mean(same_action_dists)) if same_action_dists else float("nan")
    mean_diff = float(np.mean(diff_action_dists)) if diff_action_dists else float("nan")
    ratio = mean_same / mean_diff if mean_diff not in (0.0, float("nan")) else float("nan")

    return EntanglementResult(
        same_action_diff_game=mean_same,
        diff_action_same_game=mean_diff,
        ratio=ratio,
        n_pairs_same_action=len(same_action_dists),
        n_pairs_diff_action=len(diff_action_dists),
        source=source,
    )


def entanglement_from_multilabel(
    Z: np.ndarray,
    multi_hot: np.ndarray,
    games: Sequence[int],
    samples_per_group: int = DEFAULT_SAMPLES_PER_GROUP,
    seed: int = 42,
    source: str = "",
) -> EntanglementResult:
    """P2P variant of :func:`entanglement_test`.

    P2P frames can hold several keys at once, which makes "the action" of a row
    ambiguous. Only rows with exactly one key held take part, so that a group
    really does correspond to a single action.
    """
    multi_hot = np.asarray(multi_hot)
    single = multi_hot.sum(axis=1) == 1
    if not single.any():
        raise ValueError("no single-key rows available for the P2P entanglement test")

    actions = multi_hot[single].argmax(axis=1)
    games_arr = np.asarray(games)[single]
    return entanglement_test(
        Z[single],
        actions=actions,
        games=games_arr,
        samples_per_group=samples_per_group,
        seed=seed,
        source=source,
    )
