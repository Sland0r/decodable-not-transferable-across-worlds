"""Latent-space structure: PCA, Fisher discriminant, action centroids.

Produces the numbers behind (camera-ready numbering):

* **Tables 1, 16, 19** (``tab:present``, ``tab:vft_structure``, ``tab:pca``) —
  cumulative explained variance from PCA (PC1..PC1-4) and the number of
  components reaching 80/95/99% of the variance.
* **Tables 1, 16, 20** (``tab:fisher``) — the best per-dimension Fisher score.
* **Table 1** — min and max pairwise L2 distance between the action centroids.
* **Figure 8** (``fig:pca``) — the full cumulative-variance curve (this module
  emits the curve; :mod:`atomic_action.figures.pca_curves` draws it).

The Fisher ratio is computed per raw latent dimension as

.. math:: F_d = \\sigma^2_{\\text{between},d} / \\sigma^2_{\\text{within},d}

with both terms normalised by the total sample count, so :math:`F \\gg 1` means
a dimension separates action classes well relative to within-class noise. The
paper's headline is that no dimension of any encoder reaches 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.decomposition import PCA

#: Prefix sizes reported as the PC1..PC1-4 columns of Table 19.
TABLE1_PREFIXES: Sequence[int] = (1, 2, 3, 4)

#: A dimension whose Fisher ratio clears this threshold has between-class and
#: within-class variance of comparable magnitude. The paper uses it as the bar
#: that "an actually action-selective dimension" would have to pass.
FISHER_THRESHOLD = 1.0


@dataclass
class StructureResult:
    """Everything Tables 1, 19 and 20 need from a single latent set."""

    n_samples: int
    n_dims: int
    explained_variance_ratio: np.ndarray
    cumulative_variance: np.ndarray
    cumulative_at_prefix: Dict[int, float]
    components_for_80: int
    components_for_95: int
    components_for_99: int
    fisher_per_dim: Optional[np.ndarray] = None
    fisher_best_dim: Optional[int] = None
    fisher_best_score: Optional[float] = None
    centroid_distances: Optional[np.ndarray] = None
    centroid_labels: Optional[List[str]] = None
    source: str = ""
    extra: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-serialisable view, used by the results writer."""

        def arr(x):
            return None if x is None else np.asarray(x).tolist()

        return {
            "n_samples": self.n_samples,
            "n_dims": self.n_dims,
            "explained_variance_ratio": arr(self.explained_variance_ratio),
            "cumulative_variance": arr(self.cumulative_variance),
            "cumulative_at_prefix": {str(k): v for k, v in self.cumulative_at_prefix.items()},
            "components_for_80": self.components_for_80,
            "components_for_95": self.components_for_95,
            "components_for_99": self.components_for_99,
            "fisher_per_dim": arr(self.fisher_per_dim),
            "fisher_best_dim": self.fisher_best_dim,
            "fisher_best_score": self.fisher_best_score,
            "centroid_distances": arr(self.centroid_distances),
            "centroid_labels": self.centroid_labels,
            "source": self.source,
            **{k: v for k, v in self.extra.items()},
        }


def _components_for(cumulative: np.ndarray, target: float) -> int:
    """Smallest number of components reaching ``target`` fraction of variance."""
    hits = np.nonzero(cumulative >= target)[0]
    return int(hits[0]) + 1 if hits.size else int(cumulative.size)


def cumulative_explained_variance(Z: np.ndarray) -> StructureResult:
    """PCA on ``Z`` returning the cumulative-variance curve (Table 19, Figure 8).

    ``Z`` is used unstandardised and only mean-centred: the question is how many
    directions the encoder actually uses, and rescaling dimensions would destroy
    exactly that signal.
    """
    Z = np.asarray(Z, dtype=np.float64)
    n, d = Z.shape
    if n < 2:
        raise ValueError(f"need at least 2 samples for PCA, got {n}")

    pca = PCA(n_components=min(n, d))
    pca.fit(Z)
    ratio = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratio)

    prefix = {
        k: float(cumulative[k - 1] * 100.0)
        for k in TABLE1_PREFIXES
        if k <= cumulative.size
    }

    return StructureResult(
        n_samples=int(n),
        n_dims=int(d),
        explained_variance_ratio=ratio,
        cumulative_variance=cumulative,
        cumulative_at_prefix=prefix,
        components_for_80=_components_for(cumulative, 0.80),
        components_for_95=_components_for(cumulative, 0.95),
        components_for_99=_components_for(cumulative, 0.99),
    )


def fisher_ratios(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-dimension Fisher discriminant ratio for action classes.

    Both variances are divided by the total number of samples, so the ratio is
    invariant to dataset size and comparable across the two datasets.
    """
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y)
    n_total, d = Z.shape
    if n_total == 0:
        raise ValueError("empty latent matrix")

    global_mean = Z.mean(axis=0)
    between = np.zeros(d)
    within = np.zeros(d)

    for cls in np.unique(y):
        if cls < 0:
            continue
        Zc = Z[y == cls]
        if Zc.shape[0] == 0:
            continue
        mu = Zc.mean(axis=0)
        between += Zc.shape[0] * (mu - global_mean) ** 2
        within += ((Zc - mu) ** 2).sum(axis=0)

    between /= n_total
    within /= n_total
    return between / (within + 1e-10)


def action_centroid_distances(
    Z: np.ndarray, y: np.ndarray, classes: Sequence[str]
) -> tuple:
    """Pairwise L2 distances between per-action mean latents.

    Returns ``(distance_matrix, present_class_names)``. Table 1 quotes the min
    and max of the off-diagonal entries; on Retro they span 0.22-0.42
    (AdaWorld) and 0.25-0.43 (Olaf-World).
    """
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y)

    present, centroids = [], []
    for i, name in enumerate(classes):
        Zc = Z[y == i]
        if Zc.shape[0] == 0:
            continue
        present.append(name)
        centroids.append(Zc.mean(axis=0))

    if len(centroids) < 2:
        return np.zeros((len(centroids), len(centroids))), present

    C = np.stack(centroids)
    diff = C[:, None, :] - C[None, :, :]
    return np.sqrt((diff**2).sum(axis=-1)), present


def analyse_structure(
    Z: np.ndarray,
    y: Optional[np.ndarray] = None,
    classes: Optional[Sequence[str]] = None,
    source: str = "",
) -> StructureResult:
    """Run the full structural analysis for one latent set.

    ``y`` and ``classes`` are optional: without labels only the PCA half
    (Table 19, Figure 8) is computed, which is how the analysis driver runs
    PCA over every row, labelled or not.
    """
    result = cumulative_explained_variance(Z)
    result.source = source

    if y is None or classes is None:
        return result

    y = np.asarray(y)
    if (y >= 0).sum() == 0:
        return result

    fisher = fisher_ratios(Z, y)
    result.fisher_per_dim = fisher
    result.fisher_best_dim = int(np.argmax(fisher))
    result.fisher_best_score = float(np.max(fisher))

    dists, present = action_centroid_distances(Z, y, classes)
    result.centroid_distances = dists
    result.centroid_labels = present

    off_diag = dists[~np.eye(dists.shape[0], dtype=bool)] if dists.size else np.array([])
    result.extra["centroid_min"] = float(off_diag.min()) if off_diag.size else None
    result.extra["centroid_max"] = float(off_diag.max()) if off_diag.size else None

    return result
