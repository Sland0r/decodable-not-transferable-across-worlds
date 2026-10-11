"""Linear and MLP probes over latent actions.

Produces:

* **Table 2** (``tab:probes``) — pooled within-environment probes. Retro:
  multiclass over 4 actions plus a game-identity probe on the *same* vectors,
  which is the paper's central comparison. P2P: multi-label over 10 keys. The
  null-transition rows of Table 1 (``tab:present``) and the held-out-game
  results of Tables 3, 4 and 6 use the same probes.
* **Table 14** (``tab:perkey``) — per-key F1 on P2P.
* **Table 12** (``tab:probe_summary``) — per-game Retro accuracy (mean and
  range) for Linear / MLP-1 / MLP-2.
* **Table 13** (``tab:p2p_summary``) — per-game P2P aggregates.

Two probe families are used, deliberately:

``torch_probe``
    ``nn.Linear`` (``hidden_layers=0``) or a 256-wide ReLU MLP, Adam at 1e-3,
    cross-entropy for Retro and BCE-with-logits for P2P. This is what every
    accuracy number in Tables 2 (Retro, and P2P MLP-2), 12 and 13 comes from.
``sklearn_multilabel_probe``
    ``MultiOutputClassifier(LogisticRegression)``. The P2P linear block of
    Table 2 and the linear columns of Table 14 report exact-match / Hamming /
    micro-F1 / macro-F1 / per-key F1 from a *convex* logistic fit, which is
    reproducible to the digit; an SGD-trained linear layer is not.

Both take an explicit ``seed`` (42 throughout); weights, shuffling and the
split are all seeded together.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    hamming_loss,
    precision_recall_fscore_support,
)
from sklearn.multioutput import MultiOutputClassifier
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_HIDDEN_DIM = 256
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1e-3
DEFAULT_TEST_RATIO = 0.2
DEFAULT_SEED = 42


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def build_probe(
    in_dim: int, out_dim: int, hidden_layers: int, hidden_dim: int = DEFAULT_HIDDEN_DIM
) -> nn.Module:
    """A linear map (``hidden_layers == 0``) or a ReLU MLP of that depth.

    ``hidden_layers`` maps directly onto the paper's probe names: 0 is the
    "Linear" row, 1 is MLP-1, 2 is MLP-2 (the deepest probe of Table 2), 3 is
    MLP-3.
    """
    if hidden_layers < 0:
        raise ValueError(f"hidden_layers must be >= 0, got {hidden_layers}")
    if hidden_layers == 0:
        return nn.Linear(in_dim, out_dim)

    layers: List[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch so a probe run is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


@dataclass
class ProbeResult:
    """Metrics from one probe fit.

    Multi-label runs fill in ``exact_match``, ``hamming``, ``per_key_f1`` and
    the micro/macro F1 fields; multiclass runs leave them ``None``.
    """

    accuracy: float
    n_train: int
    n_test: int
    n_classes: int
    mode: str
    hidden_layers: int
    exact_match: Optional[float] = None
    hamming: Optional[float] = None
    micro_f1: Optional[float] = None
    macro_f1: Optional[float] = None
    per_key_f1: Optional[List[float]] = None
    key_names: Optional[List[str]] = None
    baseline: Optional[float] = None
    label: str = ""
    extra: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "accuracy": self.accuracy,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_classes": self.n_classes,
            "mode": self.mode,
            "hidden_layers": self.hidden_layers,
            "exact_match": self.exact_match,
            "hamming": self.hamming,
            "micro_f1": self.micro_f1,
            "macro_f1": self.macro_f1,
            "per_key_f1": self.per_key_f1,
            "key_names": self.key_names,
            "baseline": self.baseline,
            **{k: v for k, v in self.extra.items()},
        }


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------


def train_test_indices(
    n: int, test_ratio: float = DEFAULT_TEST_RATIO, seed: int = DEFAULT_SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """Shuffled split indices.

    Always leaves at least one sample on each side, so single-game probes over
    tiny shards still run instead of raising deep inside the training loop.
    """
    if n < 2:
        raise ValueError(f"need at least 2 samples to split, got {n}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = min(max(1, int(round(n * test_ratio))), n - 1)
    return perm[n_test:], perm[:n_test]


def restrict_indices(
    indices: Tuple[np.ndarray, np.ndarray],
    keep: Optional[np.ndarray] = None,
    n: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Re-base a caller-supplied index pair onto the rows a probe actually kept.

    The held-out-game split (:mod:`atomic_action.analysis.splits`) is decided
    over the dump's rows, before a multiclass probe drops every row whose label
    fell outside the taxonomy. Handing those indices straight to the training
    loop would then address the wrong rows — silently, since the indices are all
    in range. They are mapped through the same ``keep`` mask instead, and the
    dropped rows fall out of whichever side they were on.

    ``keep`` of ``None`` means no rows were dropped and the pair is only
    validated. The return matches :func:`train_test_indices`: two disjoint
    ``int64`` arrays, train first.
    """
    train_idx, test_idx = (np.asarray(i, dtype=np.int64).ravel() for i in indices)
    n_rows = int(keep.shape[0]) if keep is not None else n
    if n_rows is not None:
        for name, idx in (("train", train_idx), ("test", test_idx)):
            if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n_rows):
                raise ValueError(
                    f"supplied {name} indices fall outside [0, {n_rows}); the "
                    "split was computed over a different row set than the probe "
                    "was given"
                )

    if keep is not None:
        keep = np.asarray(keep, dtype=bool)
        remap = np.full(keep.shape[0], -1, dtype=np.int64)
        remap[keep] = np.arange(int(keep.sum()), dtype=np.int64)
        train_idx = remap[train_idx]
        test_idx = remap[test_idx]
        train_idx = train_idx[train_idx >= 0]
        test_idx = test_idx[test_idx >= 0]

    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError(
            f"the supplied split leaves {train_idx.size} train and "
            f"{test_idx.size} test rows after label filtering"
        )
    return train_idx, test_idx


# --------------------------------------------------------------------------
# Torch probe
# --------------------------------------------------------------------------


def torch_probe(
    Z: np.ndarray,
    y: np.ndarray,
    hidden_layers: int = 0,
    multilabel: bool = False,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = DEFAULT_SEED,
    key_names: Optional[Sequence[str]] = None,
    device: Optional[str] = None,
    label: str = "",
    groups: Optional[np.ndarray] = None,
    indices: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> ProbeResult:
    """Fit a linear/MLP probe and report held-out metrics.

    ``y`` is ``(N,)`` integer class labels when ``multilabel`` is False, and
    ``(N, K)`` multi-hot otherwise. The test set is the reported set — there is
    no separate validation split.

    ``indices`` supplies the split from outside as a ``(train, test)`` pair over
    the rows of ``Z``; without it the probe draws a shuffled 80/20 row split.
    That is how the held-out-game splits reach here: the games are held out
    once, from the committed list in :mod:`atomic_action.analysis.splits`, and
    every probe in the run gets the identical pair. ``groups`` (the game of each
    row) is used for reporting only: with it, the result records
    ``n_test_groups`` and a per-test-game breakdown.
    """
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    Z = np.asarray(Z, dtype=np.float32)
    y = np.asarray(y)

    # Set only when rows are dropped below, so a supplied ``indices`` pair can
    # be re-based onto the surviving rows; see :func:`restrict_indices`.
    keep: Optional[np.ndarray] = None

    if multilabel:
        if y.ndim != 2:
            raise ValueError(f"multilabel probe needs 2-D targets, got shape {y.shape}")
        n_classes = int(y.shape[1])
        y_t = torch.as_tensor(y, dtype=torch.float32)
    else:
        if y.ndim != 1:
            raise ValueError(f"multiclass probe needs 1-D targets, got shape {y.shape}")
        keep = y >= 0
        Z, y = Z[keep], y[keep]
        if groups is not None:
            groups = np.asarray(groups)[keep]
        n_classes = int(y.max()) + 1 if y.size else 0
        if n_classes < 2:
            raise ValueError(
                f"multiclass probe needs >=2 classes present, found {n_classes}"
            )
        y_t = torch.as_tensor(y, dtype=torch.long)

    Z_t = torch.as_tensor(Z)
    if indices is not None:
        train_idx, test_idx = restrict_indices(indices, keep, Z_t.shape[0])
    else:
        train_idx, test_idx = train_test_indices(Z_t.shape[0], test_ratio, seed)

    train_ds = TensorDataset(Z_t[train_idx], y_t[train_idx])
    test_ds = TensorDataset(Z_t[test_idx], y_t[test_idx])
    g = torch.Generator()
    g.manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_probe(Z_t.shape[1], n_classes, hidden_layers).to(device)
    criterion = nn.BCEWithLogitsLoss() if multilabel else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            logits = model(xb.to(device)).cpu()
            preds.append((torch.sigmoid(logits) >= 0.5).int() if multilabel else logits.argmax(1))
            targets.append(yb.int() if multilabel else yb)

    P = torch.cat(preds).numpy()
    T = torch.cat(targets).numpy()

    result = ProbeResult(
        accuracy=float((P == T).mean()),
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        n_classes=n_classes,
        mode="multilabel" if multilabel else "multiclass",
        hidden_layers=hidden_layers,
        label=label,
    )

    if multilabel:
        result.exact_match = float((P == T).all(axis=1).mean())
        result.hamming = float((P != T).mean())
        _, _, micro, _ = precision_recall_fscore_support(
            T, P, average="micro", zero_division=0
        )
        _, _, macro, _ = precision_recall_fscore_support(
            T, P, average="macro", zero_division=0
        )
        result.micro_f1 = float(micro)
        result.macro_f1 = float(macro)
        _, _, per_key, _ = precision_recall_fscore_support(
            T, P, average=None, labels=list(range(n_classes)), zero_division=0
        )
        result.per_key_f1 = [float(v) for v in per_key]
        result.key_names = list(key_names) if key_names else [f"k{i}" for i in range(n_classes)]
        # "Always predict 0" is the trivial baseline for a sparse multi-hot
        # target; Table 13 quotes its Hamming loss (one minus this) as the
        # trivial reference.
        result.baseline = float((T == 0).mean())

    else:
        counts = np.bincount(T, minlength=n_classes)
        # "Always predict the commonest class": the baseline the paper quotes,
        # since Retro's classes are unbalanced and 0.25 is not what a probe has
        # to beat.
        result.baseline = float(counts.max() / counts.sum()) if counts.sum() else None

        confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
        np.add.at(confusion, (T, P), 1)
        recalls = [
            float(confusion[i, i] / confusion[i].sum())
            for i in range(n_classes)
            if confusion[i].sum()
        ]
        _, _, macro, _ = precision_recall_fscore_support(
            T, P, average="macro", labels=list(range(n_classes)), zero_division=0
        )
        result.macro_f1 = float(macro)
        # Balanced accuracy is the imbalance-free reading: 0.25 really is chance
        # for it, and a probe that has collapsed onto the majority class scores
        # 0.25 here however good its plain accuracy looks.
        result.extra["balanced_accuracy"] = float(np.mean(recalls)) if recalls else None
        result.extra["chance"] = 1.0 / n_classes if n_classes else None
        result.extra["confusion"] = confusion.tolist()
        result.extra["per_class_recall"] = {
            (key_names[i] if key_names and i < len(key_names) else f"c{i}"): (
                float(confusion[i, i] / confusion[i].sum())
                if confusion[i].sum()
                else None
            )
            for i in range(n_classes)
        }
        result.extra["n_test_groups"] = (
            int(np.unique(np.asarray(groups)[test_idx]).size) if groups is not None else None
        )

        # The per-test-game distribution behind the pooled accuracy, each game
        # with its own majority-class baseline among its test rows.
        if groups is not None:
            test_groups = np.asarray(groups)[test_idx]
            per_group: Dict[str, object] = {}
            for g in np.unique(test_groups):
                mask = test_groups == g
                t_g, p_g = T[mask], P[mask]
                counts_g = np.bincount(t_g, minlength=n_classes)
                total_g = int(counts_g.sum())
                per_group[str(g)] = {
                    "accuracy": float((p_g == t_g).mean()),
                    "n": int(mask.sum()),
                    "majority_baseline": (
                        float(counts_g.max() / total_g) if total_g else None
                    ),
                    "majority_class": (
                        f"c{int(counts_g.argmax())}" if total_g else None
                    ),
                    "n_classes_present": int((counts_g > 0).sum()),
                }
            result.extra["per_test_group"] = per_group

    return result


# --------------------------------------------------------------------------
# sklearn multi-label probe (Tables 2-P2P and 14)
# --------------------------------------------------------------------------


def sklearn_multilabel_probe(
    Z: np.ndarray,
    multi_hot: np.ndarray,
    key_names: Sequence[str],
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = DEFAULT_SEED,
    max_iter: int = 1000,
    C: float = 1.0,
    label: str = "",
) -> ProbeResult:
    """One-vs-rest logistic regression over the 10 P2P keys.

    This is the estimator behind Table 2's P2P linear block and the linear
    columns of Table 14. Being convex, it converges to the same solution on
    every run given the same split, which is why the paper's per-key F1 values
    are quoted to three decimals.
    """
    Z = np.asarray(Z, dtype=np.float64)
    Y = np.asarray(multi_hot, dtype=np.int32)
    if Y.ndim != 2:
        raise ValueError(f"expected 2-D multi-hot targets, got shape {Y.shape}")
    if Z.shape[0] != Y.shape[0]:
        raise ValueError(f"latents ({Z.shape[0]}) and labels ({Y.shape[0]}) disagree")

    train_idx, test_idx = train_test_indices(Z.shape[0], test_ratio, seed)
    X_tr, X_te = Z[train_idx], Z[test_idx]
    y_tr, y_te = Y[train_idx], Y[test_idx]

    # A key that is constant across the training split has no decision boundary
    # to learn; LogisticRegression raises on it, so those columns are predicted
    # at their constant value and scored normally (F1 of 0 for an absent key).
    varying = [j for j in range(Y.shape[1]) if len(np.unique(y_tr[:, j])) > 1]
    y_pred = np.zeros_like(y_te)
    if varying:
        probe = MultiOutputClassifier(
            LogisticRegression(max_iter=max_iter, C=C, solver="lbfgs")
        )
        probe.fit(X_tr, y_tr[:, varying])
        y_pred[:, varying] = probe.predict(X_te)
    for j in range(Y.shape[1]):
        if j not in varying:
            y_pred[:, j] = y_tr[0, j]

    _, _, micro, _ = precision_recall_fscore_support(
        y_te, y_pred, average="micro", zero_division=0
    )
    _, _, macro, _ = precision_recall_fscore_support(
        y_te, y_pred, average="macro", zero_division=0
    )
    _, _, per_key, _ = precision_recall_fscore_support(
        y_te, y_pred, average=None, labels=list(range(Y.shape[1])), zero_division=0
    )

    result = ProbeResult(
        accuracy=float((y_pred == y_te).mean()),
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        n_classes=int(Y.shape[1]),
        mode="multilabel",
        hidden_layers=0,
        exact_match=float(accuracy_score(y_te, y_pred)),
        hamming=float(hamming_loss(y_te, y_pred)),
        micro_f1=float(micro),
        macro_f1=float(macro),
        per_key_f1=[float(v) for v in per_key],
        key_names=list(key_names),
        baseline=float((y_te == 0).mean()),
        label=label,
    )

    return result


# --------------------------------------------------------------------------
# Per-game sweep (Tables 12 and 13)
# --------------------------------------------------------------------------


@dataclass
class PerGameSummary:
    """Aggregate of a per-game probe sweep — one row of Table 12 or 13."""

    hidden_layers: int
    mean_accuracy: float
    min_accuracy: float
    max_accuracy: float
    n_games: int
    per_game: Dict[str, ProbeResult] = field(default_factory=dict)
    label: str = ""

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "hidden_layers": self.hidden_layers,
            "mean_accuracy": self.mean_accuracy,
            "min_accuracy": self.min_accuracy,
            "max_accuracy": self.max_accuracy,
            "n_games": self.n_games,
            "per_game": {g: r.to_dict() for g, r in self.per_game.items()},
        }


def per_game_probe(
    Z: np.ndarray,
    y: np.ndarray,
    games: Sequence[str],
    hidden_layers: int = 0,
    multilabel: bool = False,
    min_samples: int = 20,
    key_names: Optional[Sequence[str]] = None,
    label: str = "",
    **probe_kwargs,
) -> PerGameSummary:
    """Fit an independent probe per game and summarise the spread.

    Removing cross-game variation this way is what Table 12 reports: the mean
    hides a very wide range (some games are perfectly separable, others sit at
    their own majority baseline), and that range is itself one of the paper's
    findings.
    """
    Z = np.asarray(Z)
    y = np.asarray(y)

    groups: Dict[str, List[int]] = {}
    for i, g in enumerate(games):
        groups.setdefault(g, []).append(i)

    results: Dict[str, ProbeResult] = {}
    for game, idx in sorted(groups.items()):
        rows = np.asarray(idx, dtype=np.int64)
        if rows.size < min_samples:
            continue
        y_g = y[rows]
        if not multilabel and np.unique(y_g[y_g >= 0]).size < 2:
            # A game where every sampled cycle held the same action carries no
            # decodable action signal; scoring it would report a meaningless 1.0.
            continue
        try:
            results[game] = torch_probe(
                Z[rows],
                y_g,
                hidden_layers=hidden_layers,
                multilabel=multilabel,
                key_names=key_names,
                label=game,
                **probe_kwargs,
            )
        except ValueError:
            continue

    if not results:
        raise RuntimeError(
            f"no game had >= {min_samples} usable samples; check the latent dump"
        )

    accs = np.array([r.accuracy for r in results.values()])
    return PerGameSummary(
        hidden_layers=hidden_layers,
        mean_accuracy=float(accs.mean()),
        min_accuracy=float(accs.min()),
        max_accuracy=float(accs.max()),
        n_games=len(results),
        per_game=results,
        label=label,
    )
