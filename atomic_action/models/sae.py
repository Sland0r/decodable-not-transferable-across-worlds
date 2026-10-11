"""Top-k sparse autoencoders over latent actions.

Implements the configuration of the paper's appendix "Q1: Sparse autoencoders",
subsection Implementation (``app:sae_implementation``):

    "We implement SAEs with a single hidden layer encoder and a linear decoder.
    The encoder applies a linear transformation followed by a ReLU non-linearity
    to map the original latents into a higher-dimensional feature space, and the
    decoder is a linear layer that reconstructs the original latents from these
    sparse activations. During training, we apply a top-k mask to the encoder
    activations (keeping only the k largest values per example) and train the
    decoder to reconstruct the original latents from these masked activations
    using mean squared error. The input mean is subtracted before encoding and
    added back after decoding. [...] Additionally, decoder columns are
    unit-normalized at initialization."

The point of the experiment is to separate two explanations for why action
information is hard to decode from a LAM latent: either it is present but
smeared across directions (superposition, which a sparse overcomplete basis
should fix), or it is not there at all. Game identity gets *better* under this
reparameterisation while action identity does not move, which the paper reads
as evidence for the second explanation.

The input mean is a fixed buffer (the empirical mean of the training rows),
and the decoder columns are unit-normalised once, at initialisation; neither is
re-imposed during training. ``subtract_mean=False`` keeps the mean at zero,
which is the ablation the appendix quotes at ``k=1``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

#: Sparsity levels swept in the paper (Tables 10-11, Figures 2 and 5-7).
DEFAULT_K_VALUES: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)

#: Feature dimension from the paper: 256 for the 32-d LAM latents and 512 for
#: the 192-d VideoFlexTok prefix, an over-complete basis in both cases.
FEATURE_DIM_BY_LATENT_DIM = {32: 256, 192: 512}


def default_feature_dim(latent_dim: int) -> int:
    """Feature count for a given latent width, following the paper.

    Widths outside the two the paper used fall back to 8x over-complete, which
    keeps the basis genuinely over-complete for any latent size.
    """
    return FEATURE_DIM_BY_LATENT_DIM.get(latent_dim, max(64, latent_dim * 8))


class TopKSAE(nn.Module):
    """Sparse autoencoder with a hard top-k activation mask.

    Parameters
    ----------
    latent_dim:
        Width of the input latent action vector.
    feature_dim:
        Width of the over-complete sparse basis.
    k:
        Number of features allowed to fire per example. The mask is applied in
        both training and inference, so the encoding a probe sees is exactly the
        sparse one the decoder was trained against.
    """

    def __init__(self, latent_dim: int, feature_dim: int, k: int):
        super().__init__()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if k > feature_dim:
            raise ValueError(f"k ({k}) cannot exceed feature_dim ({feature_dim})")

        self.latent_dim = latent_dim
        self.feature_dim = feature_dim
        self.k = k

        self.encoder = nn.Linear(latent_dim, feature_dim)
        self.decoder = nn.Linear(feature_dim, latent_dim, bias=False)

        # Subtracting the input mean before encoding, and adding it back after
        # decoding, keeps the sparse code from spending its budget representing
        # a constant offset. This is standard for SAEs on activations.
        self.register_buffer("input_mean", torch.zeros(latent_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Sparse features for ``x``: ReLU, then all but the top ``k`` zeroed."""
        pre = F.relu(self.encoder(x - self.input_mean))
        if self.k >= self.feature_dim:
            return pre
        topk = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, topk.indices, topk.values)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return self.decoder(f) + self.input_mean

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return self.decode(f), f


@dataclass
class SAETrainResult:
    """A fitted SAE plus the diagnostics needed to sanity-check the fit."""

    model: TopKSAE
    k: int
    feature_dim: int
    final_loss: float
    explained_variance: float
    dead_features: int

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "feature_dim": self.feature_dim,
            "final_loss": self.final_loss,
            "explained_variance": self.explained_variance,
            "dead_features": self.dead_features,
        }


def train_sae(
    Z: np.ndarray,
    k: int,
    feature_dim: Optional[int] = None,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    subtract_mean: bool = True,
    seed: int = 42,
    device: Optional[str] = None,
    verbose: bool = False,
) -> SAETrainResult:
    """Fit a top-k SAE to ``Z``.

    ``subtract_mean`` (default on) sets the fixed input mean to the mean of
    ``Z``; off, it stays zero and the sparse code has to represent the constant
    offset itself.
    """
    Z = np.asarray(Z, dtype=np.float32)
    n, d = Z.shape
    if n < 2:
        raise ValueError(f"need at least 2 samples to fit an SAE, got {n}")

    feature_dim = feature_dim or default_feature_dim(d)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    Z_t = torch.as_tensor(Z)
    model = TopKSAE(d, feature_dim, k).to(device)
    if subtract_mean:
        model.input_mean.copy_(Z_t.mean(dim=0).to(device))

    # A unit-norm decoder at init keeps feature magnitudes comparable, which
    # matters because the top-k mask selects on raw activation value.
    with torch.no_grad():
        model.decoder.weight.div_(model.decoder.weight.norm(dim=0, keepdim=True) + 1e-8)

    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(Z_t), batch_size=batch_size, shuffle=True, generator=gen
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    last_loss = float("nan")
    for epoch in range(epochs):
        running, seen = 0.0, 0
        for (xb,) in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            recon, feats = model(xb)
            loss = F.mse_loss(recon, xb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.shape[0]
            seen += xb.shape[0]
        last_loss = running / max(seen, 1)
        if verbose and (epoch + 1) % 20 == 0:
            print(f"  epoch {epoch + 1:3d}/{epochs}  loss={last_loss:.6f}", flush=True)

    model.eval()
    with torch.no_grad():
        recon, feats = model(Z_t.to(device))
        residual = ((Z_t.to(device) - recon) ** 2).sum().item()
        total = ((Z_t.to(device) - Z_t.to(device).mean(0)) ** 2).sum().item()
        explained = 1.0 - residual / total if total > 0 else float("nan")
        dead = int((feats.abs().sum(dim=0) == 0).sum().item())

    return SAETrainResult(
        model=model,
        k=k,
        feature_dim=feature_dim,
        final_loss=last_loss,
        explained_variance=float(explained),
        dead_features=dead,
    )


def encode_dataset(
    model: TopKSAE, Z: np.ndarray, batch_size: int = 4096, device: Optional[str] = None
) -> np.ndarray:
    """Sparse features for every row of ``Z``, as a dense ``(N, F)`` array."""
    device = device or next(model.parameters()).device
    model.eval()
    out: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, Z.shape[0], batch_size):
            xb = torch.as_tensor(Z[start : start + batch_size], dtype=torch.float32)
            out.append(model.encode(xb.to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------
# Feature-level diagnostics (Table 11, Figure 2)
# --------------------------------------------------------------------------


def feature_label_correlation(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Absolute Pearson correlation of each feature with each class indicator.

    Multiclass labels are expanded one-vs-rest, so the returned matrix is
    ``(n_features, n_classes)``. The paper reports the mean over the top-10
    features and the single max, per label type.
    """
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    classes = [c for c in np.unique(labels) if c >= 0]

    f_centred = features - features.mean(axis=0, keepdims=True)
    f_norm = np.sqrt((f_centred**2).sum(axis=0))

    out = np.zeros((features.shape[1], len(classes)))
    for j, cls in enumerate(classes):
        y = (labels == cls).astype(np.float64)
        y_centred = y - y.mean()
        y_norm = np.sqrt((y_centred**2).sum())
        denom = f_norm * y_norm
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = (f_centred * y_centred[:, None]).sum(axis=0) / denom
        out[:, j] = np.abs(np.nan_to_num(corr))
    return out


def feature_fisher_scores(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-feature 1-D Fisher score (between-class over within-class variance).

    Same definition as :func:`atomic_action.analysis.structure.fisher_ratios`,
    applied to the sparse basis instead of the raw latent dimensions.
    """
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    valid = labels >= 0
    features, labels = features[valid], labels[valid]

    n_total = features.shape[0]
    if n_total == 0:
        return np.zeros(features.shape[1])

    global_mean = features.mean(axis=0)
    between = np.zeros(features.shape[1])
    within = np.zeros(features.shape[1])
    for cls in np.unique(labels):
        block = features[labels == cls]
        mu = block.mean(axis=0)
        between += block.shape[0] * (mu - global_mean) ** 2
        within += ((block - mu) ** 2).sum(axis=0)

    return (between / n_total) / (within / n_total + 1e-10)


def top_k_summary(scores: np.ndarray, top: int = 10) -> Tuple[float, float]:
    """``(mean over the top-`top` features, max)`` of a per-feature score.

    Both statistics appear in Table 11 and Figure 2: the max shows whether *any*
    single feature became selective, the top-10 mean whether a small group did.
    """
    flat = np.asarray(scores)
    if flat.ndim == 2:
        flat = flat.max(axis=1)
    if flat.size == 0:
        return float("nan"), float("nan")
    ordered = np.sort(flat)[::-1]
    return float(ordered[: min(top, ordered.size)].mean()), float(ordered[0])


def sweep_k(
    Z: np.ndarray,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
    feature_dim: Optional[int] = None,
    **train_kwargs,
) -> dict:
    """Fit one SAE per sparsity level, returning ``{k: SAETrainResult}``.

    Values of ``k`` above the feature count are skipped rather than clamped, so
    a sweep configured for the 32-d LAMs still behaves sensibly when pointed at
    a narrower latent.
    """
    Z = np.asarray(Z, dtype=np.float32)
    feature_dim = feature_dim or default_feature_dim(Z.shape[1])
    results = {}
    for k in k_values:
        if k > feature_dim:
            continue
        results[k] = train_sae(Z, k=k, feature_dim=feature_dim, **train_kwargs)
    return results
