"""Visual content prediction: how much of the frame a latent action encodes.

Produces the visual-content table of the appendix (Table 21, ``tab:visual``).
For each target the same decoder is trained twice under an identical protocol
and an identical train/test split -- once on the real latents, once on i.i.d.
``N(0, 1)`` tensors of the same shape -- and the cell reports

.. math:: \\text{ratio} = \\mathrm{MSE}_{\\text{random}} / \\mathrm{MSE}_{\\text{latent}}

A ratio of 1 means the latent told the decoder nothing the noise did not; above
1 means the latent carries information about that target. The ratio cancels the
different scales of the three targets: a colour histogram of the target frame, a
32x32 thumbnail of it, and the optical flow between the two frames.

Decoders
--------

``--decoder mlp`` (default)
    colour and reconstruction use the probe head of
    :mod:`atomic_action.analysis.probes` (``--hidden-layers``, default 2, i.e. a
    2-hidden-layer 256-wide MLP); flow uses :class:`CNNDecoder`
    (``base_channels=64``, 3.87M parameters at ``z_dim=32``).
``--decoder ols``
    the exact least-squares linear decoder, scored against the train-mean
    predictor (the quantity the random arm converges to). The paper reports the
    two VideoFlexTok colour/reconstruction cells this way: at 1536 dimensions a
    gradient-trained decoder does not converge in 100 epochs.

Both arms take their split from
:func:`~atomic_action.analysis.probes.train_test_indices` with the same seed, and
test error is the sample-weighted mean over batches.
"""

from __future__ import annotations

import argparse
import json
import os
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ..data.latents import (
    DEFAULT_LATENT_KEY,
    PAIR_RULES,
    rule_block,
    OLAFWORLD_HEADS,
    TOKENS_PATTERN,
    is_videoflextok_tokens,
    videoflextok_block,
)
from .probes import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_TEST_RATIO,
    build_probe,
    seed_everything,
    train_test_indices,
)

#: The three rows of the visual-content table.
TARGETS: Tuple[str, ...] = ("color", "reconst", "flow")

#: Which decoder family each target uses. Vector targets get the shared probe
#: head; dense spatial targets get :class:`CNNDecoder`.
TARGET_DECODER: Dict[str, str] = {
    "color": "probe",
    "reconst": "probe",
    "flow": "cnn",
}

#: Depth of the colour/reconstruction decoder behind the published cells.
DEFAULT_HIDDEN_LAYERS = 2

#: ``--decoder`` choices; see the module docstring.
DECODERS: Tuple[str, ...] = ("mlp", "ols")

#: 3.87M parameters at ``z_dim=32, out_channels=2``; see the module docstring.
DEFAULT_BASE_CHANNELS = 64

#: Bins per BGR channel in the colour histogram, giving a 768-d target.
COLOR_BINS = 256

#: Side length of the reconstruction thumbnail, giving a 3x32x32 = 3072-d target.
RECONST_SIZE = 32

#: Flow is computed at half resolution and then reduced by another 4x (a 256x256
#: frame yields a 32x32 field), which keeps the CNN target small enough to train.
FLOW_PRESCALE = 0.5
SPATIAL_SCALE = 0.25

#: Clip video filenames, tried in order. Retro exports ``frames.mp4``;
#: a P2P session directory holds ``video.mp4``.
VIDEO_NAMES = ("frames.mp4", "video.mp4")
FRAME_SUBDIR = "frames"
FRAME_EXTENSIONS: Tuple[str, ...] = (".jpg", ".png")


def _cv2():
    """Import OpenCV on demand.

    Kept out of module scope so ``--help``, imports and the unit tests all work
    on a machine without OpenCV; only the target-building path actually needs it.
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise ImportError(
            "visual content prediction needs OpenCV; install opencv-python-headless"
        ) from exc
    return cv2


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------


def color_histogram(bgr_image: np.ndarray) -> np.ndarray:
    """256-bin per-channel BGR histogram, concatenated to 768-d and L1-normalised.

    The normalisation is over all 768 bins at once rather than per channel, so
    the target retains the *relative* mass of blue against red — which is most of
    what distinguishes one game's palette from another's.
    """
    cv2 = _cv2()
    channels = cv2.split(bgr_image)
    hist = np.concatenate(
        [
            cv2.calcHist([ch], [0], None, [COLOR_BINS], [0, COLOR_BINS]).flatten()
            for ch in channels
        ]
    ).astype(np.float32)
    total = float(hist.sum())
    return hist / total if total > 0 else hist


def downscale_frame(bgr_image: np.ndarray, size: int = RECONST_SIZE) -> np.ndarray:
    """Flattened ``size x size`` BGR thumbnail in [0, 1], row-major HWC.

    ``INTER_AREA`` averages over the source block instead of point-sampling, so
    the thumbnail is a low-pass summary of the frame rather than a sparse set of
    pixels that a decoder could not plausibly predict.
    """
    cv2 = _cv2()
    small = cv2.resize(bgr_image, (size, size), interpolation=cv2.INTER_AREA)
    return small.reshape(-1).astype(np.float32) / 255.0


def optical_flow(prev_bgr: np.ndarray, next_bgr: np.ndarray) -> np.ndarray:
    """Dense Farneback flow between two frames, ``(H/2, W/2, 2)`` in (dx, dy).

    Farneback rather than RAFT: the target only has to be a consistent, cheap
    measure of what moved, and running a learned flow network over every pair
    would dominate the cost of the whole experiment. Both frames are halved
    first, which also smooths the single-pixel sprite jitter that Farneback
    otherwise reports as high-frequency noise.
    """
    cv2 = _cv2()
    prev_small = cv2.resize(
        prev_bgr, None, fx=FLOW_PRESCALE, fy=FLOW_PRESCALE, interpolation=cv2.INTER_AREA
    )
    next_small = cv2.resize(
        next_bgr, None, fx=FLOW_PRESCALE, fy=FLOW_PRESCALE, interpolation=cv2.INTER_AREA
    )
    prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_small, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    return np.asarray(flow, dtype=np.float32)


def _to_chw_downsampled(field_hwc: np.ndarray, scale: float = SPATIAL_SCALE) -> torch.Tensor:
    """HWC map -> CHW tensor reduced by ``scale`` bilinearly."""
    t = torch.from_numpy(np.ascontiguousarray(field_hwc)).float().permute(2, 0, 1)
    return F.interpolate(
        t.unsqueeze(0), scale_factor=scale, mode="bilinear", align_corners=False
    ).squeeze(0)


# --------------------------------------------------------------------------
# Frame access
# --------------------------------------------------------------------------


@dataclass
class FramePair:
    """One row of the experiment: a latent and the two frames it was encoded from.

    ``clip_dir`` is the directory under ``--frames-root`` mirroring the latent
    file's own position under ``--latents-root``.

    ``desc`` is the label string the dump itself stored for the row, carried
    through verbatim and uncanonicalised. The visual-content table does not use
    it; it is kept so a row can be traced back to its action.
    """

    clip_dir: str
    src_idx: int
    tgt_idx: int
    desc: Optional[str] = None


def _decode_video_frames(video_path: str, indices: Sequence[int]) -> Dict[int, np.ndarray]:
    """Decode just ``indices`` from an MP4 in a single forward pass.

    Seeking by ``CAP_PROP_POS_FRAMES`` is unreliable on inter-frame-coded video,
    so frames before a wanted index are grabbed without being decoded — cheap,
    and exact.
    """
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}

    frames: Dict[int, np.ndarray] = {}
    pos = 0
    try:
        for idx in sorted(set(int(i) for i in indices)):
            while pos < idx:
                if not cap.grab():
                    return frames
                pos += 1
            ok, frame = cap.read()
            pos += 1
            if not ok or frame is None:
                return frames
            frames[idx] = frame
    finally:
        cap.release()
    return frames


def _decode_image_frames(frame_dir: str, indices: Sequence[int]) -> Dict[int, np.ndarray]:
    """Read ``{idx:06d}.jpg`` (or ``.png``) files out of a frames directory."""
    cv2 = _cv2()
    frames: Dict[int, np.ndarray] = {}
    for idx in sorted(set(int(i) for i in indices)):
        for ext in FRAME_EXTENSIONS:
            path = os.path.join(frame_dir, f"{idx:06d}{ext}")
            if os.path.exists(path):
                image = cv2.imread(path)
                if image is not None:
                    frames[idx] = image
                break
    return frames


def load_clip_frames(clip_dir: str, indices: Sequence[int]) -> Dict[int, np.ndarray]:
    """Frames ``indices`` of one clip, from whichever layout is on disk.

    Either layout is accepted: a single video (``frames.mp4`` or
    ``video.mp4``) or a directory of numbered JPEG/PNG frames.
    """
    for name in VIDEO_NAMES:
        video = os.path.join(clip_dir, name)
        if os.path.exists(video):
            return _decode_video_frames(video, indices)

    sub = os.path.join(clip_dir, FRAME_SUBDIR)
    if os.path.isdir(sub):
        return _decode_image_frames(sub, indices)
    if os.path.isdir(clip_dir):
        return _decode_image_frames(clip_dir, indices)
    return {}


# --------------------------------------------------------------------------
# Pairing latents with frames
# --------------------------------------------------------------------------


#: Accepted spellings of the two frame-index keys in a ``meta`` record.
_SRC_KEYS = ("src_idx", "source_idx", "src", "start_idx")
_TGT_KEYS = ("tgt_idx", "target_idx", "tgt", "end_idx")


def _index_from(entry: object, keys: Sequence[str]) -> Optional[int]:
    if not isinstance(entry, dict):
        return None
    for key in keys:
        value = entry.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return int(value)
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            return int(value.item())
    return None


def _desc_from(entry: object, index_to_desc: Dict[int, str]) -> Optional[str]:
    """The label string one ``meta`` record carries, or ``None``.

    Both spellings are accepted: the AdaWorld and Olaf-World extractors write
    ``desc``, while a record may instead carry only the emulator's
    ``action_index``, with the mapping in the file's own ``index_to_desc``.
    Nothing is collapsed onto a taxonomy here; see
    :class:`FramePair`.
    """
    if isinstance(entry, str):
        return entry
    if not isinstance(entry, dict):
        return None
    desc = entry.get("desc")
    if isinstance(desc, str):
        return desc
    idx = entry.get("action_index")
    if isinstance(idx, int) and not isinstance(idx, bool):
        return index_to_desc.get(int(idx))
    return None


def _latent_block(data: dict, latent_key: str, head: Optional[str]) -> dict:
    """Navigate the per-encoder nesting down to ``{z_mu, meta}``.

    Mirrors the traversal in :mod:`atomic_action.data.latents`, which returns
    only labels; here the raw ``meta`` records are needed for their frame
    indices.
    """
    # A stage-1 VideoFlexTok dump holds token IDs, not vectors; dequantising it
    # here yields the same {z_mu, actions} block the converter would have
    # written, whose records already carry src_idx/tgt_idx.
    if is_videoflextok_tokens(data):
        return videoflextok_block(data) or {}

    block = data
    if head is not None and isinstance(data.get(head), dict):
        block = data[head]
    else:
        for candidate in OLAFWORLD_HEADS:
            if isinstance(data.get(candidate), dict):
                block = data[candidate]
                break
    sub = rule_block(block, latent_key)
    return sub if sub is not None else block


def _subsample_rows(n: int, fraction: float, seed: int, key: str) -> np.ndarray:
    """Deterministic ``round(n * fraction)``-sized subsample of ``range(n)``.

    The draw is seeded from ``(seed, key)`` rather than from a single stream
    walked file by file, so which rows a clip contributes depends only on that
    clip — the subsample is stable under a changed glob order, a resumed run or
    a different ``--max-samples``.

    Applying this per clip is what keeps the game distribution fixed. Truncating
    a global list instead (which is all ``--max-samples`` can do, since it stops
    the file walk) would take whole games off the front of the sorted glob and
    drop the rest entirely.
    """
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    if fraction >= 1.0:
        return np.arange(n, dtype=np.int64)
    # A clip that rounds to zero would leave that game slightly under-weighted;
    # keeping one row costs almost nothing and keeps every clip represented.
    k = max(1, int(round(n * fraction)))
    if k >= n:
        return np.arange(n, dtype=np.int64)
    digest = zlib.crc32(key.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng([int(seed), int(digest)])
    return np.sort(rng.choice(n, size=k, replace=False))


def load_frame_pairs(
    latents_root: str,
    frames_root: str,
    latent_key: str = DEFAULT_LATENT_KEY,
    head: Optional[str] = None,
    pattern: str = "latent_actions.pt",
    max_samples: Optional[int] = None,
    sample_fraction: float = 1.0,
    sample_seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, List[FramePair]]:
    """Load latents together with the frame pair each one was encoded from.

    Returns ``(Z, pairs)`` with one :class:`FramePair` per row of ``Z``. Rows
    whose metadata carries no usable frame indices are dropped, since there is
    no target to predict for them.

    ``sample_fraction`` below 1 keeps that share of *each clip's* rows, chosen by
    :func:`_subsample_rows`. Every game therefore shrinks by the same factor and
    the mix of games — and, within a clip, of actions — is the mix the full dump
    has. This is the knob to use for a reduced-cost run; ``max_samples`` is a
    prefix cap and changes the composition of the data.
    """
    import glob

    if not 0.0 < sample_fraction <= 1.0:
        raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")

    files = sorted(glob.glob(os.path.join(latents_root, "**", pattern), recursive=True))
    if not files and pattern != TOKENS_PATTERN:
        files = sorted(
            glob.glob(os.path.join(latents_root, "**", TOKENS_PATTERN), recursive=True)
        )
    if not files:
        raise FileNotFoundError(
            f"no {pattern!r} or {TOKENS_PATTERN!r} files under {latents_root!r}. "
            "Did stage 2 (extraction) run?"
        )

    Z_parts: List[np.ndarray] = []
    pairs: List[FramePair] = []

    for path in files:
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue

        block = _latent_block(data, latent_key, head)
        z = block.get("z_mu")
        if z is None:
            continue
        Z = z.detach().cpu().numpy().astype(np.float32, copy=False)
        Z = Z.reshape(Z.shape[0], -1)

        meta = block.get("meta") or block.get("actions") or data.get("meta") or []
        index_to_desc = {int(k): v for k, v in (data.get("index_to_desc") or {}).items()}
        clip_dir = os.path.join(
            frames_root, os.path.relpath(os.path.dirname(path), latents_root)
        )

        rows: List[int] = []
        clip_pairs: List[FramePair] = []
        if not meta:
            # A P2P dump carries no per-row records: the mapping from row to
            # frames is positional instead. Row i of an AdaWorld/Olaf-World dump
            # is the pair (i, i+1) because every consecutive pair is a sample,
            # and a VideoFlexTok dump stores the block's first frame explicitly.
            src_frames = data.get("src_frames")
            if src_frames is not None:
                starts = np.asarray(
                    src_frames.detach().cpu().numpy()
                    if hasattr(src_frames, "detach") else src_frames,
                    dtype=np.int64,
                )
                span = int(data.get("frames_per_latent") or 1)
            elif data.get("keyboard_labels") is not None:
                starts = np.arange(Z.shape[0], dtype=np.int64)
                span = 1
            else:
                starts = None
            if starts is not None:
                for i in range(min(Z.shape[0], starts.shape[0])):
                    rows.append(i)
                    clip_pairs.append(FramePair(clip_dir=clip_dir,
                                                src_idx=int(starts[i]),
                                                tgt_idx=int(starts[i]) + span))
        for i in range(min(Z.shape[0], len(meta))):
            src = _index_from(meta[i], _SRC_KEYS)
            tgt = _index_from(meta[i], _TGT_KEYS)
            if src is None or tgt is None:
                continue
            rows.append(i)
            clip_pairs.append(
                FramePair(
                    clip_dir=clip_dir,
                    src_idx=src,
                    tgt_idx=tgt,
                    desc=_desc_from(meta[i], index_to_desc),
                )
            )

        # Per clip, and only over the rows that survived the metadata check, so
        # the kept share is the same for every clip of every game.
        if rows and sample_fraction < 1.0:
            keep = _subsample_rows(
                len(rows),
                sample_fraction,
                sample_seed,
                os.path.relpath(path, latents_root),
            )
            rows = [rows[j] for j in keep]
            clip_pairs = [clip_pairs[j] for j in keep]

        if rows:
            Z_parts.append(Z[np.asarray(rows, dtype=np.int64)])
            pairs.extend(clip_pairs)

        if max_samples is not None and len(pairs) >= max_samples:
            break

    if not Z_parts:
        raise RuntimeError(
            f"found {len(files)} latent files under {latents_root!r} but none carried "
            f"frame indices (looked for {_SRC_KEYS[0]}/{_TGT_KEYS[0]} in 'meta')."
        )

    Z_all = np.concatenate(Z_parts, axis=0)
    if max_samples is not None:
        Z_all, pairs = Z_all[:max_samples], pairs[:max_samples]
    return Z_all, pairs


def build_targets(
    pairs: Sequence[FramePair], target_kind: str, verbose: bool = False
) -> Tuple[torch.Tensor, np.ndarray]:
    """Compute the prediction target for every pair.

    Returns ``(targets, kept)`` where ``kept`` indexes the input ``pairs`` that
    decoded successfully — callers must apply it to their latent matrix so the
    two stay aligned.

    Pairs are processed grouped by clip so each video is opened and walked once,
    which is the difference between minutes and hours over a full Retro dump.
    """
    if target_kind not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}, got {target_kind!r}")

    needs_source = target_kind == "flow"

    by_clip: Dict[str, List[int]] = {}
    for i, pair in enumerate(pairs):
        by_clip.setdefault(pair.clip_dir, []).append(i)

    computed: List[Optional[torch.Tensor]] = [None] * len(pairs)
    for clip_dir, rows in by_clip.items():
        wanted: List[int] = []
        for i in rows:
            wanted.append(pairs[i].tgt_idx)
            if needs_source:
                wanted.append(pairs[i].src_idx)
        frames = load_clip_frames(clip_dir, wanted)
        if not frames:
            if verbose:
                print(f"  no frames decoded for {clip_dir}", flush=True)
            continue

        for i in rows:
            tgt = frames.get(pairs[i].tgt_idx)
            if tgt is None:
                continue
            if target_kind == "color":
                computed[i] = torch.from_numpy(color_histogram(tgt))
            elif target_kind == "reconst":
                computed[i] = torch.from_numpy(downscale_frame(tgt))
            else:
                src = frames.get(pairs[i].src_idx)
                if src is None:
                    continue
                computed[i] = _to_chw_downsampled(optical_flow(src, tgt))

    kept = np.asarray([i for i, t in enumerate(computed) if t is not None], dtype=np.int64)
    if kept.size == 0:
        raise RuntimeError(
            f"no frames could be decoded for any of {len(pairs)} pairs; check --frames-root"
        )

    tensors = [computed[i] for i in kept]

    # Games in the Retro dump were captured at different native resolutions, so
    # the dense targets do not all share a spatial size. Everything is brought
    # onto the first clip's grid rather than dropping the odd ones out.
    if tensors[0].dim() == 3:
        ref = tensors[0].shape[-2:]
        tensors = [
            t
            if t.shape[-2:] == ref
            else F.interpolate(
                t.unsqueeze(0), size=ref, mode="bilinear", align_corners=False
            ).squeeze(0)
            for t in tensors
        ]

    return torch.stack(tensors).float(), kept


# --------------------------------------------------------------------------
# Decoders
# --------------------------------------------------------------------------


class CNNDecoder(nn.Module):
    """Transposed-convolution decoder from a latent vector to a dense 2-D field.

    Used for the optical-flow target, where a fully
    connected head would need tens of millions of parameters to reach the same
    output resolution. The latent is projected to an 8x8 feature map and
    upsampled four times to 128x128, then resampled to whatever size the target
    happens to be.

    At ``base_channels=64, z_dim=32, out_channels=2`` this is the 3.87M-parameter
    CNN the paper reports.
    """

    def __init__(
        self,
        z_dim: int,
        out_channels: int,
        target_h: int,
        target_w: int,
        base_channels: int = DEFAULT_BASE_CHANNELS,
    ):
        super().__init__()
        if base_channels < 2:
            raise ValueError(f"base_channels must be >= 2, got {base_channels}")

        b = base_channels
        self.target_h = int(target_h)
        self.target_w = int(target_w)
        self.base_channels = b

        self.fc = nn.Sequential(nn.Linear(z_dim, 8 * b * 8 * 8), nn.ReLU(inplace=True))
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(8 * b, 4 * b, 4, 2, 1),  # 8 -> 16
            nn.BatchNorm2d(4 * b),
            nn.ReLU(True),
            nn.ConvTranspose2d(4 * b, 2 * b, 4, 2, 1),  # 16 -> 32
            nn.BatchNorm2d(2 * b),
            nn.ReLU(True),
            nn.ConvTranspose2d(2 * b, b, 4, 2, 1),  # 32 -> 64
            nn.BatchNorm2d(b),
            nn.ReLU(True),
            nn.ConvTranspose2d(b, b // 2, 4, 2, 1),  # 64 -> 128
            nn.BatchNorm2d(b // 2),
            nn.ReLU(True),
            # Linear output: flow is signed.
            nn.Conv2d(b // 2, out_channels, 3, 1, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, 8 * self.base_channels, 8, 8)
        x = self.deconv(x)
        return F.interpolate(
            x, size=(self.target_h, self.target_w), mode="bilinear", align_corners=False
        )


def build_decoder(
    target_kind: str,
    z_dim: int,
    target_shape: Sequence[int],
    hidden_layers: int = DEFAULT_HIDDEN_LAYERS,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    base_channels: int = DEFAULT_BASE_CHANNELS,
) -> nn.Module:
    """The decoder Table 21 uses for ``target_kind``.

    ``target_shape`` is the per-sample shape, i.e. ``targets.shape[1:]``.
    """
    if TARGET_DECODER[target_kind] == "cnn":
        c, h, w = target_shape
        return CNNDecoder(z_dim, int(c), int(h), int(w), base_channels=base_channels)
    return build_probe(z_dim, int(target_shape[0]), hidden_layers, hidden_dim)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


@dataclass
class DecoderResult:
    """Held-out error from one arm (latent or random) of the comparison."""

    test_mse: float
    train_mse: float
    n_train: int
    n_test: int
    decoder: str
    decoder_params: int
    randomized: bool
    target: str = ""
    label: str = ""

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "target": self.target,
            "test_mse": self.test_mse,
            "train_mse": self.train_mse,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "decoder": self.decoder,
            "decoder_params": self.decoder_params,
            "randomized": self.randomized,
        }


@dataclass
class VisualPredictionResult:
    """One cell of Table 21: both arms and the ratio between them."""

    target: str
    latent_mse: float
    random_mse: float
    ratio: float
    n_samples: int
    latent_dim: int
    target_dim: int
    decoder: str
    decoder_params: int
    n_train: int
    n_test: int
    source: str = ""
    extra: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "latent_mse": self.latent_mse,
            "random_mse": self.random_mse,
            "ratio": self.ratio,
            "n_samples": self.n_samples,
            "latent_dim": self.latent_dim,
            "target_dim": self.target_dim,
            "decoder": self.decoder,
            "decoder_params": self.decoder_params,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "source": self.source,
            **{k: v for k, v in self.extra.items()},
        }


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def train_decoder(
    Z: np.ndarray,
    targets: torch.Tensor,
    target_kind: str,
    hidden_layers: int = DEFAULT_HIDDEN_LAYERS,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    base_channels: int = DEFAULT_BASE_CHANNELS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    lr_schedule: str = "none",
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = DEFAULT_SEED,
    device: Optional[str] = None,
    randomize_input: bool = False,
    verbose: bool = False,
    label: str = "",
) -> DecoderResult:
    """Fit one decoder arm and report sample-weighted held-out MSE.

    With ``randomize_input`` the latents are replaced by ``N(0, 1)`` of the same
    shape. Everything else — split, initialisation, shuffling order, epoch count
    — is identical between the two arms, so the only difference the ratio can
    reflect is the information content of the input.

    ``lr_schedule="cosine"`` decays the learning rate to zero over the run. At a
    flat 1e-3 Adam does not settle: its stationary weight noise puts a floor
    under the loss that scales with the input width, so at 1536 dimensions
    neither arm reaches the mean predictor in 100 epochs. The decay removes
    that floor.
    """
    if target_kind not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}, got {target_kind!r}")

    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    X = torch.as_tensor(np.asarray(Z, dtype=np.float32))
    Y = targets.float()
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"latents ({X.shape[0]}) and targets ({Y.shape[0]}) disagree")

    if randomize_input:
        # Drawn from a generator seeded independently of the global RNG, so the
        # latent arm's weight init and shuffling are bit-identical to this arm's.
        gen = torch.Generator().manual_seed(seed)
        X = torch.randn(X.shape, generator=gen)

    # The split comes from the same numpy RNG and the same seed in both arms,
    # so the two are scored on identical test rows.
    train_idx, test_idx = train_test_indices(X.shape[0], test_ratio, seed)

    g = torch.Generator()
    g.manual_seed(seed)
    train_dl = DataLoader(
        TensorDataset(X[train_idx], Y[train_idx]),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )
    test_dl = DataLoader(
        TensorDataset(X[test_idx], Y[test_idx]), batch_size=batch_size, shuffle=False
    )

    model = build_decoder(
        target_kind,
        X.shape[1],
        Y.shape[1:],
        hidden_layers=hidden_layers,
        hidden_dim=hidden_dim,
        base_channels=base_channels,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif lr_schedule == "none":
        scheduler = None
    else:
        raise ValueError(f"lr_schedule must be 'none' or 'cosine', got {lr_schedule!r}")

    train_mse = float("nan")
    for epoch in range(epochs):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.shape[0]
            seen += xb.shape[0]
        train_mse = running / max(seen, 1)
        if scheduler is not None:
            scheduler.step()
        if verbose and (epoch + 1) % 20 == 0:
            print(f"    epoch {epoch + 1:3d}/{epochs}  train_mse={train_mse:.6f}", flush=True)

    model.eval()
    total, seen = 0.0, 0
    with torch.no_grad():
        for xb, yb in test_dl:
            xb, yb = xb.to(device), yb.to(device)
            total += criterion(model(xb), yb).item() * xb.shape[0]
            seen += xb.shape[0]

    return DecoderResult(
        test_mse=total / max(seen, 1),
        train_mse=train_mse,
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        decoder=TARGET_DECODER[target_kind],
        decoder_params=count_parameters(model),
        randomized=randomize_input,
        target=target_kind,
        label=label,
    )


def visual_prediction_ratio(
    Z: np.ndarray,
    targets: torch.Tensor,
    target_kind: str,
    source: str = "",
    **kwargs,
) -> VisualPredictionResult:
    """Run both arms and return the Table 21 cell.

    ``kwargs`` are forwarded verbatim to :func:`train_decoder` for both arms,
    which is what guarantees the two are trained under identical settings.
    """
    latent = train_decoder(
        Z, targets, target_kind, randomize_input=False, label="latent", **kwargs
    )
    random_arm = train_decoder(
        Z, targets, target_kind, randomize_input=True, label="random", **kwargs
    )

    # The random arm is a trained stand-in for a quantity with a closed form: an
    # input carrying no information can do no better than the target mean, so at
    # convergence its test MSE *is* the target variance. We compute that
    # directly on the same split, which costs nothing and makes the trained
    # arm's residual bias visible in every cell.
    train_idx, test_idx = train_test_indices(
        int(targets.shape[0]),
        kwargs.get("test_ratio", DEFAULT_TEST_RATIO),
        kwargs.get("seed", DEFAULT_SEED),
    )
    Yf = targets.float().reshape(int(targets.shape[0]), -1)
    mean_pred = Yf[train_idx].mean(dim=0, keepdim=True)
    mean_mse = float(((Yf[test_idx] - mean_pred) ** 2).mean())

    ratio = (
        random_arm.test_mse / latent.test_mse if latent.test_mse > 0 else float("inf")
    )
    mean_ratio = mean_mse / latent.test_mse if latent.test_mse > 0 else float("inf")
    return VisualPredictionResult(
        target=target_kind,
        latent_mse=latent.test_mse,
        random_mse=random_arm.test_mse,
        ratio=ratio,
        n_samples=int(targets.shape[0]),
        latent_dim=int(np.asarray(Z).shape[1]),
        target_dim=int(np.prod(targets.shape[1:])),
        decoder=latent.decoder,
        decoder_params=latent.decoder_params,
        n_train=latent.n_train,
        n_test=latent.n_test,
        source=source,
        extra={
            "target_shape": list(targets.shape[1:]),
            "latent_arm": latent.to_dict(),
            "random_arm": random_arm.to_dict(),
            "mean_predictor_mse": mean_mse,
            "mean_predictor_ratio": mean_ratio,
        },
    )


def ols_prediction_ratio(
    Z: np.ndarray,
    targets: torch.Tensor,
    target_kind: str,
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = DEFAULT_SEED,
    source: str = "",
) -> VisualPredictionResult:
    """The cell from the exact least-squares decoder.

    ``ratio`` is ``MSE(train-mean predictor) / MSE(OLS latent decoder)`` on the
    test split. A small ridge floor proportional to the Gram matrix's scale
    keeps the normal equations solvable when latent dimensions are nearly
    constant.
    """
    if TARGET_DECODER.get(target_kind) != "probe":
        raise ValueError(f"--decoder ols applies to color/reconst, not {target_kind!r}")
    Zf = np.asarray(Z, dtype=np.float64)
    Y = targets.reshape(int(targets.shape[0]), -1).double().numpy()
    train_idx, test_idx = train_test_indices(Zf.shape[0], test_ratio, seed)

    A = np.concatenate([Zf, np.ones((Zf.shape[0], 1))], axis=1)
    gram = A[train_idx].T @ A[train_idx]
    gram += 1e-8 * np.trace(gram) / A.shape[1] * np.eye(A.shape[1])
    W = np.linalg.solve(gram, A[train_idx].T @ Y[train_idx])

    mean_mse = float(((Y[test_idx] - Y[train_idx].mean(0)) ** 2).mean())
    ols_mse = float(((Y[test_idx] - A[test_idx] @ W) ** 2).mean())
    train_mse = float(((Y[train_idx] - A[train_idx] @ W) ** 2).mean())
    ratio = mean_mse / ols_mse if ols_mse > 0 else float("inf")
    return VisualPredictionResult(
        target=target_kind,
        latent_mse=ols_mse,
        random_mse=mean_mse,
        ratio=ratio,
        n_samples=int(Zf.shape[0]),
        latent_dim=int(Zf.shape[1]),
        target_dim=int(Y.shape[1]),
        decoder="ols",
        decoder_params=int(W.size),
        n_train=int(train_idx.size),
        n_test=int(test_idx.size),
        source=source,
        extra={
            "target_shape": list(targets.shape[1:]),
            "ols_train_mse": train_mse,
            "mean_predictor_mse": mean_mse,
            "mean_predictor_ratio": ratio,
        },
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m atomic_action.analysis.visual",
        description="Visual content prediction (Table 21): MSE_random / MSE_latent.",
    )
    parser.add_argument(
        "--latents-root", required=True, help="directory of latent_actions.pt dumps"
    )
    parser.add_argument(
        "--frames-root",
        required=True,
        help="directory mirroring --latents-root, holding frames.mp4 or frames/ per clip",
    )
    parser.add_argument("--target", choices=list(TARGETS), default="color")
    parser.add_argument("--decoder", choices=list(DECODERS), default="mlp",
                        help="'mlp' (default): trained decoders, latent vs random "
                             "arm. 'ols': exact least squares vs the train-mean "
                             "predictor, color/reconst only (the paper's "
                             "VideoFlexTok cells)")
    parser.add_argument("--out", default=None, help="path to write the result JSON")
    parser.add_argument("--latent-key", default=DEFAULT_LATENT_KEY, choices=list(PAIR_RULES),
                        help="frame-pair rule of a Retro AdaWorld/Olaf-World dump "
                             "(default: %(default)s; the paper's visual table uses fixed)")
    parser.add_argument(
        "--head", default=None, choices=list(OLAFWORLD_HEADS), help="Olaf-World head"
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument(
        "--lr-schedule",
        choices=["none", "cosine"],
        default="none",
        help="decay the learning rate to zero over the run; needed for wide "
        "latents, where a flat lr leaves Adam's noise floor above the target "
        "variance and neither arm converges",
    )
    parser.add_argument(
        "--hidden-layers",
        type=int,
        default=DEFAULT_HIDDEN_LAYERS,
        help="depth of the color/reconst MLP decoder (default: %(default)s)",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=DEFAULT_BASE_CHANNELS,
        help="CNNDecoder width for flow; 64 gives 3.87M parameters at a 32-d latent",
    )
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="stop after this many rows. A prefix cap on a sorted glob, so it "
        "keeps whole games off the front and drops the rest -- use "
        "--sample-fraction for a cheaper run at the full game distribution",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="keep this share of every clip's rows (default 1.0 = all). 0.5 "
        "halves the cost while leaving the mix of games unchanged",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SEED,
        help="seed for --sample-fraction; independent of --seed so the same "
        "subset can be re-scored under a different training seed",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    Z, pairs = load_frame_pairs(
        args.latents_root,
        args.frames_root,
        latent_key=args.latent_key,
        head=args.head,
        max_samples=args.max_samples,
        sample_fraction=args.sample_fraction,
        sample_seed=args.sample_seed,
    )
    if args.verbose:
        share = (
            ""
            if args.sample_fraction >= 1.0
            else f" (per-clip subsample, fraction {args.sample_fraction})"
        )
        print(
            f"loaded {Z.shape[0]} latents ({Z.shape[1]}-d) with frame indices{share}",
            flush=True,
        )

    targets, kept = build_targets(pairs, args.target, verbose=args.verbose)
    Z = Z[kept]
    if args.verbose:
        print(
            f"built {args.target} targets of shape {tuple(targets.shape[1:])} "
            f"for {kept.size}/{len(pairs)} pairs",
            flush=True,
        )

    if args.decoder == "ols":
        result = ols_prediction_ratio(
            Z, targets, args.target, test_ratio=args.test_ratio, seed=args.seed,
            source=args.latents_root,
        )
        result.extra["sample_fraction"] = float(args.sample_fraction)
        result.extra["sample_seed"] = int(args.sample_seed)
        print(
            f"{args.target}: OLS MSE {result.latent_mse:.6g}, mean-predictor MSE "
            f"{result.random_mse:.6g}, ratio {result.ratio:.2f}x (n={result.n_samples})"
        )
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result.to_dict(), indent=2))
            print(f"wrote {out}")
        return 0

    result = visual_prediction_ratio(
        Z,
        targets,
        args.target,
        source=args.latents_root,
        hidden_layers=args.hidden_layers,
        base_channels=args.base_channels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_schedule=args.lr_schedule,
        test_ratio=args.test_ratio,
        seed=args.seed,
        device=args.device,
        verbose=args.verbose,
    )
    # Stamped on every cell, so two cells can be checked to rest on the same n.
    result.extra["sample_fraction"] = float(args.sample_fraction)
    result.extra["sample_seed"] = int(args.sample_seed)

    print(
        f"{args.target}: latent MSE {result.latent_mse:.6g}, "
        f"random MSE {result.random_mse:.6g}, ratio {result.ratio:.2f}x "
        f"({result.decoder}, {result.decoder_params} params, n={result.n_samples})"
    )
    print(
        f"{args.target}: mean-predictor MSE {result.extra['mean_predictor_mse']:.6g}, "
        f"ratio {result.extra['mean_predictor_ratio']:.2f}x "
        f"(closed form; the random arm's bias is "
        f"{100 * (result.random_mse / result.extra['mean_predictor_mse'] - 1):+.1f}%)"
    )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            json.dump(result.to_dict(), fh, indent=2)
        print(f"wrote {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
