"""Loading extracted latent actions into a single in-memory representation.

Stage 2 of the pipeline writes one ``latent_actions.pt`` per episode, but the
three encoders disagree about what goes inside that file — each extractor
writes the structure its encoder needs:

``adaworld``  ``{action_names, index_to_desc, n_cycles, per_action: {...}, fixed: {...}}``
``olafworld`` ``{..., vae: {per_action, fixed}, align: {per_action, fixed}}``
``videoflextok`` ``{z_mu, actions: [{desc: ...}, ...]}`` (after dequantisation)
``p2p``       ``{z_mu, keyboard_labels, keyboard_keys, mouse_buttons, game_name}``

A VideoFlexTok dump may also be read in its *stage-1* form -- the raw
``latents.pt`` files of FSQ token IDs, before
:mod:`atomic_action.extract.videoflextok_to_latents` has written anything. The
dequantisation is cheap and some token dumps need label-only fixups, so this
module does both in memory rather than requiring a second copy of the dump on
disk; see :func:`read_videoflextok_tokens`.

Every downstream analysis wants the same three things — a latent matrix, an
action label per row, and a game label per row — so this module normalises all
four schemas into :class:`LatentSet` and nothing below it ever branches on the
encoder again.

Two frame-pair rules exist inside the AdaWorld/Olaf-World files (see
:mod:`atomic_action.extract.common`):

``per_action`` (default)
    source-to-target spacing of 11 frames for ``jump``, 7 for ``right``/``left``
    and 4 for ``crouch``; the cycle after a ``jump`` is dropped. Every Retro
    number in the paper's main text uses it.
``fixed``
    a fixed 4-frame spacing for every action; one row per labelled cycle.

A dump may also store them under the legacy keys ``code`` (= ``per_action``)
and ``report`` (= ``fixed``); :func:`rule_block` reads both.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .taxonomy import (
    P2P_KEYS,
    RETRO_BUTTON_TO_ACTION,
    canonical_game_id,
    canonical_retro_action,
    is_retro_action,
    p2p_multi_hot,
)

#: Which nested dict holds the latents, per encoder. Olaf-World exposes both
#: the plain VAE head and the Seq-Delta-REPA aligned head; the paper reports
#: the aligned one, since that is the component Olaf-World actually adds.
OLAFWORLD_HEADS: Tuple[str, ...] = ("align", "vae")

#: The frame-pair rules, and the legacy key each is also accepted under.
PAIR_RULES: Tuple[str, ...] = ("per_action", "fixed")
LEGACY_RULE_KEYS: Dict[str, str] = {"per_action": "code", "fixed": "report"}

DEFAULT_LATENT_KEY = "per_action"


def rule_block(block: dict, latent_key: str) -> Optional[dict]:
    """The ``{z_mu, meta}`` sub-dict for one pair rule, or ``None``.

    Accepts the rule names and their legacy keys.
    """
    for key in (latent_key, LEGACY_RULE_KEYS.get(latent_key)):
        if key is not None and isinstance(block.get(key), dict):
            return block[key]
    return None

#: Datasets whose dumps share the single-label ``{z_mu, actions}`` schema, and
#: the label validator each one uses. ``strict`` guards labels a dump asserts
#: directly (``meta`` records, one-hot vectors); ``lenient`` guards labels
#: recovered from a dump that stored raw button names.
#:
#: Retro deliberately gets two different functions. Its ``meta`` records are
#: written by extractors that already applied
#: :data:`~atomic_action.extract.common.BUTTON_TO_DESC`, so a raw name appearing
#: there means something went wrong upstream and dropping the row is right; a
#: VideoFlexTok token dump labelled by button name has not had it applied, so
#: its labels *must* be collapsed (see
#: :data:`~atomic_action.data.taxonomy.RETRO_BUTTON_NAME_ALIASES`). Collapsing
#: both would quietly change published Retro numbers, so it is not done.
_LABELLERS = {
    "retro": (
        lambda desc: desc if is_retro_action(desc) else None,
        canonical_retro_action,
    ),
}

#: Datasets that are single-label, i.e. read by :func:`_read_single_label_file`.
SINGLE_LABEL_DATASETS: Tuple[str, ...] = ("retro",)

#: Filename written by stage 1 of the VideoFlexTok pipeline. Searched for only
#: when the stage-2 pattern matches nothing, so a converted dump always wins.
TOKENS_PATTERN = "latents.pt"

@dataclass
class LatentSet:
    """A flat table of latent actions with action and game labels.

    Attributes
    ----------
    Z:
        ``(N, D)`` float32 latent matrix.
    actions:
        Length-``N`` list of action names (Retro) or ``None`` entries for rows
        whose label fell outside the taxonomy and were kept only for
        unsupervised analyses.
    games:
        Length-``N`` list of game identifiers, used by the entanglement test
        and by every per-game breakdown.
    multi_hot:
        ``(N, 10)`` int array for P2P only; ``None`` for Retro.
    source:
        Human-readable description of where the data came from, echoed into
        result files so a table can be traced back to a latent dump.
    """

    Z: np.ndarray
    actions: List[Optional[str]]
    games: List[str]
    multi_hot: Optional[np.ndarray] = None
    source: str = ""
    dropped: int = 0
    files: int = 0
    extra: Dict[str, object] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.Z.shape[0])

    @property
    def dim(self) -> int:
        return int(self.Z.shape[1])

    @property
    def is_multilabel(self) -> bool:
        return self.multi_hot is not None

    def labelled(self) -> "LatentSet":
        """Drop rows whose action label is outside the taxonomy.

        Supervised analyses (probes, Fisher, entanglement) need a clean
        label per row; PCA and the embeddings do not and can use every row.
        """
        if self.is_multilabel:
            return self
        keep = np.array([a is not None for a in self.actions], dtype=bool)
        if keep.all():
            return self
        return LatentSet(
            Z=self.Z[keep],
            actions=[a for a, k in zip(self.actions, keep) if k],
            games=[g for g, k in zip(self.games, keep) if k],
            multi_hot=None,
            source=self.source,
            dropped=self.dropped + int((~keep).sum()),
            files=self.files,
            extra=dict(self.extra),
        )

    def filter_games(self, names: Optional[Sequence[str]]) -> "LatentSet":
        """Keep only rows whose game is in ``names`` (``None`` keeps everything).

        Used for the within-environment cell of Q3, which is restricted to the
        154 training games of ``configs/train_games.txt``. The class ordering is
        untouched.

        Ids that no row carries are ignored, matching
        :func:`atomic_action.analysis.splits.held_out_indices`: a list written
        against the full corpus must still apply to a ``--max-files`` dump. An
        empty intersection therefore yields an empty set rather than raising,
        which is the caller's cue to check the two id conventions -- the CLI in
        :mod:`atomic_action.analysis.run` does exactly that before calling here.

        Also valid on a multi-label dump: the multi-hot block is carried through
        the same mask.
        """
        if not names:
            return self
        # Canonical on both sides, for the reason given on
        # :func:`atomic_action.data.taxonomy.canonical_game_id`: the list is
        # written in emulator ids and a dump row carries the directory name.
        wanted = {canonical_game_id(g) for g in names}
        keep = np.array(
            [canonical_game_id(g) in wanted for g in self.games], dtype=bool
        )
        if keep.all():
            return self
        return LatentSet(
            Z=self.Z[keep],
            actions=[a for a, k in zip(self.actions, keep) if k],
            games=[g for g, k in zip(self.games, keep) if k],
            multi_hot=None if self.multi_hot is None else self.multi_hot[keep],
            # The ids themselves would be a hundred-odd names in the middle of a
            # source line; the count is what a result file needs to show that the
            # run was restricted, and which list it was restricted to is recorded
            # by the caller alongside the numbers.
            source=f"{self.source} [games: "
            f"{len({canonical_game_id(g) for g in self.games} & wanted)} of "
            f"{len(set(self.games))}]",
            dropped=self.dropped + int((~keep).sum()),
            files=self.files,
            extra=dict(self.extra),
        )

    def truncate(self, dim: Optional[int]) -> "LatentSet":
        """Keep only the first ``dim`` latent dimensions.

        Used for the VideoFlexTok 32x6 = 192-d condition, which the paper
        reports alongside the full 256x6 = 1536-d latent to show how much of
        the action signal survives truncation.
        """
        if dim is None or dim >= self.Z.shape[1]:
            return self
        out = LatentSet(
            Z=self.Z[:, :dim],
            actions=list(self.actions),
            games=list(self.games),
            multi_hot=self.multi_hot,
            source=f"{self.source} [first {dim} dims]",
            dropped=self.dropped,
            files=self.files,
            extra=dict(self.extra),
        )
        return out

    def by_game(self) -> Dict[str, np.ndarray]:
        """Row indices grouped by game identifier."""
        groups: Dict[str, List[int]] = {}
        for i, g in enumerate(self.games):
            groups.setdefault(g, []).append(i)
        return {g: np.asarray(idx, dtype=np.int64) for g, idx in groups.items()}

    def action_indices(self, classes: Sequence[str]) -> np.ndarray:
        """Integer action labels against a fixed class ordering."""
        lookup = {c: i for i, c in enumerate(classes)}
        return np.asarray(
            [lookup.get(a, -1) for a in self.actions], dtype=np.int64
        )

    def game_indices(self) -> Tuple[np.ndarray, List[str]]:
        """Integer game labels plus the ordered vocabulary that defines them."""
        vocab = sorted(set(self.games))
        lookup = {g: i for i, g in enumerate(vocab)}
        return np.asarray([lookup[g] for g in self.games], dtype=np.int64), vocab

    def summary(self) -> str:
        parts = [
            f"{len(self)} rows",
            f"{self.dim}-d",
            f"{len(set(self.games))} games",
            f"{self.files} files",
        ]
        if not self.is_multilabel:
            n_act = len({a for a in self.actions if a is not None})
            parts.append(f"{n_act} action classes")
        if self.dropped:
            parts.append(f"{self.dropped} dropped")
        return ", ".join(parts)


# --------------------------------------------------------------------------
# Per-file readers
# --------------------------------------------------------------------------


def _game_from_path(path: str, root: str) -> str:
    """Derive a game identifier from the on-disk layout.

    Extraction writes ``<root>/<game>/<seed>/<episode>/latent_actions.pt``, so
    the game is the first path component below the root. Falling back to the
    first component keeps flatter dump layouts loadable.
    """
    rel = os.path.relpath(path, root)
    parts = rel.split(os.sep)
    if len(parts) >= 4:
        return parts[0]
    return parts[0] if parts else "unknown"


def _desc_from_meta(
    entry: object, index_to_desc: Dict[int, str], canon: Callable[[str], Optional[str]]
) -> Optional[str]:
    """Pull a canonical action name out of one ``meta`` record.

    ``canon`` is the dataset's strict validator (see :data:`_LABELLERS`); it
    returns ``None`` for anything outside that dataset's taxonomy, which is how
    a row gets dropped rather than mislabelled.
    """
    if isinstance(entry, dict):
        desc = entry.get("desc")
        if isinstance(desc, str):
            name = canon(desc)
            if name is not None:
                return name
        idx = entry.get("action_index")
        if isinstance(idx, int):
            mapped = index_to_desc.get(idx) or RETRO_BUTTON_TO_ACTION.get(idx)
            if mapped is not None:
                return canon(mapped)
        return None
    if isinstance(entry, str):
        return canon(entry)
    return None


def _actions_from_numeric(
    vec: object, index_to_desc: Dict[int, str], canon: Callable[[str], Optional[str]]
) -> Optional[str]:
    """Decode a one-hot / multi-hot action vector into a single Retro class.

    Retro is single-label by construction (one action is held per cycle), so a
    vector with more than one active entry is ambiguous and gets dropped rather
    than silently assigned to whichever index came first.
    """
    if isinstance(vec, torch.Tensor):
        vec = vec.tolist()
    if not isinstance(vec, (list, tuple)):
        return None
    hot = [i for i, v in enumerate(vec) if float(v) > 0]
    if len(hot) != 1:
        return None
    mapped = index_to_desc.get(hot[0]) or RETRO_BUTTON_TO_ACTION.get(hot[0])
    return canon(mapped) if mapped is not None else None


def is_videoflextok_tokens(data: dict) -> bool:
    """True for a stage-1 VideoFlexTok dump, which holds IDs rather than vectors."""
    return "tokens" in data and "kept_latents" in data


def videoflextok_block(data: dict, latent_frame: Optional[int] = None) -> Optional[dict]:
    """Dequantise one stage-1 token file into the flat ``{z_mu, actions}`` block.

    This is the same ``convert_one`` the offline converter calls, so reading a
    token dump directly and reading a converted one give bit-identical vectors
    -- which is what makes skipping the conversion pass safe rather than merely
    convenient. :mod:`atomic_action.analysis.visual` needs the block too, for
    the ``src_idx``/``tgt_idx`` of each row, so it lives here rather than
    inside the reader below.

    ``latent_frame`` overrides which retained latent frame becomes ``z_mu``; see
    :func:`~atomic_action.extract.videoflextok_to_latents.convert_one`. Passing
    ``PREV_LATENT`` here is how the null-transition control is read, and it is
    a load-time choice rather than a second dump: the tokens for both frames are
    already in the same file.
    """
    from ..extract.videoflextok_to_latents import ACTION_LATENT, convert_one

    return convert_one(
        data, latent_frame=ACTION_LATENT if latent_frame is None else latent_frame
    )


def read_videoflextok_tokens(
    data: dict,
    canon: Callable[[str], Optional[str]] = canonical_retro_action,
    latent_frame: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], List[Optional[str]]]:
    """Read ``(Z, action_names)`` straight out of a stage-1 token file.

    The labels are collapsed through
    :func:`~atomic_action.data.taxonomy.canonical_retro_action` here and nowhere
    else. A dump that stores raw button names labels a crouch ``down``, which
    :func:`is_retro_action` rejects -- silently costing the entire class instead
    of raising.
    """
    converted = videoflextok_block(data, latent_frame=latent_frame)
    if converted is None:
        return None, []

    Z = converted["z_mu"].detach().cpu().numpy().astype(np.float32, copy=False)
    actions: List[Optional[str]] = [
        canon(str(a.get("desc") or "")) for a in converted.get("actions") or []
    ]
    actions += [None] * (Z.shape[0] - len(actions))
    return Z, actions[: Z.shape[0]]


def _read_single_label_file(
    data: dict,
    latent_key: str,
    head: Optional[str],
    dataset: str = "retro",
    vft_latent_frame: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], List[Optional[str]]]:
    """Extract ``(Z, action_names)`` from one single-label ``latent_actions.pt``.

    One latent per row, one class name per row; ``dataset`` selects which
    taxonomy validates the name.
    """
    strict, lenient = _LABELLERS[dataset]
    if is_videoflextok_tokens(data):
        return read_videoflextok_tokens(data, lenient, latent_frame=vft_latent_frame)
    if vft_latent_frame is not None:
        raise ValueError(
            "vft_latent_frame only applies to a VideoFlexTok token dump, and this "
            "file holds no tokens. Point --latents at the token dump itself."
        )

    index_to_desc = {
        int(k): v for k, v in (data.get("index_to_desc") or {}).items()
    }

    # Olaf-World nests the two heads above the selection rule.
    block = data
    if head is not None and head in data:
        block = data[head]
    else:
        for candidate in OLAFWORLD_HEADS:
            if candidate in data and isinstance(data[candidate], dict):
                block = data[candidate]
                break

    # AdaWorld/Olaf-World: {per_action: {z_mu, meta}, fixed: {z_mu, meta}}.
    sub = rule_block(block, latent_key)
    if sub is not None:
        z = sub.get("z_mu")
        meta = sub.get("meta") or []
        if z is None:
            return None, []
        Z = z.detach().cpu().numpy().astype(np.float32, copy=False)
        actions = [_desc_from_meta(m, index_to_desc, strict) for m in meta]
        actions += [None] * (Z.shape[0] - len(actions))
        return Z, actions[: Z.shape[0]]

    # Flat format: {z_mu, actions}, as written by the VideoFlexTok converter.
    z = block.get("z_mu")
    if z is None:
        return None, []
    Z = z.detach().cpu().numpy().astype(np.float32, copy=False)

    raw = block.get("actions") or data.get("actions") or []
    if len(raw) == 1 and isinstance(raw[0], (list, tuple)) and len(raw[0]) == Z.shape[0]:
        raw = list(raw[0])

    actions: List[Optional[str]] = []
    for entry in raw:
        if isinstance(entry, (dict, str)):
            actions.append(_desc_from_meta(entry, index_to_desc, strict))
        else:
            actions.append(_actions_from_numeric(entry, index_to_desc, strict))
    actions += [None] * (Z.shape[0] - len(actions))
    return Z, actions[: Z.shape[0]]


def _read_p2p_file(data: dict) -> Tuple[Optional[np.ndarray], np.ndarray, str]:
    """Extract ``(Z, multi_hot, game)`` from one P2P ``latent_actions.pt``."""
    z = data.get("z_mu")
    if z is None:
        return None, np.zeros((0, len(P2P_KEYS)), dtype=np.int8), "unknown"
    Z = z.detach().cpu().numpy().astype(np.float32, copy=False)

    kb = data.get("keyboard_labels")
    keys = list(data.get("keyboard_keys") or P2P_KEYS)
    rows = []
    if kb is not None:
        kb = kb.detach().cpu().numpy() if isinstance(kb, torch.Tensor) else np.asarray(kb)
        for i in range(kb.shape[0]):
            pressed = [k for k, v in zip(keys, kb[i]) if v == 1]
            rows.append(p2p_multi_hot(pressed))
    while len(rows) < Z.shape[0]:
        rows.append(p2p_multi_hot([]))
    multi_hot = np.asarray(rows[: Z.shape[0]], dtype=np.int8)
    return Z, multi_hot, str(data.get("game_name") or "unknown")


# --------------------------------------------------------------------------
# Directory-level loader
# --------------------------------------------------------------------------


def load_latents(
    root: str,
    dataset: str = "retro",
    latent_key: str = DEFAULT_LATENT_KEY,
    head: Optional[str] = None,
    pattern: str = "latent_actions.pt",
    max_files: Optional[int] = None,
    max_rows_per_file: Optional[int] = None,
    vft_latent_frame: Optional[int] = None,
) -> LatentSet:
    """Load every latent file under ``root`` into one :class:`LatentSet`.

    Parameters
    ----------
    root:
        Directory produced by stage 2, searched recursively.
    dataset:
        ``"retro"`` (single-label, 4 classes) or ``"p2p"`` (multi-label, 10
        keys).
    latent_key:
        ``"per_action"`` or ``"fixed"``; see the module docstring. Ignored for
        dumps without a rule split (VideoFlexTok, P2P).
    head:
        For Olaf-World, ``"align"`` (default, the Seq-Delta-REPA head the paper
        reports) or ``"vae"``.
    max_files, max_rows_per_file:
        Subsampling hooks used by the smoke tests and by quick sanity runs.
    vft_latent_frame:
        For a VideoFlexTok *token* dump only: which retained latent frame to read
        as ``z_mu``. ``None`` keeps the action-block latent every published
        number is computed from; ``1`` reads the pre-action latent, which is the
        null-transition control.
    """
    if dataset != "p2p" and dataset not in SINGLE_LABEL_DATASETS:
        allowed = ", ".join(repr(d) for d in ("p2p",) + SINGLE_LABEL_DATASETS)
        raise ValueError(f"dataset must be one of {allowed}, got {dataset!r}")

    files = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    if not files and pattern != TOKENS_PATTERN:
        # No converted dump here; a raw VideoFlexTok token dump is readable
        # directly (see read_videoflextok_tokens), so try that before giving up.
        files = sorted(
            glob.glob(os.path.join(root, "**", TOKENS_PATTERN), recursive=True)
        )
    if not files:
        raise FileNotFoundError(
            f"no {pattern!r} or {TOKENS_PATTERN!r} files under {root!r}. "
            "Did stage 2 (extraction) run?"
        )
    if max_files is not None:
        files = files[:max_files]

    Z_parts: List[np.ndarray] = []
    actions: List[Optional[str]] = []
    games: List[str] = []
    hot_parts: List[np.ndarray] = []
    n_dropped = 0
    n_read = 0

    for path in files:
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            # A truncated file from an interrupted extraction run should not
            # abort a multi-hour analysis; it is counted and skipped.
            n_dropped += 1
            continue
        if not isinstance(data, dict):
            n_dropped += 1
            continue

        if dataset == "p2p":
            Z, hot, game = _read_p2p_file(data)
            if Z is None or Z.shape[0] == 0:
                n_dropped += 1
                continue
            if max_rows_per_file is not None:
                Z, hot = Z[:max_rows_per_file], hot[:max_rows_per_file]
            Z_parts.append(Z)
            hot_parts.append(hot)
            games.extend([game] * Z.shape[0])
        else:
            Z, acts = _read_single_label_file(
                data,
                latent_key=latent_key,
                head=head,
                dataset=dataset,
                vft_latent_frame=vft_latent_frame,
            )
            if Z is None or Z.shape[0] == 0:
                n_dropped += 1
                continue
            if max_rows_per_file is not None:
                Z, acts = Z[:max_rows_per_file], acts[:max_rows_per_file]
            game = str(data.get("game") or "") or _game_from_path(path, root)
            Z_parts.append(Z)
            actions.extend(acts)
            games.extend([game] * Z.shape[0])
        n_read += 1

    if not Z_parts:
        raise RuntimeError(
            f"found {len(files)} candidate files under {root!r} but none held usable "
            f"latents (dataset={dataset!r}, latent_key={latent_key!r})."
        )

    widths = {p.shape[1] for p in Z_parts}
    if len(widths) > 1:
        raise ValueError(
            f"inconsistent latent dimensionality across files under {root!r}: {sorted(widths)}. "
            "This usually means two extraction runs with different settings were mixed."
        )

    Z_all = np.concatenate(Z_parts, axis=0)
    multi_hot = np.concatenate(hot_parts, axis=0) if hot_parts else None
    if multi_hot is not None:
        actions = [None] * Z_all.shape[0]

    return LatentSet(
        Z=Z_all,
        actions=actions,
        games=games,
        multi_hot=multi_hot,
        source=f"{root} (dataset={dataset}, latent_key={latent_key}"
        + (f", head={head}" if head else "")
        + (f", vft_latent_frame={vft_latent_frame}" if vft_latent_frame is not None else "")
        + ")",
        dropped=n_dropped,
        files=n_read,
    )
