"""Action label taxonomies for the evaluation datasets.

The paper evaluates on two datasets whose label structure is fundamentally
different, and almost every downstream analysis branches on that difference:

* **Retro** (ours) — single-label, 4 classes, chance = 25%.
* **P2P** — multi-label over 10 keyboard keys, since a player can hold several
  keys at once. ``none`` is a real class here (no key pressed at all).

Keeping every taxonomy in one place means the probes, the entanglement test
and the figures all agree on class order, which is what makes the per-key rows
of Table 14 (``tab:perkey``) line up between runs.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# Retro
# --------------------------------------------------------------------------

#: The 4 action classes of the Retro dataset, in the order used for every
#: confusion matrix and per-class report. Chance accuracy is 1/4 = 25%.
RETRO_ACTIONS: Tuple[str, ...] = ("right", "left", "crouch", "jump")


#: The Retro corpus carries a game under two spellings that never meet by
#: accident. ``configs/retro_games.txt``, ``configs/train_games.txt``,
#: ``configs/heldout_games.txt`` and ``configs/RetroAct.csv`` all use the
#: emulator's id -- ``8Eyes-Nes``. The latent dumps carry the *directory* the
#: clips were generated into -- ``retro_8eyes-nes_v0.0.0_retro`` -- because
#: :func:`atomic_action.data.latents.load_latents` names a row's game after the
#: folder it read. The two are a bijection over all 193 games, but a plain
#: string comparison between them matches nothing.
#:
#: A list that silently matches no game would make ``filter_games`` keep zero
#: rows, or a held-out split hold out nothing, so every id comparison goes
#: through :func:`canonical_game_id`.
_RETRO_DIR_ID = re.compile(r"^retro_(?P<slug>.+?)_v[\d.]+_retro$")


def canonical_game_id(game: str) -> str:
    """The form two Retro game ids can be compared in.

    ``retro_8eyes-nes_v0.0.0_retro`` and ``8Eyes-Nes`` both give ``8eyes-nes``.
    Anything that is not a Retro dump directory name -- a P2P game like
    ``blade-ball`` -- is returned lowercased and otherwise
    untouched, so the same function is safe to apply corpus-wide.
    """
    text = str(game).strip()
    match = _RETRO_DIR_ID.match(text)
    if match:
        text = match.group("slug")
    return text.lower()

RETRO_ACTION_TO_INDEX: Dict[str, int] = {a: i for i, a in enumerate(RETRO_ACTIONS)}

#: Emulator button index -> canonical action name. This mirrors the
#: ``index_to_desc`` dict that the extraction scripts embed in every
#: ``latent_actions.pt``; it is repeated here so that analysis code can run
#: against latent dumps that omit it.
RETRO_BUTTON_TO_ACTION: Dict[int, str] = {
    1: "right",
    2: "left",
    4: "crouch",
    5: "jump",
}

#: Labels a dump may carry that are not part of the paper's
#: 4-class problem. Rows carrying these are dropped by :func:`is_retro_action`.
RETRO_IGNORED_LABELS: Tuple[str, ...] = ("noop", "none", "other", "unknown", "")

#: Raw emulator button names (lowercased) that a dump may store in place of
#: the canonical action name. A VideoFlexTok token dump labelled by button
#: rather than through RetroAct marks its windows this way -- ``down`` rather
#: than ``crouch`` -- because no
#: :data:`atomic_action.extract.common.BUTTON_TO_DESC` collapse was applied,
#: which is the one the AdaWorld and Olaf-World extractors bake into their
#: files. Applying it here instead puts all three encoders on the same four
#: classes. Buttons with no entry (``up``, ``action_secondary``, ...) fall
#: through to :func:`is_retro_action` and are dropped, exactly as ``other`` is.
RETRO_BUTTON_NAME_ALIASES: Dict[str, str] = {
    "down": "crouch",
    "action_jump": "jump",
    "action_primary": "jump",
}


def is_retro_action(desc: str) -> bool:
    """True if ``desc`` is one of the paper's 4 Retro action classes."""
    return desc in RETRO_ACTION_TO_INDEX


def canonical_retro_action(desc: str) -> Optional[str]:
    """Collapse a possibly-raw label to one of :data:`RETRO_ACTIONS`, else ``None``.

    Canonical labels pass straight through, so this is a no-op on the AdaWorld
    and Olaf-World dumps; it only bites on dumps that store button names.
    """
    name = RETRO_BUTTON_NAME_ALIASES.get(desc, desc)
    return name if is_retro_action(name) else None


# --------------------------------------------------------------------------
# P2P
# --------------------------------------------------------------------------

#: The 10 keyboard keys annotated in Open Pixels2Play, ordered by frequency in
#: the subset used by the paper. Table 14 reports per-key F1 in this order, so
#: changing it changes the row order of that table.
P2P_KEYS: Tuple[str, ...] = (
    "w",
    "d",
    "a",
    "none",
    "LeftArrow",
    "RightArrow",
    "s",
    "LeftShift",
    "UpArrow",
    "f",
)

P2P_KEY_TO_INDEX: Dict[str, int] = {k: i for i, k in enumerate(P2P_KEYS)}

#: ``w`` is held on 42.8% of samples (Table 7, ``tab:p2p_keys``) while the
#: rarest keys sit near zero F1 (Table 14); that imbalance is why macro-F1 sits
#: far below micro-F1 in Table 2.
P2P_DOMINANT_KEY = "w"

#: Emitted when a frame pair has no key held. Unlike Retro's ``noop``, this is
#: a class the probe is scored on (see Table 14).
P2P_NULL_KEY = "none"


def p2p_multi_hot(pressed: Sequence[str]) -> List[int]:
    """Encode a set of held keys as a multi-hot vector over :data:`P2P_KEYS`.

    Keys outside the taxonomy are ignored. An empty (or fully out-of-taxonomy)
    set is encoded as ``none``, matching how the annotations mark idle frames.
    """
    vec = [0] * len(P2P_KEYS)
    hit = False
    for key in pressed:
        idx = P2P_KEY_TO_INDEX.get(key)
        if idx is not None and key != P2P_NULL_KEY:
            vec[idx] = 1
            hit = True
    if not hit:
        vec[P2P_KEY_TO_INDEX[P2P_NULL_KEY]] = 1
    return vec


# --------------------------------------------------------------------------
# Dataset registry
# --------------------------------------------------------------------------

#: ``dataset name -> (is_multilabel, class names, chance level)``.
#: Chance for Retro is uniform over 4 classes. For P2P the trivial reference
#: is the always-predict-majority per-label accuracy (``ProbeResult.baseline``),
#: which is computed from the data rather than fixed here.
DATASETS: Dict[str, dict] = {
    "retro": {
        "multilabel": False,
        "classes": RETRO_ACTIONS,
        "chance": 1.0 / len(RETRO_ACTIONS),
    },
    "p2p": {
        "multilabel": True,
        "classes": P2P_KEYS,
        "chance": None,
    },
}


def classes_for(dataset: str) -> Tuple[str, ...]:
    """Class names for ``dataset``, raising a helpful error on typos."""
    try:
        return tuple(DATASETS[dataset]["classes"])
    except KeyError:
        raise KeyError(
            f"unknown dataset {dataset!r}; expected one of {sorted(DATASETS)}"
        ) from None


def is_multilabel(dataset: str) -> bool:
    """True if ``dataset`` uses multi-label (rather than multiclass) targets."""
    try:
        return bool(DATASETS[dataset]["multilabel"])
    except KeyError:
        raise KeyError(
            f"unknown dataset {dataset!r}; expected one of {sorted(DATASETS)}"
        ) from None
