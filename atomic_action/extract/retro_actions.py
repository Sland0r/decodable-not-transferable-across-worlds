"""Raw emulator buttons -> the per-game semantic action names.

The Retro generator records what button was pressed (``RIGHT``, ``ACTION_JUMP``,
...), not what it *does*: ``DOWN`` is a crouch in one game and a duck-and-slide
in another, and ``ACTION_JUMP`` is not a jump everywhere. The mapping from
button to meaning is per game and lives in ``RetroAct.csv``.

The AdaWorld and Olaf-World extractors do not need this -- they key their offset
table on the button name directly (see
:data:`atomic_action.extract.common.BUTTON_TO_DESC`) -- but the VideoFlexTok
tokenizer anchors its windows on *semantic* actions, so it resolves labels
through this module. Keeping it dependency-free (csv/json/pathlib only) means
the window logic can be unit-tested without a GPU or a model.

The only naming quirk, inherited from the generator's ``GameData``, is that the
runtime button ``ACTION_JUMP`` is stored in the CSV's ``ACTION_PRIMARY`` column.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Set

#: Actions the tokenizer anchors windows on. A free-text CSV value containing
#: one of these tokens is canonicalised to it, so "crouch look-d" still anchors.
#: These are the same four classes as
#: :data:`atomic_action.data.taxonomy.RETRO_ACTIONS`, restated here to keep this
#: module importable with no package dependencies.
REQUIRED_ACTIONS: Set[str] = {"right", "left", "crouch", "jump"}

#: Runtime button name -> RetroAct column. Only the primary action differs.
COLUMN_FOR_ACTION: Dict[str, str] = {"ACTION_JUMP": "ACTION_PRIMARY"}


def normalize_game_name(name: str) -> str:
    return name.strip().lower()


def load_retroact(csv_path) -> Dict[str, dict]:
    """``normalized game name -> {column: semantic value}`` from RetroAct.csv."""
    rows: Dict[str, dict] = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            game = row.get("game")
            if game:
                rows[normalize_game_name(game)] = row
    return rows


def resolve_game_name(clip_path: Path, dataset_root: Path) -> str:
    """Read the game's ``info.json``, which sits one level below the root."""
    game_dir = Path(dataset_root) / Path(clip_path).relative_to(dataset_root).parts[0]
    with open(game_dir / "info.json") as fh:
        return json.load(fh)["info"]["game"]


def canonicalize(semantic_value: str) -> str:
    """Collapse a free-text CSV value to a single action token.

    Prefers a :data:`REQUIRED_ACTIONS` token wherever one appears ("crouch
    look-d" -> "crouch", "jump backward" -> "jump"); otherwise the first token is
    kept so the label is at least stable per game.
    """
    tokens = semantic_value.split()
    for token in tokens:
        if token in REQUIRED_ACTIONS:
            return token
    return tokens[0] if tokens else "noop"


def build_idx_to_semantic(
    available_actions: Optional[Sequence[dict]], retroact_row: dict
) -> Dict[int, str]:
    """One-hot position -> canonical semantic name, for one game."""
    idx_to_semantic: Dict[int, str] = {}
    for entry in available_actions or []:
        raw = entry["name"]
        column = COLUMN_FOR_ACTION.get(raw, raw)
        value = retroact_row.get(column)
        idx_to_semantic[entry["index"]] = canonicalize(value) if value else "unknown"
    return idx_to_semantic


def annotate_actions(all_actions: Iterable[dict], idx_to_semantic: Dict[int, str]) -> None:
    """Set ``action_name`` in place on every action record (all-zero = noop)."""
    for action in all_actions:
        nonzero = [i for i, v in enumerate(action["action"]) if v]
        action["action_name"] = (
            idx_to_semantic.get(nonzero[0], "unknown") if nonzero else "noop"
        )
