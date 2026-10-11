"""Unit tests for the Retro corpus generator.

Everything except the last test runs without stable-retro or ROMs: the
controller, the action-set gating and the on-disk records are pure functions,
and an in-memory fake emulator stands in for the real one. The point is that a
generated clip must be exactly what stage 2 parses, so the records are fed
straight into :func:`atomic_action.extract.common.load_action_cycles`.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

from atomic_action.data import generate_retro as gr
from atomic_action.extract.common import (
    ACTION_HOLD,
    BUTTON_TO_DESC,
    CYCLE,
    IDLE_FRAMES,
    load_action_cycles,
)


@pytest.fixture(scope="module")
def rows():
    return gr.load_retroact(gr.REPO_ROOT / "configs" / "RetroAct.csv")


@pytest.fixture(scope="module")
def corpus_games():
    return gr.read_games_list(gr.DEFAULT_GAMES_LIST)


# --------------------------------------------------------------------------
# Constants agree with stage 2
# --------------------------------------------------------------------------


def test_cycle_matches_extractor():
    assert gr.CYCLE == CYCLE
    assert gr.IDLE_FRAMES == IDLE_FRAMES
    assert gr.ACTION_FRAMES == ACTION_HOLD
    assert gr.DEFAULT_FRAMES == 4000 and gr.DEFAULT_ROLLOUTS == 20
    assert set(BUTTON_TO_DESC) <= set(gr.ACTION_SLOTS)


def test_noop_is_all_zeros_and_actions_one_hot():
    assert gr.encode_label(gr.NOOP_INDEX) == [0] * 7
    for i in range(1, len(gr.ACTION_SLOTS)):
        vec = gr.encode_label(i)
        assert sum(vec) == 1 and vec[i] == 1


# --------------------------------------------------------------------------
# Game selection and action-set gating
# --------------------------------------------------------------------------


def test_corpus_list_is_the_annotation_selection(rows, corpus_games):
    consoles = Counter(g.rsplit("-", 1)[1] for g in corpus_games)
    assert len(corpus_games) == 193
    assert consoles == {"Nes": 98, "Snes": 63, "Sms": 24, "GameBoy": 7, "Atari2600": 1}
    selected = gr.select_from_retroact(rows)
    # The annotation filter keeps 246 platformers; the corpus is exactly the
    # non-Genesis ones (no Genesis ROMs were imported).
    assert len(selected) == 246
    assert sorted(g for g in selected if not g.endswith("-Genesis")) == sorted(corpus_games)


def test_availability_counts_over_corpus(rows, corpus_games):
    counts = Counter()
    for game in corpus_games:
        for slot, ok in gr.action_availability(rows[game.lower()]).items():
            counts[slot] += ok
    assert counts["RIGHT"] == counts["LEFT"] == counts["ACTION_JUMP"] == 193
    assert counts["DOWN"] == 153
    assert counts["UP"] == 10
    assert counts["ACTION_SECONDARY"] == 139


def test_none_annotation_is_never_drawn(rows):
    row = rows["adventureislandii-nes"]
    assert row["DOWN"].strip().lower() == "none"
    indices, probs = gr.sampling_distribution(gr.action_availability(row))
    assert gr.ACTION_SLOTS.index("DOWN") not in indices
    rng = np.random.RandomState(0)
    drawn = set(gr.controller(2000, rng, indices, probs))
    assert gr.ACTION_SLOTS.index("DOWN") not in drawn


def test_jump_reads_action_primary_column():
    row = {"RIGHT": "right", "LEFT": "left", "UP": "none", "DOWN": "none",
           "ACTION_PRIMARY": "none", "ACTION_SECONDARY": "jump"}
    avail = gr.action_availability(row)
    assert avail["ACTION_JUMP"] is False and avail["ACTION_SECONDARY"] is True
    assert gr.action_availability(None) == {s: True for s in gr.ACTION_SLOTS}


def test_weights_and_probabilities():
    indices, probs = gr.sampling_distribution({s: True for s in gr.ACTION_SLOTS})
    assert gr.NOOP_INDEX not in indices
    assert abs(sum(probs) - 1.0) < 1e-12
    by_name = {gr.ACTION_SLOTS[i]: p for i, p in zip(indices, probs)}
    assert by_name["LEFT"] == pytest.approx(by_name["RIGHT"] / 2)
    record = gr.available_actions_record(indices, probs)
    assert [set(r) for r in record] == [{"index", "name", "weight", "prob"}] * len(indices)
    assert {r["name"]: r["weight"] for r in record}["LEFT"] == 0.5


def test_empty_action_set_falls_back_to_uniform():
    with pytest.warns(UserWarning):
        indices, probs = gr.sampling_distribution({s: False for s in gr.ACTION_SLOTS})
    assert indices == list(range(1, 7)) and probs == pytest.approx([1 / 6] * 6)


def test_expected_class_split_matches_paper(rows, corpus_games):
    """Expected right/left/crouch/jump shares vs. the 31.1/15.2/23.0/30.8 of Table 8."""
    mass = Counter()
    for game in corpus_games:
        indices, probs = gr.sampling_distribution(gr.action_availability(rows[game.lower()]))
        for i, p in zip(indices, probs):
            mass[gr.ACTION_SLOTS[i]] += p
    probed = {s: mass[s] for s in ("RIGHT", "LEFT", "DOWN", "ACTION_JUMP")}
    total = sum(probed.values())
    share = [100 * probed[s] / total for s in ("RIGHT", "LEFT", "DOWN", "ACTION_JUMP")]
    for got, paper in zip(share, (31.1, 15.2, 23.0, 30.8)):
        assert abs(got - paper) < 0.6


def test_button_remap_per_console():
    nes = ["B", None, "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A"]
    snes = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]
    jump, secondary = gr.ACTION_SLOTS.index("ACTION_JUMP"), gr.ACTION_SLOTS.index("ACTION_SECONDARY")

    p = gr.button_patterns(nes, "nes")
    assert p[gr.NOOP_INDEX] == [0] * len(nes)
    assert nes[p[jump].index(1)] == "A" and nes[p[secondary].index(1)] == "B"
    assert nes[p[gr.ACTION_SLOTS.index("RIGHT")].index(1)] == "RIGHT"

    p = gr.button_patterns(snes, "snes")
    assert snes[p[jump].index(1)] == "B" and snes[p[secondary].index(1)] == "Y"

    atari = ["BUTTON", None, "SELECT", "RESET", "UP", "DOWN", "LEFT", "RIGHT"]
    assert atari[gr.button_patterns(atari, "atari2600")[jump].index(1)] == "BUTTON"
    assert gr.platform_of("AdventureIsland-GameBoy") == "gameboy"

    with pytest.raises(ValueError):
        gr.button_patterns(nes, "gamegear")


# --------------------------------------------------------------------------
# Controller, seeding, frames
# --------------------------------------------------------------------------


def test_controller_schedule():
    indices, probs = gr.sampling_distribution({s: True for s in gr.ACTION_SLOTS})
    steps = list(gr.controller(50, np.random.RandomState(1), indices, probs))
    assert len(steps) == 50
    for c in range(10):
        block = steps[5 * c : 5 * c + 5]
        assert block[:4] == [gr.NOOP_INDEX] * 4 and block[4] in indices


def test_seeding_is_stable_and_distinct():
    assert gr.rollout_seed(0, "8Eyes-Nes", 0) == 1088646547
    assert gr.rollout_seed(0, "8Eyes-Nes", 1) == 4275636978
    seeds = {gr.rollout_seed(b, g, r) for b in (0, 1) for g in ("A-Nes", "B-Nes") for r in range(5)}
    assert len(seeds) == 20
    indices, probs = gr.sampling_distribution({s: True for s in gr.ACTION_SLOTS})
    run = lambda: list(gr.controller(500, np.random.RandomState(gr.rollout_seed(3, "X-Nes", 2)), indices, probs))
    assert run() == run()


def test_pad_to_aspect():
    frame = np.full((224, 240, 3), 255, dtype=np.uint8)
    padded = gr.pad_to_aspect(frame, (256, 256))
    assert padded.shape == (240, 240, 3)
    assert padded[:8].max() == 0 and padded[-8:].max() == 0 and padded[8:232].min() == 255
    tall = gr.pad_to_aspect(np.ones((160, 144, 3), dtype=np.uint8), (256, 256))
    assert tall.shape == (160, 160, 3)


def test_preprocess_frame_shape():
    pytest.importorskip("cv2")
    out = gr.preprocess_frame(np.zeros((224, 256, 3), dtype=np.uint8))
    assert out.shape == (256, 256, 3) and out.dtype == np.uint8


# --------------------------------------------------------------------------
# A rollout against a fake emulator, read back by the stage-2 parser
# --------------------------------------------------------------------------


class FakeEnv:
    """Minimal gymnasium-style emulator: 224x240 RGB, terminates on request."""

    def __init__(self, terminate_at=None):
        self.terminate_at = terminate_at
        self.resets = 0
        self.frames = 0
        self.pressed = []

    def reset(self):
        self.resets += 1
        return np.zeros((224, 240, 3), dtype=np.uint8), {}

    def step(self, buttons):
        self.frames += 1
        self.pressed.append(tuple(int(b) for b in buttons))
        done = self.terminate_at is not None and self.frames >= self.terminate_at
        obs = np.full((224, 240, 3), self.frames % 256, dtype=np.uint8)
        return obs, 0.0, done, False, {"score": np.int64(self.frames), "lives": 3}


class ListWriter:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)


def _rollout(env, n_steps, seed=0):
    pytest.importorskip("cv2")
    nes = ["B", None, "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A"]
    indices, probs = gr.sampling_distribution({s: True for s in gr.ACTION_SLOTS})
    writer = ListWriter()
    records = gr.run_rollout(env, n_steps, np.random.RandomState(seed), indices, probs,
                             gr.button_patterns(nes, "nes"), writer)
    return records, writer


def test_rollout_records_parse_as_on_script():
    env = FakeEnv()
    records, writer = _rollout(env, 50)
    assert len(records) == len(writer.frames) == 200 == env.frames
    assert all(r["tgt_id"] == i and r["src_id"] == i - 1 for i, r in enumerate(records))
    assert all(f.shape == (256, 256, 3) for f in writer.frames)

    # extras carry the step's info on the last frame of every 4-frame step.
    assert [bool(r["extras"]) for r in records[:8]] == [False, False, False, True] * 2
    assert records[3]["extras"] == {"score": 4, "lives": 3}

    # Idle frames press nothing on the emulator; held frames press one button.
    for r, pressed in zip(records, env.pressed):
        assert sum(pressed) == sum(r["action"])

    doc = json.loads(json.dumps({
        "available_actions": gr.available_actions_record(
            *gr.sampling_distribution({s: True for s in gr.ACTION_SLOTS})),
        "actions": records,
    }))
    cycles, _, names, violations = load_action_cycles(doc, strict=True)
    assert violations == {} and len(cycles) == 10
    for cycle_num, idx, _desc in cycles:
        assert records[cycle_num * CYCLE + 16]["action"].index(1) == idx
        assert names[idx] == gr.ACTION_SLOTS[idx]


def test_rollout_stops_on_termination_without_reset():
    env = FakeEnv(terminate_at=42)
    records, writer = _rollout(env, 50)
    assert env.resets == 1
    assert len(records) == len(writer.frames) == 42
    # The step cut short still ends on a frame carrying the info dict.
    assert records[-1]["extras"]["score"] == 42


def test_cli_defaults_and_help():
    args = gr.build_parser().parse_args([])
    assert args.rollouts == 20 and args.frames == 4000 and args.fps == 60
    assert gr.build_parser().parse_args(["--steps", "200"]).frames == 200
    with pytest.raises(SystemExit) as exc:
        gr.build_parser().parse_args(["--help"])
    assert exc.value.code == 0


# --------------------------------------------------------------------------
# End to end, only where stable-retro and the ROM are installed
# --------------------------------------------------------------------------


def test_generate_one_game_end_to_end(tmp_path):
    retro = pytest.importorskip("retro")
    game = "8Eyes-Nes"
    try:
        retro.data.get_romfile_path(game, retro.data.Integrations.STABLE)
    except FileNotFoundError:
        pytest.skip(f"{game} ROM not imported")
    assert gr.main(["--games", game, "--rollouts", "1", "--frames", "40",
                    "--out", str(tmp_path)]) == 0

    from atomic_action.extract.check_cycles import main as check_main

    assert check_main(["--data-root", str(tmp_path)]) == 0
