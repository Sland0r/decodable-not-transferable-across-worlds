"""End-to-end smoke tests over synthetic fixtures.

These run every analysis stage on data small enough to finish in seconds, and
assert on the *direction* of each result rather than exact values. The fixtures
are built with game identity as the dominant factor and action as a weak one
(see ``tests/fixtures.py``), which is the structure the paper reports, so a
correct pipeline must reproduce it: game probes beat action probes, and the
entanglement ratio lands above 1.

A test that only checked "no exception" would pass on a pipeline that silently
shuffled its labels. These do not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atomic_action.analysis.entanglement import entanglement_test  # noqa: E402
from atomic_action.analysis.probes import (  # noqa: E402
    build_probe,
    per_game_probe,
    sklearn_multilabel_probe,
    torch_probe,
    train_test_indices,
)
from atomic_action.analysis.structure import (  # noqa: E402
    analyse_structure,
    cumulative_explained_variance,
    fisher_ratios,
)
from atomic_action.data.latents import load_latents  # noqa: E402
from atomic_action.extract.common import (  # noqa: E402
    ACTION_HOLD,
    ACTION_START,
    CYCLE,
    DELTA,
    IDLE_END,
    IDLE_FRAMES,
    build_pairs,
    load_action_cycles,
)
from atomic_action.data.taxonomy import (  # noqa: E402
    P2P_KEYS,
    RETRO_ACTIONS,
    is_multilabel,
    p2p_multi_hot,
)
from fixtures import (  # noqa: E402
    BUTTON_INDEX,
    make_p2p_latents,
    make_retro_latents,
    make_videoflextok_tokens,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

#: Enough optimisation for a planted signal to be recovered, still fast enough
#: for CI. The real runs use the paper's 100 epochs.
FAST_PROBE = dict(epochs=60, batch_size=64)


# --------------------------------------------------------------------------
# Taxonomy
# --------------------------------------------------------------------------


def test_retro_taxonomy_is_four_class():
    assert len(RETRO_ACTIONS) == 4
    assert not is_multilabel("retro")
    assert is_multilabel("p2p")


def test_p2p_multi_hot_marks_none_when_no_key_held():
    assert p2p_multi_hot([])[P2P_KEYS.index("none")] == 1
    vec = p2p_multi_hot(["w", "d"])
    assert vec[P2P_KEYS.index("w")] == 1 and vec[P2P_KEYS.index("d")] == 1
    assert vec[P2P_KEYS.index("none")] == 0


def test_p2p_multi_hot_ignores_unknown_keys():
    assert p2p_multi_hot(["NotAKey"])[P2P_KEYS.index("none")] == 1


# --------------------------------------------------------------------------
# Cycle script — 16 no-op frames + 4 action frames
# --------------------------------------------------------------------------


def _actions_json(one_hots):
    """Wrap a list of per-frame one-hots in the generator's schema."""
    return {
        "available_actions": [
            {"index": BUTTON_INDEX[a], "name": n, "weight": 1.0, "prob": 0.25}
            for a, n in zip(RETRO_ACTIONS, ("RIGHT", "LEFT", "DOWN", "ACTION_JUMP"))
        ],
        "actions": [
            {"src_id": i - 1, "tgt_id": i, "action": v, "extras": {}}
            for i, v in enumerate(one_hots)
        ],
    }


def _clean_cycle(desc="right"):
    """One well-formed cycle: 16 no-ops then 4 frames holding ``desc``."""
    held = [0] * 7
    held[BUTTON_INDEX[desc]] = 1
    return [[0] * 7] * IDLE_FRAMES + [list(held) for _ in range(ACTION_HOLD)]


def test_clean_cycles_survive_and_report_no_violations():
    cycles, _, _, violations = load_action_cycles(
        _actions_json(_clean_cycle("right") + _clean_cycle("jump"))
    )
    assert violations == {}
    assert [c[2] for c in cycles] == ["right", "jump"]


@pytest.mark.parametrize(
    "mutate,reason",
    [
        # a button pressed inside the 16 idle frames
        (lambda f: f.__setitem__(3, [0, 1, 0, 0, 0, 0, 0]), "idle_frame_active"),
        # the button released before the 4 held frames are up
        (lambda f: f.__setitem__(18, [0] * 7), "action_not_held"),
        # the held button changes mid-cycle
        (lambda f: f.__setitem__(18, [0, 0, 1, 0, 0, 0, 0]), "action_not_held"),
        # two buttons at once
        (lambda f: f.__setitem__(16, [0, 1, 1, 0, 0, 0, 0]), "action_not_one_hot"),
        # the whole action window is a no-op
        (lambda f: [f.__setitem__(i, [0] * 7) for i in range(16, 20)],
         "noop_action_frame"),
    ],
)
def test_off_script_cycles_are_dropped_and_tallied(mutate, reason):
    frames = [list(v) for v in _clean_cycle("right") + _clean_cycle("left")]
    mutate(frames)  # breaks the first cycle only

    cycles, _, _, violations = load_action_cycles(_actions_json(frames))
    assert violations == {reason: 1}
    assert [c[2] for c in cycles] == ["left"]  # the intact cycle still lands

    with pytest.raises(ValueError, match=reason):
        load_action_cycles(_actions_json(frames), strict=True)


def test_per_action_rule_spaces_frames_per_action_and_drops_the_cycle_after_a_jump():
    order = ["right", "crouch", "jump", "left"]
    frames = [v for d in order for v in _clean_cycle(d)]
    cycles, _, _, _ = load_action_cycles(_actions_json(frames))

    per_action = build_pairs(cycles, "per_action")
    # The jump target reaches into the next cycle, so "left" is dropped.
    assert [p["desc"] for p in per_action] == ["right", "crouch", "jump"]
    # The spacings the paper states: 7 (right/left), 4 (crouch), 11 (jump).
    spacing = {"right": 7, "left": 7, "crouch": 4, "jump": 11}
    for p in per_action:
        offset = p["tgt_idx"] - p["cycle"] * CYCLE - ACTION_START
        assert offset == DELTA[p["desc"]]
        assert p["src_idx"] == p["cycle"] * CYCLE + IDLE_END
        assert p["tgt_idx"] - p["src_idx"] == spacing[p["desc"]]

    # The fixed rule keeps every cycle at a 4-frame spacing instead.
    fixed = build_pairs(cycles, "fixed")
    assert [p["desc"] for p in fixed] == order
    assert all(p["tgt_idx"] - p["src_idx"] == 4 for p in fixed)


def test_per_action_is_the_default_pair_rule():
    from atomic_action.data.latents import DEFAULT_LATENT_KEY
    from atomic_action.analysis.run import build_parser

    assert DEFAULT_LATENT_KEY == "per_action"
    args = build_parser().parse_args(["--latents", "x", "--model", "m"])
    assert args.latent_key == "per_action"


# --------------------------------------------------------------------------
# Loading — all four on-disk schemas
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,latent_key,head",
    [
        ({}, "fixed", None),
        ({}, "per_action", None),
        ({"nested_head": "align"}, "fixed", "align"),
        ({"nested_head": "align"}, "per_action", "vae"),
        ({"flat": True}, "per_action", None),
    ],
)
def test_loader_handles_every_retro_schema(tmp_path, kwargs, latent_key, head):
    root = make_retro_latents(tmp_path / "dump", n_games=3, clips_per_game=1, **kwargs)
    latents = load_latents(str(root), dataset="retro", latent_key=latent_key, head=head)

    assert len(latents) > 0
    assert latents.dim == 32
    assert len(set(latents.games)) == 3
    assert set(a for a in latents.labelled().actions) <= set(RETRO_ACTIONS)


def test_per_action_rule_yields_fewer_rows_than_fixed(tmp_path):
    root = make_retro_latents(tmp_path / "dump", n_games=2, clips_per_game=1)
    fixed = load_latents(str(root), latent_key="fixed")
    per_action = load_latents(str(root), latent_key="per_action")
    assert len(per_action) < len(fixed)


def test_loader_reads_the_legacy_rule_keys(tmp_path):
    """A dump may store the rules under the legacy keys ``code`` (per_action) and
    ``report`` (fixed)."""
    import torch

    root = make_retro_latents(tmp_path / "dump", n_games=2, clips_per_game=1)
    expected = {
        rule: load_latents(str(root), latent_key=rule) for rule in ("per_action", "fixed")
    }
    for path in root.rglob("latent_actions.pt"):
        data = torch.load(path, weights_only=False)
        data["code"] = data.pop("per_action")
        data["report"] = data.pop("fixed")
        torch.save(data, path)
    for rule, want in expected.items():
        got = load_latents(str(root), latent_key=rule)
        assert np.array_equal(got.Z, want.Z)
        assert got.actions == want.actions


def test_fixed_rule_results_get_their_own_filenames(tmp_path):
    from atomic_action.analysis.run import main as run_main

    dump = make_retro_latents(tmp_path / "dump", n_games=3, clips_per_game=1)
    results = tmp_path / "results"
    common = ["--latents", str(dump), "--model", "m", "--results", str(results),
              "--stages", "probes", "--hidden-layers", "0", "--epochs", "1",
              "--device", "cpu", "--quiet"]
    assert run_main(common) == 0
    assert run_main(common + ["--latent-key", "fixed"]) == 0
    per_action = json.loads((results / "probes" / "retro_m_h0.json").read_text())
    fixed = json.loads((results / "probes" / "retro_m_fixed_h0.json").read_text())
    assert per_action["latent_key"] == "per_action"
    assert fixed["latent_key"] == "fixed"


def test_missing_held_out_list_raises(tmp_path):
    from atomic_action.analysis.splits import resolve_split

    with pytest.raises(FileNotFoundError):
        resolve_split("heldout", ["8Eyes-Nes", "Alien3-Sms"], path=tmp_path / "nope.txt")


def test_held_out_list_matching_no_game_raises(tmp_path):
    from atomic_action.analysis.splits import resolve_split

    listed = tmp_path / "heldout.txt"
    listed.write_text("SomeOtherGame-Nes\n")
    with pytest.raises(ValueError):
        resolve_split("heldout_matched", ["8Eyes-Nes", "Alien3-Sms"], path=listed)


def test_committed_held_out_list_is_the_seeded_draw():
    from atomic_action.analysis.splits import (
        RETRO_GAMES_FILE, TRAIN_GAMES_FILE, held_out_games, read_game_list,
        read_held_out_games,
    )

    corpus = read_game_list(RETRO_GAMES_FILE)
    held = read_held_out_games()
    assert len(corpus) == 193 and len(held) == 39
    assert held_out_games(corpus, frac=0.2, seed=42) == held
    assert read_game_list(TRAIN_GAMES_FILE) == sorted(set(corpus) - set(held))


def test_loader_reads_p2p_multilabel(tmp_path):
    root = make_p2p_latents(tmp_path / "p2p", n_sessions=4, rows_per_session=60)
    latents = load_latents(str(root), dataset="p2p")

    assert latents.is_multilabel
    assert latents.multi_hot.shape[1] == len(P2P_KEYS)
    assert latents.multi_hot.sum() > 0


def test_loader_rejects_mixed_latent_widths(tmp_path):
    """Mixing two extraction runs must fail loudly, not silently truncate."""
    dump = tmp_path / "d"
    make_retro_latents(dump, n_games=1, clips_per_game=1, dim=32)

    narrow = make_retro_latents(tmp_path / "narrow", n_games=1, clips_per_game=1, dim=16)
    source = next(narrow.rglob("latent_actions.pt"))
    target = dump / "retro_othergame-nes_v0.0.0_retro" / "000000" / "000000"
    target.mkdir(parents=True)
    (target / "latent_actions.pt").write_bytes(source.read_bytes())

    with pytest.raises(ValueError, match="inconsistent latent dimensionality"):
        load_latents(str(dump))


def test_loader_errors_helpfully_on_empty_directory(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="stage 2"):
        load_latents(str(tmp_path / "empty"))


def test_truncate_keeps_prefix(tmp_path):
    root = make_retro_latents(tmp_path / "dump", n_games=2, clips_per_game=1, dim=32)
    latents = load_latents(str(root))
    truncated = latents.truncate(8)
    assert truncated.dim == 8
    assert np.allclose(truncated.Z, latents.Z[:, :8])


# --------------------------------------------------------------------------
# Structure — Tables 1, 19, 20
# --------------------------------------------------------------------------


def test_pca_curve_is_monotonic_and_reaches_one():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(500, 16))
    result = cumulative_explained_variance(Z)

    assert np.all(np.diff(result.cumulative_variance) >= -1e-9)
    assert result.cumulative_variance[-1] == pytest.approx(1.0, abs=1e-6)
    assert 1 <= result.components_for_80 <= result.components_for_95 <= result.components_for_99


def test_low_rank_latents_have_low_effective_dimensionality():
    """A 4-dimensional signal in 32 dims must not need many components."""
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(4, 32))
    Z = rng.normal(size=(800, 4)) @ basis + 0.01 * rng.normal(size=(800, 32))

    result = cumulative_explained_variance(Z)
    assert result.components_for_99 <= 5


def test_fisher_is_high_for_separated_classes_and_low_for_noise():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=600)
    Z = rng.normal(size=(600, 4))
    Z[:, 0] += y * 6.0  # strongly class-dependent

    fisher = fisher_ratios(Z, y)
    assert fisher[0] > 1.0
    assert fisher[1:].max() < 0.5


def test_analyse_structure_populates_every_table_field(tmp_path):
    root = make_retro_latents(tmp_path / "dump", n_games=4, clips_per_game=2)
    latents = load_latents(str(root)).labelled()
    result = analyse_structure(
        latents.Z, latents.action_indices(RETRO_ACTIONS), RETRO_ACTIONS, source="test"
    )

    assert set(result.cumulative_at_prefix) == {1, 2, 3, 4}
    assert result.fisher_best_score is not None
    assert result.centroid_distances.shape[0] == len(result.centroid_labels)
    json.dumps(result.to_dict())  # must stay serialisable


# --------------------------------------------------------------------------
# Probes — Tables 2, 12-14
# --------------------------------------------------------------------------


def test_build_probe_depth_matches_paper_naming():
    import torch.nn as nn

    assert isinstance(build_probe(32, 4, 0), nn.Linear)
    mlp1 = build_probe(32, 4, 1)
    assert sum(isinstance(m, nn.Linear) for m in mlp1) == 2
    mlp3 = build_probe(32, 4, 3)
    assert sum(isinstance(m, nn.Linear) for m in mlp3) == 4


def test_split_is_deterministic_and_disjoint():
    a_train, a_test = train_test_indices(100, 0.2, seed=7)
    b_train, b_test = train_test_indices(100, 0.2, seed=7)

    assert np.array_equal(a_train, b_train) and np.array_equal(a_test, b_test)
    assert len(a_test) == 20
    assert not set(a_train) & set(a_test)
    assert len(set(a_train) | set(a_test)) == 100


def test_split_rejects_degenerate_input():
    with pytest.raises(ValueError):
        train_test_indices(1)


def test_probe_recovers_a_learnable_signal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=800)
    Z = rng.normal(scale=0.3, size=(800, 8))
    Z[np.arange(800), y] += 5.0

    # The probe is plain Adam with no schedule, so a separable signal still
    # needs the paper's 100 epochs to be fully fit; fewer under-trains it.
    result = torch_probe(Z, y, hidden_layers=0, epochs=100, batch_size=64, seed=0)
    assert result.accuracy > 0.9
    assert result.mode == "multiclass"


def test_probe_is_at_chance_on_pure_noise():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(600, 8))
    y = rng.integers(0, 4, size=600)

    result = torch_probe(Z, y, hidden_layers=0, epochs=20, seed=0)
    assert result.accuracy < 0.45  # chance is 0.25


def test_game_outscores_action_on_the_fixtures(tmp_path):
    """The paper's central finding, reproduced on synthetic data."""
    root = make_retro_latents(tmp_path / "dump", n_games=6, clips_per_game=2)
    latents = load_latents(str(root)).labelled()
    game_y, _ = latents.game_indices()

    action = torch_probe(
        latents.Z, latents.action_indices(RETRO_ACTIONS), hidden_layers=0, seed=0, **FAST_PROBE
    )
    game = torch_probe(latents.Z, game_y, hidden_layers=0, seed=0, **FAST_PROBE)

    assert game.accuracy > action.accuracy


def test_multilabel_probe_reports_every_table3_metric(tmp_path):
    root = make_p2p_latents(tmp_path / "p2p", n_sessions=4, rows_per_session=80)
    latents = load_latents(str(root), dataset="p2p")

    result = torch_probe(
        latents.Z, latents.multi_hot, hidden_layers=0, multilabel=True,
        key_names=P2P_KEYS, seed=0, **FAST_PROBE,
    )
    for field in ("exact_match", "hamming", "micro_f1", "macro_f1", "per_key_f1", "baseline"):
        assert getattr(result, field) is not None
    assert len(result.per_key_f1) == len(P2P_KEYS)
    assert 0.0 <= result.hamming <= 1.0


def test_sklearn_probe_produces_per_key_f1(tmp_path):
    root = make_p2p_latents(tmp_path / "p2p", n_sessions=4, rows_per_session=80)
    latents = load_latents(str(root), dataset="p2p")

    result = sklearn_multilabel_probe(latents.Z, latents.multi_hot, P2P_KEYS, seed=0)
    assert len(result.per_key_f1) == len(P2P_KEYS)
    assert result.key_names == list(P2P_KEYS)
    assert 0.0 <= result.exact_match <= 1.0


def test_per_game_probe_summarises_mean_and_range(tmp_path):
    root = make_retro_latents(tmp_path / "dump", n_games=5, clips_per_game=2)
    latents = load_latents(str(root)).labelled()

    summary = per_game_probe(
        latents.Z, latents.action_indices(RETRO_ACTIONS), latents.games,
        hidden_layers=0, min_samples=10, seed=0, **FAST_PROBE,
    )
    assert summary.n_games == 5
    assert summary.min_accuracy <= summary.mean_accuracy <= summary.max_accuracy
    json.dumps(summary.to_dict())


# --------------------------------------------------------------------------
# Entanglement — Table 20
# --------------------------------------------------------------------------


def test_entanglement_detects_game_dominance(tmp_path):
    root = make_retro_latents(tmp_path / "dump", n_games=5, clips_per_game=2)
    latents = load_latents(str(root)).labelled()
    game_y, _ = latents.game_indices()

    result = entanglement_test(
        latents.Z, latents.action_indices(RETRO_ACTIONS), game_y, seed=0
    )
    # Fixtures separate games far more than actions, so swapping the game must
    # move the latent further than swapping the action.
    assert result.ratio > 1.0
    assert result.n_pairs_same_action > 0 and result.n_pairs_diff_action > 0


def test_entanglement_detects_action_dominance():
    """The inverted case: a ratio below 1 when action is the dominant factor."""
    rng = np.random.default_rng(0)
    n = 1200
    actions = rng.integers(0, 4, size=n)
    games = rng.integers(0, 5, size=n)
    Z = rng.normal(scale=0.2, size=(n, 8))
    Z[np.arange(n), actions] += 8.0  # action separates strongly, game not at all

    result = entanglement_test(Z, actions, games, seed=0)
    assert result.ratio < 1.0


def test_entanglement_is_seed_stable():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(600, 8))
    a = rng.integers(0, 4, size=600)
    g = rng.integers(0, 4, size=600)

    first = entanglement_test(Z, a, g, seed=11)
    second = entanglement_test(Z, a, g, seed=11)
    assert first.ratio == pytest.approx(second.ratio)


# --------------------------------------------------------------------------
# Visual content prediction — Table 21
# --------------------------------------------------------------------------


def test_sample_fraction_halves_every_game_but_max_samples_drops_whole_games(tmp_path):
    """The two ways of shrinking Table 21's input are not interchangeable.

    ``--max-samples`` stops the file walk, so half the rows means the first half
    of the games and nothing from the rest -- a different dataset, not a smaller
    one. ``--sample-fraction`` thins each clip, so every game survives at the
    same share and the mix of games is the mix the full dump has.
    """
    from atomic_action.analysis.visual import load_frame_pairs

    root = make_retro_latents(
        tmp_path / "dump", n_games=6, clips_per_game=2, cycles_per_clip=40, dim=32
    )

    def games(pairs):
        counts = {}
        for p in pairs:
            game = Path(p.clip_dir).parts[-3]
            counts[game] = counts.get(game, 0) + 1
        return counts

    # The fixed rule keeps every cycle, which makes the expected counts exact.
    Z_full, full = load_frame_pairs(str(root), str(tmp_path / "frames"), latent_key="fixed")
    assert Z_full.shape[0] == len(full) == 6 * 2 * 40
    assert set(games(full).values()) == {80}

    Z_half, half = load_frame_pairs(
        str(root), str(tmp_path / "frames"), sample_fraction=0.5, latent_key="fixed"
    )
    assert Z_half.shape[0] == len(half)
    # Every game halved, none dropped: the distribution is untouched.
    assert games(half) == {g: 40 for g in games(full)}

    _, prefix = load_frame_pairs(
        str(root), str(tmp_path / "frames"), max_samples=len(full) // 2, latent_key="fixed"
    )
    assert len(games(prefix)) < len(games(full))


def test_sample_fraction_is_deterministic_and_independent_of_the_cap(tmp_path):
    from atomic_action.analysis.visual import load_frame_pairs

    root = make_retro_latents(
        tmp_path / "dump", n_games=4, clips_per_game=2, cycles_per_clip=40, dim=32
    )
    frames = str(tmp_path / "frames")

    Z_a, a = load_frame_pairs(str(root), frames, sample_fraction=0.5)
    Z_b, b = load_frame_pairs(str(root), frames, sample_fraction=0.5)
    assert np.array_equal(Z_a, Z_b)
    assert [(p.clip_dir, p.src_idx) for p in a] == [(p.clip_dir, p.src_idx) for p in b]

    # Seeding per clip rather than from one walked stream: capping the walk must
    # not change which rows the surviving clips contribute.
    _, capped = load_frame_pairs(
        str(root), frames, sample_fraction=0.5, max_samples=len(a) // 2
    )
    assert [(p.clip_dir, p.src_idx) for p in capped] == [
        (p.clip_dir, p.src_idx) for p in a[: len(capped)]
    ]

    _, other = load_frame_pairs(str(root), frames, sample_fraction=0.5, sample_seed=7)
    assert [(p.clip_dir, p.src_idx) for p in other] != [
        (p.clip_dir, p.src_idx) for p in a
    ]

    # The subsample must select rows of Z, not just of the pair list.
    Z_full, full = load_frame_pairs(str(root), frames)
    index = {(p.clip_dir, p.src_idx): i for i, p in enumerate(full)}
    for row, pair in zip(Z_a, a):
        assert np.array_equal(row, Z_full[index[(pair.clip_dir, pair.src_idx)]])


# --------------------------------------------------------------------------
# VideoFlexTok dequantisation
# --------------------------------------------------------------------------


def test_fsq_dequantize_is_in_range_and_invertible():
    import torch

    from atomic_action.extract.videoflextok_to_latents import FSQ_LEVELS, fsq_dequantize

    ids = torch.arange(0, int(np.prod(FSQ_LEVELS)), 997, dtype=torch.int64)
    codes = fsq_dequantize(ids)

    assert codes.shape == (ids.shape[0], len(FSQ_LEVELS))
    assert codes.min() >= -1.0 and codes.max() <= 1.0
    # Distinct IDs must map to distinct codes, or the codebook is being collapsed.
    assert len({tuple(row.tolist()) for row in codes}) == ids.shape[0]


def test_videoflextok_conversion_round_trips_into_the_loader(tmp_path):
    import torch

    from atomic_action.extract.videoflextok_to_latents import convert_one, main

    tokens_root = make_videoflextok_tokens(tmp_path / "tokens", n_games=2, clips_per_game=1)
    out_root = tmp_path / "converted"
    assert main(["--src-root", str(tokens_root), "--dst-root", str(out_root)]) == 0

    latents = load_latents(str(out_root), dataset="retro")
    assert latents.dim == 256 * len(
        __import__("atomic_action.extract.videoflextok_to_latents", fromlist=["FSQ_LEVELS"]).FSQ_LEVELS
    )
    assert len(latents.labelled()) > 0

    sample = torch.load(
        next(tokens_root.rglob("latents.pt")), map_location="cpu", weights_only=False
    )
    converted = convert_one(sample)
    # Jump windows are relabelled from noop, since the window is shifted past
    # the button press.
    assert any(a["desc"] == "jump" for a in converted["actions"])


def test_videoflextok_no_dequantize_keeps_token_width(tmp_path):
    from atomic_action.extract.videoflextok_to_latents import main

    tokens_root = make_videoflextok_tokens(tmp_path / "tokens", n_games=1, clips_per_game=1)
    out_root = tmp_path / "raw"
    assert main(["--src-root", str(tokens_root), "--dst-root", str(out_root),
                 "--no-dequantize"]) == 0
    assert load_latents(str(out_root)).dim == 256


def test_videoflextok_tokens_load_without_a_conversion_pass(tmp_path):
    """A stage-1 dump is readable directly, with no ``latent_actions.pt`` on disk.

    Reading the token dump directly avoids writing a second, dequantised copy
    of the whole dump to disk.
    """
    tokens_root = make_videoflextok_tokens(tmp_path / "tokens", n_games=2, clips_per_game=1)
    assert not list(tokens_root.rglob("latent_actions.pt"))

    latents = load_latents(str(tokens_root), dataset="retro")
    assert latents.dim == 1536
    assert len(latents.labelled()) > 0
    assert len(set(latents.games)) == 2


def test_on_the_fly_dequantisation_matches_the_offline_converter(tmp_path):
    """Both routes must produce the same vectors, or results depend on the path taken."""
    from atomic_action.extract.videoflextok_to_latents import main

    tokens_root = make_videoflextok_tokens(tmp_path / "tokens", n_games=2, clips_per_game=1)
    out_root = tmp_path / "converted"
    assert main(["--src-root", str(tokens_root), "--dst-root", str(out_root)]) == 0

    on_the_fly = load_latents(str(tokens_root))
    offline = load_latents(str(out_root))

    assert np.array_equal(on_the_fly.Z, offline.Z)
    assert on_the_fly.actions == offline.actions
    assert on_the_fly.games == offline.games


def test_videoflextok_button_labels_collapse_onto_the_taxonomy(tmp_path):
    """A dump storing raw button names must still yield all four classes.

    Such a dump labels a crouch ``down``; without the alias map that
    class silently disappears and the 4-class problem quietly becomes a 3-class
    one, which no shape check would catch.
    """
    tokens_root = make_videoflextok_tokens(
        tmp_path / "tokens", n_games=1, clips_per_game=1, n_windows=40,
        label_style="buttons",
    )
    labelled = load_latents(str(tokens_root)).labelled()

    assert set(labelled.actions) == set(RETRO_ACTIONS)
    # up / action_secondary are outside the paper's taxonomy and must be dropped,
    # exactly as AdaWorld's "other" rows are.
    assert labelled.dropped > 0


# ---------------------------------------------------------------------------
# The held-out-game split and its complement
# ---------------------------------------------------------------------------


def test_train_complement_is_the_disjoint_rest_of_the_corpus(tmp_path):
    """The matched within-environment probe must be fitted on exactly the games
    the cross-environment probe is fitted on -- no overlap with the held-out 39,
    and none of the 154 dropped.
    """
    from atomic_action.analysis.splits import held_out_games, write_train_games

    corpus = [f"Game{i:03d}-Nes" for i in range(50)]
    held = held_out_games(corpus, frac=0.2, seed=42)
    train = write_train_games(corpus, held, path=tmp_path / "train_games.txt")

    assert set(train).isdisjoint(held)
    assert sorted(set(train) | set(held)) == sorted(corpus)
    assert len(train) == len(corpus) - len(held)
    # Round-trips through the reader the runs actually use, comments and all.
    from atomic_action.analysis.splits import read_game_list

    assert read_game_list(tmp_path / "train_games.txt") == sorted(train)


def test_train_complement_excludes_a_held_out_game_spelled_as_a_dump_id(tmp_path):
    """The two lists are written in different id conventions and the complement
    is taken canonically, or a held-out game re-enters the training set."""
    from atomic_action.analysis.splits import write_train_games

    corpus = ["Alpha-Nes", "Beta-Snes", "Gamma-GameBoy"]
    train = write_train_games(
        corpus, ["retro_beta-snes_v0.0.0_retro"], path=tmp_path / "train.txt"
    )

    assert train == ["Alpha-Nes", "Gamma-GameBoy"]


def test_games_list_accepts_emulator_ids_against_a_dump_of_directory_ids(tmp_path):
    """``--games-list`` guards against a list that matches nothing, and the guard
    has to compare ids the same way ``filter_games`` does.

    The committed lists spell a game ``TestGame00-Nes`` and a dump row carries
    ``retro_testgame00-nes_v0.0.0_retro``. Comparing those literally rejects
    every real run with a message blaming the list.
    """
    from atomic_action.analysis.run import main as run_main

    dump = make_retro_latents(tmp_path / "dump", n_games=3, clips_per_game=1)
    games_list = tmp_path / "subset.txt"
    games_list.write_text("# two of the three\nTestGame00-Nes\nTestGame02-Nes\n")
    results = tmp_path / "results"

    assert run_main([
        "--latents", str(dump), "--dataset", "retro", "--model", "m",
        "--results", str(results), "--stages", "probes", "--hidden-layers", "0",
        "--games-list", str(games_list), "--epochs", "1", "--device", "cpu",
        "--quiet",
    ]) == 0

    payload = json.loads(
        (results / "probes" / "retro_m_h0_gamesubset.json").read_text()
    )
    assert payload["n_games_kept"] == 2
    assert payload["n_games_list"] == 2


def test_matched_cross_split_trains_on_the_within_probes_exact_rows():
    """The two columns of Table 3 have to be one probe read twice.

    ``held_out_indices`` gives the cross-environment probe every row of the
    training games; the within-environment probe it is quoted against is fitted
    on the 80% its own random split leaves. That is a 25% difference in training
    data sitting inside a number the paper reads as the cost of an unseen
    environment. ``held_out_indices_matched`` must select the same rows the
    within run selects -- and in the same order, since minibatch composition
    follows the index order and two different orders are two different fits.
    """
    from atomic_action.analysis.probes import train_test_indices
    from atomic_action.analysis.splits import (
        held_out_indices,
        held_out_indices_matched,
    )

    games = np.array([f"g{i % 20:02d}" for i in range(5000)])
    held = ["g03", "g07", "g11", "g19"]

    # What a dump filtered to the training games, then split at random, gets.
    keep = np.array([g not in set(held) for g in games])
    within_rows = np.nonzero(keep)[0]
    within_train, within_test = train_test_indices(int(keep.sum()), seed=42)

    train_idx, test_idx = held_out_indices_matched(games, held, seed=42)
    full_train, full_test = held_out_indices(games, held)

    # Same rows, same order -- not merely the same count.
    assert np.array_equal(train_idx, within_rows[within_train])
    # The test side is untouched: still every row of every held-out game.
    assert np.array_equal(test_idx, full_test)
    # And it is the 80% subsample, so both columns train on the same number of rows.
    assert train_idx.size == round(0.8 * full_train.size)
    # The within probe's own test rows are not smuggled into training.
    assert not (set(within_rows[within_test].tolist()) & set(train_idx.tolist()))
    assert not set(games[train_idx]) & set(held)


def test_matched_cross_split_and_matched_within_run_report_the_same_n_train(tmp_path):
    """End-to-end, through the CLI both columns actually run through.

    The row-level guarantee above holds only while nothing is dropped between
    the split and the fit: ``torch_probe`` discards rows whose label is negative
    and re-bases the index pair onto the survivors. If that ever fires on one
    side and not the other, the two probes are fitted on different data and the
    only visible symptom is ``n_train``. So assert on ``n_train``.
    """
    from atomic_action.analysis.run import main as run_main
    from atomic_action.analysis.splits import held_out_games

    dump = make_retro_latents(tmp_path / "dump", n_games=10, clips_per_game=1)
    results = tmp_path / "results"
    # The fixture's ids are not Retro games, so the test writes its own held-out
    # list and the complementary --games-list.
    dump_games = [f"retro_testgame{g:02d}-nes_v0.0.0_retro" for g in range(10)]
    held = held_out_games(dump_games, frac=0.2, seed=42)
    heldout_list = tmp_path / "heldout_games.txt"
    heldout_list.write_text("\n".join(held) + "\n")
    games_list = tmp_path / "train_games.txt"
    games_list.write_text("\n".join(g for g in dump_games if g not in held) + "\n")

    common = [
        "--latents", str(dump), "--dataset", "retro", "--model", "m",
        "--results", str(results), "--stages", "probes", "--hidden-layers", "0",
        "--epochs", "1", "--device", "cpu", "--quiet",
        "--heldout-games", str(heldout_list),
    ]
    assert run_main(common + ["--split", "heldout_matched"]) == 0
    assert run_main(common + ["--games-list", str(games_list), "--split", "random"]) == 0

    cross = json.loads(
        (results / "probes" / "retro_m_h0_heldout_matched.json").read_text()
    )
    within = json.loads(
        (results / "probes" / "retro_m_h0_gamesubset.json").read_text()
    )

    assert cross["n_train"] == within["n_train"]
    # Same training rows, different test sets: the within probe is scored on the
    # 20% it held back, the cross probe on every row of the held-out games.
    assert cross["n_test"] != within["n_test"]
    assert cross["n_heldout_games_present"] == len(held)
    assert cross["train_side"].startswith("the 80% subsample")


def test_ols_decoder_recovers_a_linear_target_and_rejects_flow():
    import torch

    from atomic_action.analysis.visual import ols_prediction_ratio

    rng = np.random.default_rng(0)
    Z = rng.normal(size=(500, 6)).astype(np.float32)
    W = rng.normal(size=(6, 12))
    Y = torch.from_numpy((Z @ W + 0.01 * rng.normal(size=(500, 12))).astype(np.float32))

    result = ols_prediction_ratio(Z, Y, "color")
    assert result.decoder == "ols"
    assert result.ratio > 100.0  # near-perfect linear fit vs the mean predictor
    assert result.n_train + result.n_test == 500

    noise = torch.from_numpy(rng.normal(size=(500, 12)).astype(np.float32))
    assert ols_prediction_ratio(Z, noise, "reconst").ratio == pytest.approx(1.0, abs=0.1)

    with pytest.raises(ValueError):
        ols_prediction_ratio(Z, Y, "flow")
