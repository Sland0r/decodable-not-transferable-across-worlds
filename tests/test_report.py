"""Tests for path resolution, table rendering and the SAE model.

The table renderer is the last thing that runs in a reproduction, so a bug here
silently corrupts the deliverable. These tests pin the two behaviours that
matter most: a partial results tree must still render, and the published-value
comparison must actually flag a mismatch rather than always printing `ok`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atomic_action.config import CONFIG_FILE, Paths, load_paths  # noqa: E402
from atomic_action.report import paper_values as pv  # noqa: E402
from atomic_action.report.tables import (  # noqa: E402
    ALL_TABLES,
    MISSING,
    ResultStore,
    comparison_report,
    parse_tables,
    render,
)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_local_paths_yaml(monkeypatch, tmp_path):
    """Hide any real ``configs/paths.yaml``.

    ``load_paths`` reads :data:`CONFIG_FILE` from disk, so on a machine that has
    one these tests would assert against that machine's own paths instead of
    the resolution order they are meant to pin.
    """
    monkeypatch.setattr(
        "atomic_action.config.CONFIG_FILE", tmp_path / "absent" / CONFIG_FILE.name
    )


def test_cli_override_beats_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMIC_ACTION_LATENTS_ROOT", str(tmp_path / "from_env"))
    paths = load_paths({"latents_root": str(tmp_path / "from_cli")})
    assert paths.latents_root == tmp_path / "from_cli"


def test_environment_beats_default(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMIC_ACTION_RESULTS_ROOT", str(tmp_path / "env"))
    assert load_paths().results_root == tmp_path / "env"


def test_unset_override_does_not_shadow_default(monkeypatch):
    monkeypatch.delenv("ATOMIC_ACTION_LATENTS_ROOT", raising=False)
    # argparse hands us None for flags the user did not pass; that must fall
    # through to the default rather than becoming Path("None").
    assert load_paths({"latents_root": None}).latents_root == Paths().latents_root


def test_derived_dump_paths_follow_latents_root(tmp_path):
    paths = load_paths({"latents_root": str(tmp_path)})
    assert paths.retro_adaworld == tmp_path / "retro_adaworld"
    assert paths.p2p_olafworld == tmp_path / "p2p_olafworld"


def test_describe_marks_existing_paths(tmp_path):
    text = load_paths({"results_root": str(tmp_path)}).describe()
    assert "results_root" in text and "[ok " in text


# --------------------------------------------------------------------------
# Published reference values
# --------------------------------------------------------------------------


def test_check_within_flags_a_real_mismatch():
    assert pv.check_within("accuracy_pct", 45.9, 45.1) is True
    assert pv.check_within("accuracy_pct", 60.0, 45.1) is False


def test_check_within_returns_none_for_missing_values():
    assert pv.check_within("accuracy_pct", None, 45.1) is None
    assert pv.check_within("accuracy_pct", 45.1, None) is None
    assert pv.check_within("no_such_metric", 1.0, 1.0) is None


def test_relative_tolerance_scales_with_magnitude():
    assert pv.check_within("visual_ratio", 11.0, 10.3) is True
    assert pv.check_within("visual_ratio", 2.5, 1.7) is False


def test_published_values_cover_the_camera_ready():
    """21 tables and 10 figures, with the labels the LaTeX source uses."""
    assert sorted(pv.LABELS.values()) == list(range(1, 22))
    assert set(pv.TABLES) == set(range(1, 22)) - {9}
    assert sorted(pv.FIGURE_LABELS.values()) == list(range(1, 11))
    for number, table in pv.TABLES.items():
        assert pv.LABELS[table["label"]] == number
        for row, cols in table["rows"].items():
            assert set(cols) <= set(table["columns"]), (number, row)
    # Cumulative variance must be non-decreasing.
    for row, cols in pv.TABLES[19]["rows"].items():
        values = [cols[c] for c in pv.TABLES[19]["columns"]]
        assert all(b >= a for a, b in zip(values, values[1:])), row


def test_every_paper_fisher_score_is_below_one():
    """No single latent coordinate separates the action classes."""
    for value in pv.TABLES[20]["rows"]["Fisher"].values():
        assert value < 1.0


def test_every_table_has_a_renderer_and_parses_by_label():
    assert ALL_TABLES == tuple(range(1, 22))
    assert parse_tables(["tab:crossgame", "21"]) == [3, 21]
    with pytest.raises(SystemExit):
        parse_tables(["99"])


# --------------------------------------------------------------------------
# Table rendering
# --------------------------------------------------------------------------


def _write(root: Path, *parts: str, payload: dict) -> None:
    path = root.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def test_renders_every_table_from_an_empty_results_tree(tmp_path):
    """A reproduction that has not run yet must still produce a readable report."""
    rs = ResultStore(tmp_path)
    tables = [render(n, rs) for n in ALL_TABLES]
    markdown = "\n".join(t.to_markdown() for t in tables)
    assert MISSING in markdown
    assert "tab:present" in markdown and "tab:visual" in markdown
    assert "| all | | 0 | 0 |" in comparison_report(tables)


def test_q3_table_reads_one_fit_and_marks_agreement_and_disagreement(tmp_path):
    for h, (within, cross) in {0: (0.453, 0.422), 2: (0.90, 0.408)}.items():
        _write(tmp_path, "probes", f"retro_adaworld_h{h}_gamesubset.json",
               payload={"accuracy": within, "n_train": 10, "n_games_kept": 154})
        _write(tmp_path, "probes", f"retro_adaworld_h{h}_heldout_matched.json",
               payload={"accuracy": cross, "n_train": 10, "n_heldout_games_present": 39})
    table = render(3, ResultStore(tmp_path))
    markdown = table.to_markdown()
    assert "45.3 (45.3) ok" in markdown
    assert "-3.1 (-3.0) ok" in markdown
    assert "90.0 (71.1) X" in markdown        # far from the published MLP-2 cell
    assert "- (82.6)" in markdown             # VideoFlexTok was not run
    assert table.counts() == (4, 2, 12)   # the MLP-2 delta is off too
    assert not table.notes                    # same n_train: one fit


def test_q3_notes_flag_two_different_fits(tmp_path):
    _write(tmp_path, "probes", "retro_olafworld_h0_gamesubset.json",
           payload={"accuracy": 0.5, "n_train": 10})
    _write(tmp_path, "probes", "retro_olafworld_h0_heldout_matched.json",
           payload={"accuracy": 0.45, "n_train": 12})
    notes = render(3, ResultStore(tmp_path)).notes
    assert any("not one fit" in n for n in notes)


def test_pair_rule_table_is_held_out_minus_random(tmp_path):
    _write(tmp_path, "probes", "retro_adaworld_fixed_h0.json", payload={"accuracy": 0.40})
    _write(tmp_path, "probes", "retro_adaworld_fixed_h0_heldout.json",
           payload={"accuracy": 0.38})
    cell = render(6, ResultStore(tmp_path)).cells[0][0]
    assert cell.row == "AdaWorld, fixed" and cell.column == "linear"
    assert cell.reproduced == pytest.approx(-2.0)
    assert cell.ok is True                    # published -2.03


def test_no_compare_omits_the_published_values(tmp_path):
    markdown = render(19, ResultStore(tmp_path)).to_markdown(compare=False)
    assert "(62.6)" not in markdown


def test_latex_escapes_special_characters(tmp_path):
    latex = render(1, ResultStore(tmp_path)).to_latex()
    assert r"99\%" in latex
    assert latex.count("\\begin{tabular}") == 1


def test_result_store_tolerates_corrupt_json(tmp_path):
    path = tmp_path / "structure" / "retro_adaworld.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not valid json")
    assert ResultStore(tmp_path).structure("retro_adaworld") is None


def test_recipes_cover_every_artifact_and_resolve():
    from atomic_action.reproduce import ARTIFACTS, STATIC, STEPS, resolve

    expected = {f"table-{n}" for n in range(1, 22)} | {f"fig-{n}" for n in range(1, 11)}
    assert set(ARTIFACTS) == expected
    for name, steps in ARTIFACTS.items():
        assert steps or name in STATIC, name
        for step in steps:
            assert step in STEPS, (name, step)
    chain = [s.name for s in resolve(["table-3"])]
    # Dependencies come first, and the tables are rendered last.
    assert chain.index("generate-retro") < chain.index("extract-retro-adaworld")
    assert chain.index("extract-retro-adaworld") < chain.index("q3-cross-adaworld")
    assert chain[-1] == "render-tables"
    assert len({s.name for s in resolve(["all"])}) == len(STEPS)


def test_recipes_encode_the_paper_protocol():
    from atomic_action.reproduce import STEPS

    def args(name):
        return " ".join(STEPS[name].args)

    assert "--split heldout_matched" in args("q3-cross-videoflextok")
    assert "train_games.txt" in args("q3-within-adaworld")
    assert "--latent-key fixed" in args("sae-adaworld")
    assert "--latent-key per_action" in args("sae-raw-olafworld")
    assert "--max-features 192" in args("sae-videoflextok")
    assert "--decoder ols" in args("visual-retro-videoflextok-color")
    assert "--hidden-layers 2" in args("visual-retro-adaworld-reconst")
    assert "--vft-latent-frame 1" in args("analyse-retro-videoflextok-null")
    assert "--null-transition" in args("extract-retro-olafworld-null")
    # The main Retro runs use the default, per-action rule.
    assert "--latent-key" not in args("analyse-retro-adaworld")


def test_force_reruns_only_the_requested_steps(monkeypatch, capsys):
    from atomic_action import reproduce

    monkeypatch.setattr(reproduce, "outputs_exist", lambda step, paths: True)
    assert reproduce.main(["sae-adaworld", "--force", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "skip generate-retro" in out
    assert "skip extract-retro-adaworld" in out
    assert "[reproduce] sae-adaworld  (" in out

    # Without --force everything present is skipped, except the table renderer.
    assert reproduce.main(["table-3", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "skip q3-cross-adaworld" in out
    assert "[reproduce] render-tables  (" in out


# --------------------------------------------------------------------------
# SAE
# --------------------------------------------------------------------------


def test_topk_mask_keeps_exactly_k_features():
    import torch

    from atomic_action.models.sae import TopKSAE

    sae = TopKSAE(latent_dim=8, feature_dim=32, k=3)
    feats = sae.encode(torch.randn(16, 8))
    assert ((feats != 0).sum(dim=-1) <= 3).all()


def test_sae_feature_dim_follows_appendix_a():
    from atomic_action.models.sae import default_feature_dim

    assert default_feature_dim(32) == 256
    assert default_feature_dim(192) == 512


def test_sae_rejects_impossible_sparsity():
    from atomic_action.models.sae import TopKSAE

    with pytest.raises(ValueError):
        TopKSAE(latent_dim=8, feature_dim=16, k=32)


def test_sae_reconstructs_a_low_rank_signal():
    from atomic_action.models.sae import train_sae

    rng = np.random.default_rng(0)
    basis = rng.normal(size=(3, 12))
    Z = rng.normal(size=(400, 3)) @ basis

    fit = train_sae(Z, k=8, feature_dim=64, epochs=60, seed=0)
    assert fit.explained_variance > 0.5
    assert fit.dead_features < fit.feature_dim


def test_sae_uses_a_fixed_input_mean_and_unit_norm_init_only():
    """The paper's configuration: the input mean is a fixed buffer set to the data
    mean, and decoder columns are unit-normalised at initialisation only."""
    import torch

    from atomic_action.models.sae import train_sae

    rng = np.random.default_rng(0)
    Z = rng.normal(loc=3.0, size=(300, 8)).astype(np.float32)

    init = train_sae(Z, k=2, feature_dim=32, epochs=0, seed=0)
    assert np.allclose(init.model.decoder.weight.norm(dim=0).detach().numpy(), 1.0, atol=1e-5)
    assert np.allclose(init.model.input_mean.numpy(), Z.mean(axis=0), atol=1e-5)
    assert "input_mean" not in dict(init.model.named_parameters())

    trained = train_sae(Z, k=2, feature_dim=32, epochs=5, seed=0)
    # Not re-imposed during training, so the norms drift away from 1.
    assert not np.allclose(
        trained.model.decoder.weight.norm(dim=0).detach().numpy(), 1.0, atol=1e-3
    )
    assert torch.equal(trained.model.input_mean, init.model.input_mean)

    no_mean = train_sae(Z, k=2, feature_dim=32, epochs=0, seed=0, subtract_mean=False)
    assert np.allclose(no_mean.model.input_mean.numpy(), 0.0)


def test_fisher_and_correlation_separate_planted_structure():
    from atomic_action.models.sae import (
        feature_fisher_scores,
        feature_label_correlation,
        top_k_summary,
    )

    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, size=400)
    feats = rng.normal(scale=0.1, size=(400, 20))
    feats[:, 0] += labels * 5.0

    fisher = feature_fisher_scores(feats, labels)
    corr = feature_label_correlation(feats, labels)

    assert fisher[0] == fisher.max() and fisher[0] > 1.0
    mean_top, max_val = top_k_summary(fisher, top=5)
    assert max_val == pytest.approx(fisher.max())
    assert mean_top <= max_val
    assert corr.shape == (20, 3)
    assert corr.max() <= 1.0 + 1e-9


def test_relative_yaml_paths_resolve_against_the_repository(monkeypatch, tmp_path):
    from atomic_action.config import REPO_ROOT

    cfg = tmp_path / "paths.yaml"
    cfg.write_text("latents_root: ./elsewhere/latents\nresults_root: /abs/results\n")
    monkeypatch.setattr("atomic_action.config.CONFIG_FILE", cfg)
    monkeypatch.chdir(tmp_path)
    paths = load_paths()
    assert paths.latents_root == REPO_ROOT / "elsewhere" / "latents"
    assert paths.results_root == Path("/abs/results")
