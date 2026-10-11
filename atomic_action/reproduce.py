"""Recipes: the exact command chain behind every table and figure of the paper.

This module is the single source of truth for the experimental protocol. Each
:class:`Step` is one ``python -m atomic_action.<module>`` invocation with every
flag spelled out; each paper artifact (``table-3``, ``fig-1``, ...) names the
steps it needs, and dependencies pull in the extraction and data steps behind
them::

    atomic-action reproduce table-3 --dry-run   # print the chain
    atomic-action reproduce table-3             # run what is missing
    atomic-action reproduce all --stage analyse # every analysis step
    atomic-action reproduce --list              # artifacts and steps

Paths come from :mod:`atomic_action.config` (``configs/paths.yaml``,
``ATOMIC_ACTION_*`` or the ``--<name>`` overrides). A step whose outputs all
exist is skipped; ``--force`` re-runs the requested steps, not the dependencies
they pull in (``--force table-3`` refits the probes, it does not regenerate the
corpus).

The stages need different environments: ``data`` needs ``stable-retro``,
``extract`` needs a GPU plus the upstream model code (AdaWorld/Olaf-World or
VideoFlexTok), ``analyse`` and ``render`` need only the base install (a GPU
speeds up the probes and SAEs). ``--stage`` and ``--env`` select a subset, so
each part can run where it belongs; see ``docs/REPRODUCTION.md``.

``--smoke`` appends small-scale settings (a 4-game corpus, two P2P sessions,
few epochs) to every step. It checks that the pipeline runs end to end; its
numbers are not comparable with the paper.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import REPO_ROOT, Paths, add_path_arguments, paths_from_args

#: Execution stages, in pipeline order.
STAGES: Tuple[str, ...] = ("data", "extract", "analyse", "render")

#: Environments a step can need (see ``docs/REPRODUCTION.md``).
ENVS: Tuple[str, ...] = ("retro", "lam", "videoflextok", "analysis")

LAMS: Tuple[str, ...] = ("adaworld", "olafworld")
ENCODERS: Tuple[str, ...] = LAMS + ("videoflextok",)

#: VideoFlexTok token-prefix widths of the appendix sweep (8..256 tokens x 6).
VFT_WIDTHS: Tuple[int, ...] = (48, 96, 192, 384, 768, 1536)

VISUAL_TARGETS: Tuple[str, ...] = ("color", "reconst", "flow")


@dataclass(frozen=True)
class Step:
    """One command of the pipeline.

    ``args`` and ``outputs`` may contain ``{retro}``, ``{p2p}``, ``{latents}``,
    ``{results}``, ``{figures}``, ``{tables}`` and ``{configs}``, which are
    filled from the resolved :class:`~atomic_action.config.Paths`.
    """

    name: str
    module: str
    args: Tuple[str, ...]
    stage: str
    env: str
    outputs: Tuple[str, ...] = ()
    needs: Tuple[str, ...] = ()
    smoke: Tuple[str, ...] = ()
    gpu: bool = False
    note: str = ""
    #: Re-run even when ``outputs`` exist (cheap aggregates of other steps).
    always: bool = False


def _head(model: str) -> Tuple[str, ...]:
    # Olaf-World dumps carry two heads; the paper reports the aligned one.
    return ("--head", "align") if model == "olafworld" else ()


def _depths(*hs: int) -> Tuple[str, ...]:
    return ("--hidden-layers",) + tuple(str(h) for h in hs)


def _probe_files(prefix: str, depths: Sequence[int], suffix: str = "") -> Tuple[str, ...]:
    return tuple(f"{{results}}/probes/{prefix}_h{h}{suffix}.json" for h in depths)


#: Settings appended to every analysis run under ``--smoke``.
_SMOKE_ANALYSE = ("--epochs", "2", "--min-samples", "5")


def _build_steps() -> Dict[str, Step]:
    steps: List[Step] = []
    add = steps.append

    # ------------------------------------------------------------------ data
    add(Step(
        "generate-retro", "atomic_action.data.generate_retro",
        ("--out", "{retro}"), "data", "retro",
        outputs=("{retro}",),
        smoke=("--games-list", "{configs}/smoke_games.txt", "--rollouts", "2",
               "--frames", "2000"),
        note="193 games x 20 rollouts x 4,000 frames (configs/retro_games.txt)",
    ))
    add(Step(
        "check-retro-cycles", "atomic_action.extract.check_cycles",
        ("--data-root", "{retro}"), "data", "analysis", needs=("generate-retro",),
        note="every cycle must be 16 no-op + 4 action frames",
    ))
    add(Step(
        "download-p2p", "atomic_action.data.download_p2p",
        ("--out", "{p2p}", "--sessions", "{configs}/p2p_sessions.txt"), "data", "analysis",
        outputs=("{p2p}",), smoke=("--limit", "2"),
        note="the 291-session Open-P2P subset (configs/p2p_sessions.txt)",
    ))

    # --------------------------------------------------------------- extract
    for model in LAMS:
        module = f"atomic_action.extract.retro_{model}"
        for null in (False, True):
            dump = f"retro_{model}" + ("_null" if null else "")
            add(Step(
                f"extract-{dump.replace('_', '-')}", module,
                ("--data-root", "{retro}", "--save-dir", f"{{latents}}/{dump}",
                 "--strict-cycles") + (("--null-transition",) if null else ()),
                "extract", "lam", outputs=(f"{{latents}}/{dump}",),
                needs=("check-retro-cycles",), gpu=True,
                note="both frame-pair rules are stored in every file"
                + ("; null transition: the source frame twice" if null else ""),
            ))
        add(Step(
            f"extract-p2p-{model}", "atomic_action.extract.p2p",
            ("--p2p-dir", "{p2p}", "--save-dir", f"{{latents}}/p2p_{model}",
             "--model", model, "--variant", "align", "--pair-stride", "1",
             "--resize-mode", "cover", "--sessions-from", "{configs}/p2p_sessions.txt"),
            "extract", "lam", outputs=(f"{{latents}}/p2p_{model}",),
            needs=("download-p2p",), gpu=True,
            smoke=("--allow-missing", "--max-frames", "400"),
        ))
    add(Step(
        "extract-retro-videoflextok", "atomic_action.extract.retro_videoflextok",
        ("--data-root", "{retro}", "--out-root", "{latents}/retro_videoflextok_tokens",
         "--retroact-csv", "{configs}/RetroAct.csv", "--batch-size", "1",
         "--precision", "fp32"),
        "extract", "videoflextok", outputs=("{latents}/retro_videoflextok_tokens",),
        needs=("check-retro-cycles",), gpu=True,
        note="FSQ token ids of the 17-frame windows",
    ))
    add(Step(
        "convert-videoflextok", "atomic_action.extract.videoflextok_to_latents",
        ("--src-root", "{latents}/retro_videoflextok_tokens",
         "--dst-root", "{latents}/retro_videoflextok"),
        "extract", "analysis", outputs=("{latents}/retro_videoflextok",),
        needs=("extract-retro-videoflextok",),
        note="dequantised 256x6 = 1536-d vectors of the action latent frame",
    ))

    # --------------------------------------------------------------- analyse
    run = "atomic_action.analysis.run"
    common = ("--dataset", "retro", "--results", "{results}")
    for model in LAMS:
        dump = f"{{latents}}/retro_{model}"
        x = f"extract-retro-{model}"
        add(Step(
            f"analyse-retro-{model}", run,
            ("--latents", dump, "--model", model) + common + _depths(0, 1, 2)
            + _head(model), "analyse", "analysis",
            outputs=_probe_files(f"retro_{model}", (0, 1, 2))
            + (f"{{results}}/structure/retro_{model}.json",
               f"{{results}}/per_game/retro_{model}_h2.json",
               f"{{results}}/entanglement/retro_{model}.json"),
            needs=(x,), smoke=_SMOKE_ANALYSE,
            note="per-action rule, random 80/20 over all games, every stage",
        ))
        add(Step(
            f"analyse-retro-{model}-null", run,
            ("--latents", f"{{latents}}/retro_{model}_null", "--model", f"{model}_null")
            + common + ("--stages", "structure", "probes") + _depths(0, 1, 2)
            + _head(model), "analyse", "analysis",
            outputs=_probe_files(f"retro_{model}_null", (0, 1, 2)),
            needs=(f"extract-retro-{model}-null",), smoke=_SMOKE_ANALYSE,
        ))
        add(Step(
            f"analyse-retro-{model}-fixed", run,
            ("--latents", dump, "--model", model, "--latent-key", "fixed") + common
            + ("--stages", "structure", "probes") + _depths(0, 1, 2) + _head(model),
            "analyse", "analysis",
            outputs=_probe_files(f"retro_{model}_fixed", (0, 1, 2))
            + (f"{{results}}/structure/retro_{model}_fixed.json",),
            needs=(x,), smoke=_SMOKE_ANALYSE,
            note="fixed 4-frame rule: pair-rule comparison and the PCA table",
        ))
        for rule in ("per_action", "fixed"):
            tag = "" if rule == "per_action" else "_fixed"
            add(Step(
                f"heldout-retro-{model}{tag.replace('_', '-')}", run,
                ("--latents", dump, "--model", model, "--latent-key", rule) + common
                + ("--stages", "probes", "--split", "heldout") + _depths(0, 1, 2)
                + _head(model), "analyse", "analysis",
                outputs=_probe_files(f"retro_{model}{tag}", (0, 1, 2), "_heldout"),
                needs=(x,), smoke=_SMOKE_ANALYSE,
                note="39 held-out games, trained on every row of the 154 others",
            ))

    vft = "{latents}/retro_videoflextok"
    add(Step(
        "analyse-retro-videoflextok", run,
        ("--latents", vft, "--model", "videoflextok") + common
        + ("--sweep-features",) + tuple(str(w) for w in VFT_WIDTHS) + _depths(0, 1, 2, 3),
        "analyse", "analysis",
        outputs=tuple(
            f"{{results}}/probes/retro_videoflextok_d{w}_h{h}.json"
            for w in VFT_WIDTHS for h in (0, 1, 2, 3)
        ) + tuple(f"{{results}}/structure/retro_videoflextok_d{w}.json" for w in VFT_WIDTHS),
        needs=("convert-videoflextok",), smoke=_SMOKE_ANALYSE,
        note="token-prefix sweep: 8..256 tokens x 6 channels, from one load",
    ))
    add(Step(
        "analyse-retro-videoflextok-null", run,
        ("--latents", "{latents}/retro_videoflextok_tokens", "--model", "videoflextok_null",
         "--vft-latent-frame", "1") + common + ("--stages", "structure", "probes")
        + _depths(0, 1, 2), "analyse", "analysis",
        outputs=_probe_files("retro_videoflextok_null", (0, 1, 2)),
        needs=("extract-retro-videoflextok",), smoke=_SMOKE_ANALYSE,
        note="null transition: the latent frame before the action block",
    ))

    # Q3: one probe per encoder, fitted once and scored on two test sets.
    for model in ENCODERS:
        dump = vft if model == "videoflextok" else f"{{latents}}/retro_{model}"
        x = "convert-videoflextok" if model == "videoflextok" else f"extract-retro-{model}"
        add(Step(
            f"q3-within-{model}", run,
            ("--latents", dump, "--model", model) + common
            + ("--stages", "probes", "--split", "random",
               "--games-list", "{configs}/train_games.txt") + _depths(0, 1, 2) + _head(model),
            "analyse", "analysis",
            outputs=_probe_files(f"retro_{model}", (0, 1, 2), "_gamesubset"),
            needs=(x,), smoke=_SMOKE_ANALYSE,
            note="within: 80% of the 154 training games' samples, scored on the other 20%",
        ))
        add(Step(
            f"q3-cross-{model}", run,
            ("--latents", dump, "--model", model) + common
            + ("--stages", "probes", "--split", "heldout_matched") + _depths(0, 1, 2)
            + _head(model), "analyse", "analysis",
            outputs=_probe_files(f"retro_{model}", (0, 1, 2), "_heldout_matched"),
            needs=(x,), smoke=_SMOKE_ANALYSE,
            note="cross: the same fit, scored on the 39 held-out games",
        ))

    for model in LAMS:
        add(Step(
            f"analyse-p2p-{model}", run,
            ("--latents", f"{{latents}}/p2p_{model}", "--dataset", "p2p", "--model", model,
             "--results", "{results}") + _depths(0, 1, 2, 3), "analyse", "analysis",
            outputs=(f"{{results}}/probes/p2p_{model}_sklearn.json",
                     f"{{results}}/structure/p2p_{model}.json",
                     f"{{results}}/composition/p2p_{model}.json"),
            needs=(f"extract-p2p-{model}",), smoke=_SMOKE_ANALYSE,
        ))

    # SAEs: the sweeps on the fixed rule, the Figure 2 references on per-action.
    sae = "atomic_action.analysis.sae"
    sae_smoke = ("--k", "1", "4", "--epochs", "2", "--probe-epochs", "2")
    for model in LAMS:
        dump = f"{{latents}}/retro_{model}"
        add(Step(
            f"sae-{model}", sae,
            ("--latents", dump, "--latent-key", "fixed",
             "--out", f"{{results}}/sae/{model}.json") + _head(model),
            "analyse", "analysis", outputs=(f"{{results}}/sae/{model}.json",),
            needs=(f"extract-retro-{model}",), smoke=sae_smoke,
            note="top-k SAE, F=256, k in 1..64, fixed rule",
        ))
        add(Step(
            f"sae-raw-{model}", sae,
            ("--latents", dump, "--latent-key", "per_action", "--k",
             "--out", f"{{results}}/sae/{model}_raw_per_action.json") + _head(model),
            "analyse", "analysis",
            outputs=(f"{{results}}/sae/{model}_raw_per_action.json",),
            needs=(f"extract-retro-{model}",),
            smoke=("--probe-epochs", "2"),
            note="raw-latent reference lines of Figure 2 (per-action rule, no SAE)",
        ))
    add(Step(
        "sae-videoflextok", sae,
        ("--latents", vft, "--max-features", "192",
         "--out", "{results}/sae/videoflextok_192.json"),
        "analyse", "analysis", outputs=("{results}/sae/videoflextok_192.json",),
        needs=("convert-videoflextok",), smoke=sae_smoke,
        note="F=512 over the 32x6 = 192-d prefix",
    ))
    add(Step(
        "sae-videoflextok-1536", sae,
        ("--latents", vft, "--out", "{results}/sae/videoflextok_1536.json"),
        "analyse", "analysis", outputs=("{results}/sae/videoflextok_1536.json",),
        needs=("convert-videoflextok",), smoke=sae_smoke,
        note="F=12,288 over the full 1536-d latent (note under Table 10)",
    ))

    # Visual content prediction.
    visual = "atomic_action.analysis.visual"
    for model in LAMS:
        for target in VISUAL_TARGETS:
            add(Step(
                f"visual-retro-{model}-{target}", visual,
                ("--latents-root", f"{{latents}}/retro_{model}", "--frames-root", "{retro}",
                 "--target", target, "--latent-key", "fixed", "--hidden-layers", "2",
                 "--out", f"{{results}}/visual/retro_{model}_{target}.json") + _head(model),
                "analyse", "analysis",
                outputs=(f"{{results}}/visual/retro_{model}_{target}.json",),
                needs=(f"extract-retro-{model}",), smoke=("--epochs", "1"),
            ))
            add(Step(
                f"visual-p2p-{model}-{target}", visual,
                ("--latents-root", f"{{latents}}/p2p_{model}", "--frames-root", "{p2p}",
                 "--target", target, "--hidden-layers", "2",
                 "--out", f"{{results}}/visual/p2p_{model}_{target}.json"),
                "analyse", "analysis",
                outputs=(f"{{results}}/visual/p2p_{model}_{target}.json",),
                needs=(f"extract-p2p-{model}",), smoke=("--epochs", "1"),
            ))
    for target in VISUAL_TARGETS:
        decoder = ("--decoder", "mlp") if target == "flow" else ("--decoder", "ols")
        add(Step(
            f"visual-retro-videoflextok-{target}", visual,
            ("--latents-root", "{latents}/retro_videoflextok_tokens", "--frames-root",
             "{retro}", "--target", target) + decoder
            + ("--out", f"{{results}}/visual/retro_videoflextok_{target}.json"),
            "analyse", "analysis",
            outputs=(f"{{results}}/visual/retro_videoflextok_{target}.json",),
            needs=("extract-retro-videoflextok",),
            smoke=("--epochs", "1") if target == "flow" else (),
            note="closed-form OLS for colour/reconstruction at 1536 dims"
            if target != "flow" else "",
        ))

    # ----------------------------------------------------------------- render
    figures = "atomic_action.figures"
    add(Step(
        "render-tables", "atomic_action.report.tables",
        ("--results", "{results}", "--out", "{tables}/tables.md",
         "--latex", "{tables}/tables.tex", "--report", "{tables}/comparison.md"),
        "render", "analysis", outputs=("{tables}/comparison.md",), always=True,
        note="every table, with the published value and a pass/fail mark per cell",
    ))
    add(Step(
        "fig-1", f"{figures}.ladder",
        ("--results", "{results}", "--out", "{figures}/fig2_q1q2q3_ladder.png"),
        "render", "analysis", outputs=("{figures}/fig2_q1q2q3_ladder.png",),
        needs=("analyse-retro-adaworld", "analyse-retro-olafworld",
               "analyse-retro-adaworld-null", "analyse-retro-olafworld-null",
               "analyse-retro-videoflextok", "analyse-retro-videoflextok-null")
        + tuple(f"q3-{s}-{m}" for m in ENCODERS for s in ("within", "cross")),
    ))
    add(Step(
        "fig-2", f"{figures}.sae_curves",
        ("--fisher-pair", "AdaWorld={results}/sae/adaworld.json",
         "Olaf-World={results}/sae/olafworld.json",
         "--raw-ref", "AdaWorld={results}/sae/adaworld_raw_per_action.json",
         "Olaf-World={results}/sae/olafworld_raw_per_action.json",
         "--out", "{figures}", "--pair-out", "sae_fisher_lams.png"),
        "render", "analysis", outputs=("{figures}/sae_fisher_lams.png",),
        needs=("sae-adaworld", "sae-olafworld", "sae-raw-adaworld", "sae-raw-olafworld"),
    ))
    add(Step(
        "fig-3", f"{figures}.umap_game_action",
        ("--latents", vft, "--out", "{figures}/umap_game_action.png"),
        "render", "analysis", outputs=("{figures}/umap_game_action.png",),
        needs=("convert-videoflextok",),
    ))
    for number, name, json_name in ((5, "adaworld", "adaworld"),
                                    (6, "olafworld", "olafworld"),
                                    (7, "videoflextok_192", "videoflextok_192")):
        add(Step(
            f"fig-{number}", f"{figures}.sae_curves",
            ("--results-json", f"{{results}}/sae/{json_name}.json", "--name", name,
             "--out", "{figures}"),
            "render", "analysis",
            outputs=(f"{{figures}}/sae_probe_accuracy_{name}.png",),
            needs=(f"sae-{json_name.split('_')[0]}",),
        ))
    add(Step(
        "fig-8", f"{figures}.pca_curves",
        ("--combined", "--latent-key", "fixed", "--latents-root", "{latents}",
         "--out", "{figures}/fig13_pca_variance.png"),
        "render", "analysis", outputs=("{figures}/fig13_pca_variance.png",),
        needs=("extract-retro-adaworld", "extract-retro-olafworld", "convert-videoflextok"),
        smoke=("--max-files", "20"),
        note="four panels; the LAMs on the fixed rule",
    ))
    emb_smoke = ("--max-samples", "2000", "--min-samples", "5")
    add(Step(
        "fig-9", f"{figures}.embeddings",
        ("--latents", vft, "--method", "umap", "--per-game", "--per-game-method", "umap",
         "--min-samples", "20", "--out", "{figures}/embeddings_retro_videoflextok"),
        "render", "analysis",
        outputs=("{figures}/embeddings_retro_videoflextok/umap_actions.png",),
        needs=("convert-videoflextok",), smoke=emb_smoke,
        note="10,000 rows, 10 games, seed 42 (the defaults); also Figure 10 (c, f)",
    ))
    for model in LAMS:
        add(Step(
            f"fig-10-{model}", f"{figures}.embeddings",
            ("--latents", f"{{latents}}/retro_{model}", "--latent-key", "fixed",
             "--method", "umap", "--out", f"{{figures}}/embeddings_retro_{model}")
            + _head(model), "render", "analysis",
            outputs=(f"{{figures}}/embeddings_retro_{model}/umap_actions.png",),
            needs=(f"extract-retro-{model}",), smoke=emb_smoke,
        ))
    return {s.name: s for s in steps}


STEPS: Dict[str, Step] = _build_steps()


def _q3(models: Sequence[str] = ENCODERS) -> Tuple[str, ...]:
    return tuple(f"q3-{s}-{m}" for m in models for s in ("within", "cross"))


_MAIN = tuple(f"analyse-retro-{m}" for m in LAMS) + ("analyse-retro-videoflextok",)
_NULL = tuple(f"analyse-retro-{m}-null" for m in LAMS) + ("analyse-retro-videoflextok-null",)
_P2P = tuple(f"analyse-p2p-{m}" for m in LAMS)
_SAE = tuple(f"sae-{m}" for m in LAMS) + ("sae-videoflextok",)
_VISUAL = tuple(n for n in STEPS if n.startswith("visual-"))

#: Paper artifact -> the steps whose outputs it is rendered from. Tables are
#: rendered by ``render-tables``; static artifacts have no steps.
ARTIFACTS: Dict[str, Tuple[str, ...]] = {
    "table-1": _MAIN + _NULL,
    "table-2": _MAIN + _NULL + _P2P,
    "table-3": _q3(),
    "table-4": _q3() + _MAIN,
    "table-5": (),
    "table-6": tuple(f"analyse-retro-{m}" for m in LAMS)
    + tuple(f"analyse-retro-{m}-fixed" for m in LAMS)
    + tuple(f"heldout-retro-{m}{t}" for m in LAMS for t in ("", "-fixed")),
    "table-7": _P2P,
    "table-8": _q3(),
    "table-9": (),
    "table-10": _SAE + ("sae-videoflextok-1536",),
    "table-11": _SAE,
    "table-12": _MAIN,
    "table-13": _P2P,
    "table-14": _P2P,
    "table-15": ("analyse-retro-videoflextok",),
    "table-16": ("analyse-retro-videoflextok",),
    "table-17": ("analyse-retro-videoflextok",),
    "table-18": ("analyse-retro-videoflextok",),
    "table-19": tuple(f"analyse-retro-{m}-fixed" for m in LAMS)
    + ("analyse-retro-videoflextok",) + _P2P,
    "table-20": _MAIN + _P2P,
    "table-21": _VISUAL,
    "fig-1": ("fig-1",),
    "fig-2": ("fig-2",),
    "fig-3": ("fig-3",),
    "fig-4": (),
    "fig-5": ("fig-5",),
    "fig-6": ("fig-6",),
    "fig-7": ("fig-7",),
    "fig-8": ("fig-8",),
    "fig-9": ("fig-9",),
    "fig-10": ("fig-9",) + tuple(f"fig-10-{m}" for m in LAMS),
}

#: Artifacts that are not computed: their content is fixed by the setup.
STATIC: Dict[str, str] = {
    "table-5": "model and extraction configuration; rendered as published",
    "table-9": "the game list, configs/retro_games.txt with configs/heldout_games.txt marked",
    "fig-4": "hand-drawn diagram of the 16 + 4 frame cycle; not generated",
}


def requested(names: Sequence[str]) -> List[str]:
    """The step names ``names`` (artifacts or step names) ask for, without dependencies."""
    wanted: List[str] = []
    for name in names:
        if name == "all":
            wanted += list(STEPS)
        elif name in ARTIFACTS:
            wanted += list(ARTIFACTS[name])
            if name.startswith("table-"):
                wanted.append("render-tables")
        elif name in STEPS:
            wanted.append(name)
        else:
            raise SystemExit(
                f"ERROR: unknown artifact or step {name!r}; see `atomic-action reproduce --list`"
            )
    return wanted


def resolve(names: Sequence[str]) -> List[Step]:
    """The steps behind ``names`` (artifacts or step names), dependencies first."""
    order: List[str] = []

    def visit(n: str, trail: Tuple[str, ...] = ()) -> None:
        if n in order:
            return
        if n in trail:
            raise RuntimeError(f"cycle in recipe dependencies: {trail + (n,)}")
        for dep in STEPS[n].needs:
            visit(dep, trail + (n,))
        order.append(n)

    for n in requested(names):
        visit(n)
    return [STEPS[n] for n in order]


def _fill(text: str, paths: Paths) -> str:
    return text.format(
        retro=paths.retro_root, p2p=paths.p2p_root, latents=paths.latents_root,
        results=paths.results_root, figures=paths.figures_root,
        tables=paths.tables_root, configs=REPO_ROOT / "configs",
    )


def command(step: Step, paths: Paths, smoke: bool = False) -> List[str]:
    """The full argv of ``step``, starting with the Python interpreter."""
    args = [_fill(a, paths) for a in step.args]
    if smoke:
        args += [_fill(a, paths) for a in step.smoke]
    return [sys.executable, "-m", step.module] + args


def outputs_exist(step: Step, paths: Paths) -> bool:
    return bool(step.outputs) and all(Path(_fill(o, paths)).exists() for o in step.outputs)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="atomic-action reproduce",
        description="Run the exact command chain behind a table or figure of the paper.",
    )
    p.add_argument("artifacts", nargs="*",
                   help="table-N, fig-N, a step name, or 'all'")
    p.add_argument("--list", action="store_true", help="list artifacts and steps")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument("--stage", nargs="*", choices=STAGES, default=None,
                   help="run only steps of these stages (default: all)")
    p.add_argument("--env", nargs="*", choices=ENVS, default=None,
                   help="run only steps that belong in these environments")
    p.add_argument("--force", action="store_true",
                   help="re-run the requested steps even if their outputs exist "
                        "(dependencies are still skipped when present)")
    p.add_argument("--smoke", action="store_true",
                   help="small-scale settings: checks the pipeline, not the numbers")
    p.add_argument("--keep-going", action="store_true",
                   help="continue after a failed step")
    add_path_arguments(p)
    return p


def _print_list() -> None:
    print("Artifacts:")
    for name, steps in ARTIFACTS.items():
        what = STATIC.get(name) or ", ".join(steps)
        print(f"  {name:<9} {what}")
    print("\nSteps:")
    for s in STEPS.values():
        gpu = " [GPU]" if s.gpu else ""
        print(f"  {s.name:<38} {s.stage:<8} {s.env:<12}{gpu} {s.note}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list or not args.artifacts:
        _print_list()
        return 0

    paths = paths_from_args(args)
    for name in args.artifacts:
        if name in STATIC:
            print(f"[reproduce] {name}: {STATIC[name]}")
    steps = resolve(args.artifacts)
    if args.stage:
        steps = [s for s in steps if s.stage in args.stage]
    if args.env:
        steps = [s for s in steps if s.env in args.env]

    forced = set(requested(args.artifacts)) if args.force else set()
    failed: List[str] = []
    for step in steps:
        argv_ = command(step, paths, smoke=args.smoke)
        shown = " ".join(shlex.quote(a) for a in ["python"] + argv_[1:])
        if outputs_exist(step, paths) and not (step.name in forced or step.always):
            print(f"[reproduce] skip {step.name} (outputs exist)")
            continue
        print(f"[reproduce] {step.name}  ({step.stage}, env={step.env}"
              f"{', GPU' if step.gpu else ''})\n  {shown}", flush=True)
        if args.dry_run:
            continue
        code = subprocess.call(argv_, cwd=REPO_ROOT)
        if code != 0:
            failed.append(step.name)
            print(f"[reproduce] FAILED {step.name} (exit {code})", flush=True)
            if not args.keep_going:
                return code
    if failed:
        print(f"[reproduce] {len(failed)} step(s) failed: {', '.join(failed)}")
        return 1
    return 0


__all__ = ["ARTIFACTS", "STATIC", "STEPS", "Step", "command", "resolve"]


if __name__ == "__main__":
    raise SystemExit(main())
