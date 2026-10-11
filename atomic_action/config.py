"""Path and environment resolution.

Nothing in this repository hardcodes a filesystem path. Every stage resolves
its inputs in the same order:

1. an explicit CLI argument,
2. the matching ``ATOMIC_ACTION_*`` environment variable,
3. the value in ``configs/paths.yaml`` if that file exists,
4. a repo-relative default under ``./data`` or ``./results``.

That ordering lets everything run with no configuration at all, while a cluster
user can point the whole pipeline at scratch storage by writing one YAML file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Optional per-machine overrides; copy ``configs/paths.example.yaml`` to create
#: it. Git-ignored so each machine keeps its own.
CONFIG_FILE = REPO_ROOT / "configs" / "paths.yaml"

ENV_PREFIX = "ATOMIC_ACTION_"


@dataclass
class Paths:
    """Resolved locations for every input and output of the pipeline."""

    # --- stage 1: raw data ------------------------------------------------
    retro_root: Path = REPO_ROOT / "data" / "retro"
    p2p_root: Path = REPO_ROOT / "data" / "open-p2p-subset"
    retroact_csv: Path = REPO_ROOT / "configs" / "RetroAct.csv"

    # --- model code and checkpoints ---------------------------------------
    third_party: Path = REPO_ROOT / "third_party"
    adaworld_root: Path = REPO_ROOT / "third_party" / "AdaWorld"
    olafworld_root: Path = REPO_ROOT / "third_party" / "Olaf-World"
    checkpoints: Path = REPO_ROOT / "checkpoints"

    # --- stage 2: extracted latents ---------------------------------------
    latents_root: Path = REPO_ROOT / "data" / "latents"

    # --- stages 3-4: results ----------------------------------------------
    results_root: Path = REPO_ROOT / "results"
    figures_root: Path = REPO_ROOT / "results" / "figures"
    tables_root: Path = REPO_ROOT / "results" / "tables"

    # --- derived latent dumps, one per encoder ----------------------------
    @property
    def retro_adaworld(self) -> Path:
        return self.latents_root / "retro_adaworld"

    @property
    def retro_olafworld(self) -> Path:
        return self.latents_root / "retro_olafworld"

    @property
    def retro_videoflextok_tokens(self) -> Path:
        return self.latents_root / "retro_videoflextok_tokens"

    @property
    def retro_videoflextok(self) -> Path:
        return self.latents_root / "retro_videoflextok"

    @property
    def p2p_adaworld(self) -> Path:
        return self.latents_root / "p2p_adaworld"

    @property
    def p2p_olafworld(self) -> Path:
        return self.latents_root / "p2p_olafworld"

    # --- AdaWorld / Olaf-World checkpoint files ---------------------------
    @property
    def adaworld_lam_ckpt(self) -> Path:
        return self.checkpoints / "adaworld" / "lam.ckpt"

    @property
    def olafworld_align_ckpt(self) -> Path:
        return self.checkpoints / "olafworld" / "lam" / "lam_vjepa_align.ckpt"

    @property
    def olafworld_vae_ckpt(self) -> Path:
        return self.checkpoints / "olafworld" / "lam" / "lam.ckpt"

    def ensure_output_dirs(self) -> None:
        """Create the directories the pipeline writes into."""
        for p in (self.results_root, self.figures_root, self.tables_root, self.latents_root):
            p.mkdir(parents=True, exist_ok=True)

    def describe(self) -> str:
        lines = ["Resolved paths:"]
        for f in fields(self):
            value = getattr(self, f.name)
            mark = "ok " if Path(value).exists() else "-- "
            lines.append(f"  [{mark}] {f.name:20s} {value}")
        return "\n".join(lines)


def _from_yaml(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping of name -> path")
    return {str(k): str(v) for k, v in data.items() if v is not None}


def load_paths(overrides: Optional[Dict[str, Optional[str]]] = None) -> Paths:
    """Resolve every path, applying CLI > env > YAML > default.

    ``overrides`` carries the CLI arguments; ``None`` values are treated as
    "not supplied" so an unset argparse default never shadows a config file.
    """
    known = {f.name for f in fields(Paths)}
    resolved: Dict[str, Path] = {}

    from_file = _from_yaml(CONFIG_FILE)
    unknown = set(from_file) - known
    if unknown:
        raise ValueError(
            f"{CONFIG_FILE} has unknown keys {sorted(unknown)}; expected {sorted(known)}"
        )

    for name in known:
        cli = (overrides or {}).get(name)
        env = os.environ.get(ENV_PREFIX + name.upper())
        yml = from_file.get(name)
        chosen = cli or env or yml
        if chosen is not None:
            path = Path(chosen).expanduser()
            # Relative paths in the YAML file are relative to the repository, so
            # the file means the same thing from any working directory.
            if chosen is yml and not path.is_absolute():
                path = REPO_ROOT / path
            resolved[name] = path

    return Paths(**resolved)


def add_path_arguments(parser) -> None:
    """Attach ``--<name>`` overrides for every field of :class:`Paths`."""
    group = parser.add_argument_group("paths")
    for f in fields(Paths):
        group.add_argument(
            f"--{f.name.replace('_', '-')}",
            dest=f"path_{f.name}",
            default=None,
            metavar="DIR",
            help=f"override the {f.name} path (default: {f.default})",
        )


def paths_from_args(args) -> Paths:
    """Build a :class:`Paths` from a namespace produced by :func:`add_path_arguments`."""
    overrides = {
        f.name: getattr(args, f"path_{f.name}", None) for f in fields(Paths)
    }
    return load_paths(overrides)
