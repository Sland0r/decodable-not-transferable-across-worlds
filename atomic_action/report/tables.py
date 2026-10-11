"""Render the paper's tables from the results tree and check them against it.

Every table of the camera-ready has a function here that computes its cells
from the result JSONs written by the analysis stages, keyed by the same row and
column names as :data:`atomic_action.report.paper_values.TABLES` and in the same
units as the printed table. A generic layer then renders each table as Markdown
(reproduced value, published value, pass/fail mark), as LaTeX (reproduced
values only), and as a comparison report counting the cells inside the
tolerance of :data:`~atomic_action.report.paper_values.TOLERANCES`.

Which run writes which file is defined by the recipes in
:mod:`atomic_action.reproduce`. A missing file renders as ``-``, so a partial run
still produces a readable report of what is outstanding.

    python -m atomic_action.report.tables --results results \\
        --out results/tables/tables.md --latex results/tables/tables.tex \\
        --report results/tables/comparison.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config import REPO_ROOT
from ..data.taxonomy import P2P_KEYS, RETRO_ACTIONS
from . import paper_values as pv

MISSING = "-"

LAMS = ("adaworld", "olafworld")
DISPLAY = pv.MODEL_DISPLAY

#: Width of the VideoFlexTok latent the main tables report (256 tokens x 6).
VFT_FULL = 1536

#: Token-prefix widths of Tables 15-18.
VFT_WIDTHS = (48, 96, 192, 384, 768, 1536)

Values = Dict[str, Dict[str, Any]]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _load(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


class ResultStore:
    """Lazy accessor over the results tree, returning ``None`` for absent files."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._cache: Dict[Path, Optional[dict]] = {}

    def get(self, *parts: str) -> Optional[dict]:
        path = self.root.joinpath(*parts)
        if path not in self._cache:
            self._cache[path] = _load(path)
        return self._cache[path]

    def structure(self, name: str) -> Optional[dict]:
        return self.get("structure", f"{name}.json")

    def probe(self, name: str, hidden: int, split: str = "") -> Optional[dict]:
        return self.get("probes", f"{name}_h{hidden}{split}.json")

    def per_game(self, name: str, hidden: int) -> Optional[dict]:
        return self.get("per_game", f"{name}_h{hidden}.json")

    def entanglement(self, name: str) -> Optional[dict]:
        return self.get("entanglement", f"{name}.json")

    def composition(self, name: str) -> Optional[dict]:
        return self.get("composition", f"{name}.json")

    def sae(self, name: str) -> Optional[dict]:
        return self.get("sae", f"{name}.json")

    def visual(self, name: str) -> Optional[dict]:
        return self.get("visual", f"{name}.json")


def retro_name(model: str, width: int = VFT_FULL) -> str:
    """Result-file stem of the main Retro run of ``model``."""
    return f"retro_videoflextok_d{width}" if model == "videoflextok" else f"retro_{model}"


def _get(d: Optional[dict], *keys: str, scale: float = 1.0) -> Optional[float]:
    for key in keys:
        if d is None:
            return None
        d = d.get(key) if isinstance(d, dict) else None
    if d is None:
        return None
    try:
        return float(d) * scale
    except (TypeError, ValueError):
        return None


def _pct(d: Optional[dict], *keys: str) -> Optional[float]:
    return _get(d, *keys, scale=100.0)


def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else a - b


# --------------------------------------------------------------------------
# Table specifications
# --------------------------------------------------------------------------


@dataclass
class Spec:
    """One table: how to compute its cells and how to compare each one."""

    number: int
    compute: Callable[["ResultStore"], Values]
    metric: Callable[[str, str], str]
    static: bool = False
    notes: Callable[["ResultStore"], List[str]] = lambda rs: []


def _by_column(mapping: Dict[str, str], default: str) -> Callable[[str, str], str]:
    return lambda row, col: mapping.get(col, default)


def _by_row(mapping: Dict[str, str], default: str) -> Callable[[str, str], str]:
    def metric(row: str, col: str) -> str:
        for prefix, m in mapping.items():
            if row.startswith(prefix):
                return m
        return default

    return metric


# --- Table 1 (tab:present) ------------------------------------------------


def _centroid(structure: Optional[dict], which: str) -> Optional[float]:
    if structure is None:
        return None
    if structure.get(f"centroid_{which}") is not None:
        return float(structure[f"centroid_{which}"])
    matrix = structure.get("centroid_distances") or []
    off = [v for i, row in enumerate(matrix) for j, v in enumerate(row) if i != j]
    if not off:
        return None
    return float(min(off) if which == "min" else max(off))


def table_1(rs: ResultStore) -> Values:
    out: Values = {}
    for model in pv.MODELS:
        col = DISPLAY[model]
        null = f"retro_{model}_null"
        main = retro_name(model)
        cells = out.setdefault
        for h, label in ((0, "linear"), (1, "MLP-1"), (2, "MLP-2")):
            cells(f"Null transition, {label}", {})[col] = _pct(rs.probe(null, h), "accuracy")
        cells("Real latent, linear", {})[col] = _pct(rs.probe(main, 0), "accuracy")
        s = rs.structure(main)
        cells("Fisher", {})[col] = _get(s, "fisher_best_score")
        lam = model != "videoflextok"
        cells("Action centroid distance, min", {})[col] = _centroid(s, "min") if lam else None
        cells("Action centroid distance, max", {})[col] = _centroid(s, "max") if lam else None
        cells("PCA components for 99% of variance", {})[col] = _get(s, "components_for_99")
        cells("Latent dims", {})[col] = _get(s, "n_dims")
        cells("PCA components for 99% of variance, null transition", {})[col] = _get(
            rs.structure(null), "components_for_99"
        )
    return out


# --- Table 2 (tab:probes) -------------------------------------------------


def table_2(rs: ResultStore) -> Values:
    out: Values = {}
    for model in pv.MODELS:
        col = DISPLAY[model]
        sk = rs.get("probes", f"p2p_{model}_sklearn.json") if model in LAMS else None
        mlp = rs.probe(f"p2p_{model}", 2) if model in LAMS else None
        rows = {
            "P2P exact match, linear": _pct(sk, "exact_match"),
            "P2P Hamming loss, linear": _get(sk, "hamming"),
            "P2P micro F1, linear": _get(sk, "micro_f1"),
            "P2P macro F1, linear": _get(sk, "macro_f1"),
            "P2P exact match, MLP-2": _pct(mlp, "exact_match"),
        }
        main = retro_name(model)
        for h, label in ((0, "linear"), (1, "MLP-1"), (2, "MLP-2")):
            rows[f"Retro action, {label}"] = _pct(rs.probe(main, h), "accuracy")
        rows["Retro game, linear"] = _pct(rs.probe(main, 0), "game_accuracy")
        rows["Retro game, MLP-2"] = _pct(rs.probe(main, 2), "game_accuracy")
        rows["Retro game, null transition, MLP-2"] = _pct(
            rs.probe(f"retro_{model}_null", 2), "game_accuracy"
        )
        for row, value in rows.items():
            out.setdefault(row, {})[col] = value
    return out


def table_2_notes(rs: ResultStore) -> List[str]:
    base = [_pct(rs.probe(retro_name(m), 0), "baseline") for m in pv.MODELS]
    base = [b for b in base if b is not None]
    if not base:
        return []
    return [f"Retro majority baseline of the test sets: {min(base):.1f}-{max(base):.1f}% "
            "(published: 30.6-31.0%)."]


# --- Tables 3, 4, 8 (Q3) --------------------------------------------------


def _q3(rs: ResultStore, model: str, h: int) -> Tuple[Optional[dict], Optional[dict]]:
    stem = f"retro_{model}"
    return rs.probe(stem, h, "_gamesubset"), rs.probe(stem, h, "_heldout_matched")


def table_3(rs: ResultStore) -> Values:
    out: Values = {}
    for h, label in ((0, "linear"), (2, "MLP-2")):
        for model in pv.MODELS:
            within, cross = _q3(rs, model, h)
            w, c = _pct(within, "accuracy"), _pct(cross, "accuracy")
            out[f"{DISPLAY[model]}, {label}"] = {
                "within": w, "cross": c, "delta": _diff(c, w),
            }
    return out


def table_3_notes(rs: ResultStore) -> List[str]:
    """The checks that make the two columns one fitted probe."""
    notes = []
    for model in pv.MODELS:
        for h in (0, 1, 2):
            within, cross = _q3(rs, model, h)
            if within is None or cross is None:
                continue
            if within.get("n_train") != cross.get("n_train"):
                notes.append(f"{model} h{h}: within trained on {within.get('n_train')} rows, "
                             f"cross on {cross.get('n_train')}: not one fit.")
            if within.get("latent_key") != cross.get("latent_key"):
                notes.append(f"{model} h{h}: frame-pair rules differ.")
            if within.get("n_games_kept") not in (None, pv.PROSE["retro_train_games"]):
                notes.append(f"{model} h{h}: within fitted on {within.get('n_games_kept')} "
                             f"games, not {pv.PROSE['retro_train_games']}.")
            present = cross.get("n_heldout_games_present")
            if present not in (None, pv.PROSE["retro_heldout_games"]):
                notes.append(f"{model} h{h}: {present} of the "
                             f"{pv.PROSE['retro_heldout_games']} held-out games present.")
    return notes


def table_4(rs: ResultStore) -> Values:
    out: Values = {}
    for model in pv.MODELS:
        _, cross = _q3(rs, model, 2)
        groups = (cross or {}).get("per_test_group") or {}
        accs = sorted(100.0 * g["accuracy"] for g in groups.values())
        beats = [g["accuracy"] > g["majority_baseline"] for g in groups.values()
                 if g.get("majority_baseline") is not None]
        ent = rs.entanglement(retro_name(model))
        out[DISPLAY[model]] = {
            "mean": statistics.mean(accs) if accs else None,
            "min": accs[0] if accs else None,
            "max": accs[-1] if accs else None,
            "median": statistics.median(accs) if accs else None,
            "fraction above baseline": sum(beats) / len(beats) if beats else None,
            "entanglement ratio": _get(ent, "ratio"),
        }
    return out


def _class_shares(probe: Optional[dict]) -> Dict[str, Optional[float]]:
    confusion = (probe or {}).get("confusion")
    if not confusion:
        return {a: None for a in RETRO_ACTIONS}
    totals = [sum(row) for row in confusion]
    n = sum(totals) or 1
    return {a: 100.0 * totals[i] / n for i, a in enumerate(RETRO_ACTIONS)}


def table_8(rs: ResultStore) -> Values:
    out: Values = {}
    for model, label in (("adaworld", "AdaWorld and Olaf-World"),
                         ("videoflextok", "VideoFlexTok")):
        within, cross = _q3(rs, model, 0)
        for side, probe in (("within", within), ("cross", cross)):
            out[f"{label}, {side}"] = {
                "train": _get(probe, "n_train"),
                "test": _get(probe, "n_test"),
                **_class_shares(probe),
            }
    return out


def table_8_notes(rs: ResultStore) -> List[str]:
    notes = []
    for side, suffix in (("within", "_gamesubset"), ("cross", "_heldout_matched")):
        a, o = rs.probe("retro_adaworld", 0, suffix), rs.probe("retro_olafworld", 0, suffix)
        if a and o and (a.get("n_train"), a.get("n_test")) != (o.get("n_train"), o.get("n_test")):
            notes.append(f"{side}: AdaWorld and Olaf-World sample sets differ "
                         f"({a.get('n_train')}/{a.get('n_test')} vs "
                         f"{o.get('n_train')}/{o.get('n_test')}).")
    return notes


# --- Table 6 (tab:pairrule) -----------------------------------------------


def table_6(rs: ResultStore) -> Values:
    """Held-out-game accuracy minus random-split accuracy, in points.

    Both arms are fitted on 100% of their training rows: the random arm on 80%
    of all 193 games' samples, the held-out arm on every sample of the 154
    training games, scored on the 39 held-out games.
    """
    out: Values = {}
    for model in LAMS:
        for rule, tag in (("fixed", "_fixed"), ("per-action", "")):
            stem = f"retro_{model}{tag}"
            row = {}
            for h, label in ((0, "linear"), (1, "MLP-1"), (2, "MLP-2")):
                row[label] = _diff(_pct(rs.probe(stem, h, "_heldout"), "accuracy"),
                                   _pct(rs.probe(stem, h), "accuracy"))
            out[f"{DISPLAY[model]}, {rule}"] = row
    return out


# --- Table 7 (tab:p2p_keys) -----------------------------------------------


def _p2p_composition(rs: ResultStore) -> Optional[dict]:
    return rs.composition("p2p_adaworld") or rs.composition("p2p_olafworld")


def table_7(rs: ResultStore) -> Values:
    comp = _p2p_composition(rs)
    out: Values = {}
    for key in P2P_KEYS:
        out[key] = {"key share": _pct(comp, "key_share", key)}
    games = (comp or {}).get("game_samples") or {}
    n = sum(games.values()) or None
    for row in pv.TABLES[7]["rows"]:
        if row in P2P_KEYS:
            continue
        count = games.get(row)
        out[row] = {
            "game samples": None if count is None else float(count),
            "game share": None if count is None or n is None else 100.0 * count / n,
        }
    return out


def table_7_notes(rs: ResultStore) -> List[str]:
    comp = _p2p_composition(rs)
    if comp is None:
        return []
    return [f"{comp.get('n_samples')} samples over {comp.get('n_games')} games, "
            f"mean {comp.get('mean_keys_per_sample', float('nan')):.2f} keys per sample "
            f"(published: {pv.PROSE['p2p_pairs']} over {pv.PROSE['p2p_games']} games, "
            f"{pv.PROSE['p2p_mean_keys_per_sample']})."]


# --- Tables 10, 11 (SAE) --------------------------------------------------

SAE_FILES = (("AdaWorld", "adaworld"), ("Olaf-World", "olafworld"),
             ("VideoFlexTok", "videoflextok_192"))


def _sae_rows(rs: ResultStore, fill: Callable[[dict, dict], Dict[str, Optional[float]]]) -> Values:
    out: Values = {}
    for label, name in SAE_FILES:
        result = rs.sae(name) or {}
        by_k = {int(e["k"]): e for e in result.get("sweep", [])}
        for k in pv.PROSE["sae_k_values"]:
            entry = by_k.get(k)
            out[f"{label}, k={k}"] = fill(entry, entry) if entry else {}
        raw = result.get("raw")
        out[f"{label}, raw"] = fill(raw, {}) if raw else {}
    return out


def table_10(rs: ResultStore) -> Values:
    def fill(block: dict, fit: dict) -> Dict[str, Optional[float]]:
        return {
            "dead": _get(fit, "dead_features"),
            "expl. var.": _get(fit, "explained_variance"),
            "action linear": _get(block, "action", "linear"),
            "action MLP": _get(block, "action", "mlp"),
            "game linear": _get(block, "game", "linear"),
            "game MLP": _get(block, "game", "mlp"),
        }

    return _sae_rows(rs, fill)


def table_10_notes(rs: ResultStore) -> List[str]:
    notes = []
    for label, name in SAE_FILES:
        result = rs.sae(name)
        if result:
            notes.append(f"{label}: {result.get('n_samples')} rows, F={result.get('feature_dim')} "
                         f"over {result.get('latent_dim')}-d.")
    wide = rs.sae("videoflextok_1536")
    if wide:
        last = (wide.get("sweep") or [{}])[-1]
        notes.append(
            f"VideoFlexTok F={wide.get('feature_dim')} over {wide.get('latent_dim')}-d: "
            f"k={last.get('k')} linear {_get(last, 'action', 'linear')} vs raw "
            f"{_get(wide, 'raw', 'action', 'linear')}, MLP {_get(last, 'action', 'mlp')} vs raw "
            f"{_get(wide, 'raw', 'action', 'mlp')}, explained variance "
            f"{_get(last, 'explained_variance')} (published: 0.654/0.660, 0.770/0.822, 0.781)."
        )
    return notes


def table_11(rs: ResultStore) -> Values:
    def fill(block: dict, _fit: dict) -> Dict[str, Optional[float]]:
        row = {}
        for stat, prefix in (("Pearson", "corr"), ("Fisher", "fisher")):
            for label in ("game", "action"):
                row[f"{stat} {label} top-10"] = _get(block, label, f"{prefix}_mean_top")
                row[f"{stat} {label} max"] = _get(block, label, f"{prefix}_max")
        return row

    return _sae_rows(rs, fill)


# --- Tables 12, 13, 14 (per game, per key) --------------------------------


def table_12(rs: ResultStore) -> Values:
    out: Values = {}
    rows = [(DISPLAY[m], retro_name(m)) for m in LAMS] + [
        ("VideoFlexTok (256x6)", retro_name("videoflextok", 1536)),
        ("VideoFlexTok (32x6)", retro_name("videoflextok", 192)),
    ]
    for label, stem in rows:
        for h, depth in ((0, "linear"), (1, "MLP-1"), (2, "MLP-2")):
            pg = rs.per_game(stem, h)
            out[f"{label}, {depth}"] = {
                "mean": _get(pg, "mean_accuracy"),
                "min": _get(pg, "min_accuracy"),
                "max": _get(pg, "max_accuracy"),
            }
    return out


def table_13(rs: ResultStore) -> Values:
    out: Values = {}
    for model in LAMS:
        for h, depth in ((0, "linear"), (1, "MLP-1"), (3, "MLP-3")):
            pg = rs.per_game(f"p2p_{model}", h)
            out[f"{DISPLAY[model]}, {depth}"] = {
                "exact match": _get(pg, "mean_exact_match"),
                "Hamming loss": _get(pg, "mean_hamming"),
            }
    return out


def _per_key(probe: Optional[dict]) -> Dict[str, float]:
    if not probe or not probe.get("per_key_f1"):
        return {}
    return dict(zip(probe.get("key_names") or P2P_KEYS, probe["per_key_f1"]))


def table_14(rs: ResultStore) -> Values:
    out: Values = {k: {} for k in P2P_KEYS}
    for model in LAMS:
        linear = _per_key(rs.get("probes", f"p2p_{model}_sklearn.json"))
        mlp = _per_key(rs.probe(f"p2p_{model}", 2))
        for key in P2P_KEYS:
            out[key][f"{DISPLAY[model]} linear"] = linear.get(key)
            out[key][f"{DISPLAY[model]} MLP-2"] = mlp.get(key)
    return out


# --- Tables 15-18 (VideoFlexTok token prefix) -----------------------------


def _token_rows(rs: ResultStore, fill: Callable[[str, int], Dict[str, Any]]) -> Values:
    out: Values = {}
    for w in VFT_WIDTHS:
        row = fill(retro_name("videoflextok", w), w)
        # The width is only "reproduced" when the row has results.
        has_data = any(v is not None for v in row.values())
        out[f"{w // 6} tokens"] = {"dims": float(w) if has_data else None, **row}
    return out


def table_15(rs: ResultStore) -> Values:
    def fill(stem: str, _w: int) -> Dict[str, Any]:
        row = {f"action {d}": _pct(rs.probe(stem, h), "accuracy")
               for h, d in ((0, "linear"), (1, "MLP-1"), (2, "MLP-2"), (3, "MLP-3"))}
        row["game linear"] = _pct(rs.probe(stem, 0), "game_accuracy")
        row["game MLP-2"] = _pct(rs.probe(stem, 2), "game_accuracy")
        return row

    return _token_rows(rs, fill)


def table_16(rs: ResultStore) -> Values:
    def fill(stem: str, _w: int) -> Dict[str, Any]:
        s = rs.structure(stem)
        return {
            "PC1 (%)": _get(s, "cumulative_at_prefix", "1"),
            "components for 80%": _get(s, "components_for_80"),
            "components for 95%": _get(s, "components_for_95"),
            "components for 99%": _get(s, "components_for_99"),
            "Fisher dim": _get(s, "fisher_best_dim"),
            "Fisher score": _get(s, "fisher_best_score"),
        }

    return _token_rows(rs, fill)


def table_17(rs: ResultStore) -> Values:
    def fill(stem: str, _w: int) -> Dict[str, Any]:
        e = rs.entanglement(stem)
        return {
            "same A, diff G": _get(e, "same_action_diff_game"),
            "diff A, same G": _get(e, "diff_action_same_game"),
            "ratio": _get(e, "ratio"),
        }

    return _token_rows(rs, fill)


def table_18(rs: ResultStore) -> Values:
    def fill(stem: str, _w: int) -> Dict[str, Any]:
        row = {}
        for h, depth in ((0, "linear"), (1, "MLP-1"), (3, "MLP-3")):
            pg = rs.per_game(stem, h)
            row[f"{depth} mean"] = _get(pg, "mean_accuracy")
            row[f"{depth} min"] = _get(pg, "min_accuracy")
            row[f"{depth} max"] = _get(pg, "max_accuracy")
        return row

    return _token_rows(rs, fill)


# --- Tables 19-21 ---------------------------------------------------------


def table_19(rs: ResultStore) -> Values:
    rows = {
        "AdaWorld (P2P)": "p2p_adaworld",
        "Olaf-World (P2P)": "p2p_olafworld",
        # The PCA table's Retro LAM rows use the fixed frame-pair rule.
        "AdaWorld (Retro)": "retro_adaworld_fixed",
        "Olaf-World (Retro)": "retro_olafworld_fixed",
        "VideoFlexTok (Retro, 256x6)": retro_name("videoflextok"),
    }
    out: Values = {}
    for label, stem in rows.items():
        s = rs.structure(stem)
        out[label] = {
            col: _get(s, "cumulative_at_prefix", str(k))
            for k, col in enumerate(("PC1", "PC1-2", "PC1-3", "PC1-4"), start=1)
        }
    return out


def _corpus_columns() -> List[Tuple[str, str]]:
    return [(f"P2P {DISPLAY[m]}", f"p2p_{m}") for m in LAMS] + [
        (f"Retro {DISPLAY[m]}", retro_name(m)) for m in pv.MODELS
    ]


def table_20(rs: ResultStore) -> Values:
    out: Values = {"Fisher": {}, "Same A, diff G": {}, "Diff A, same G": {}, "Ratio": {}}
    for col, stem in _corpus_columns():
        e = rs.entanglement(stem)
        out["Fisher"][col] = _get(rs.structure(stem), "fisher_best_score")
        out["Same A, diff G"][col] = _get(e, "same_action_diff_game")
        out["Diff A, same G"][col] = _get(e, "diff_action_same_game")
        out["Ratio"][col] = _get(e, "ratio")
    return out


def table_21(rs: ResultStore) -> Values:
    targets = (("Color", "color"), ("Reconst.", "reconst"), ("Optical flow", "flow"))
    columns = [(f"P2P {DISPLAY[m]}", f"p2p_{m}") for m in LAMS] + [
        (f"Retro {DISPLAY[m]}", f"retro_{m}") for m in pv.MODELS
    ]
    return {
        row: {col: _get(rs.visual(f"{stem}_{target}"), "ratio") for col, stem in columns}
        for row, target in targets
    }


# --- Static tables 5 and 9 ------------------------------------------------


def table_5(_rs: ResultStore) -> Values:
    return {row: dict(cols) for row, cols in pv.TABLES[5]["rows"].items()}


def _game_list() -> Tuple[List[str], set]:
    def read(name: str) -> List[str]:
        path = REPO_ROOT / "configs" / name
        return [l.strip() for l in path.read_text().splitlines()
                if l.strip() and not l.lstrip().startswith("#")]

    return read("retro_games.txt"), set(read("heldout_games.txt"))


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

_PCT_ROWS = {"Null transition": "accuracy_pct", "Real latent": "accuracy_pct",
             "Fisher": "fisher", "Action centroid": "distance",
             "PCA components": "count", "Latent dims": "exact"}

SPECS: Dict[int, Spec] = {
    1: Spec(1, table_1, _by_row(_PCT_ROWS, "accuracy_pct")),
    2: Spec(2, table_2, _by_row({"P2P Hamming": "hamming", "P2P micro": "f1",
                                 "P2P macro": "f1"}, "accuracy_pct"),
            notes=table_2_notes),
    3: Spec(3, table_3, _by_column({"delta": "delta_pct"}, "accuracy_pct"),
            notes=table_3_notes),
    4: Spec(4, table_4, _by_column({"fraction above baseline": "accuracy_frac",
                                    "entanglement ratio": "entanglement_ratio"},
                                   "accuracy_pct")),
    5: Spec(5, table_5, lambda r, c: "exact", static=True),
    6: Spec(6, table_6, lambda r, c: "delta_pct"),
    7: Spec(7, table_7, _by_column({"game samples": "count"}, "share_pct"),
            notes=table_7_notes),
    8: Spec(8, table_8, _by_column({"train": "count", "test": "count"}, "share_pct"),
            notes=table_8_notes),
    10: Spec(10, table_10, _by_column({"dead": "sae_count"}, "sae_fraction"),
             notes=table_10_notes),
    11: Spec(11, table_11, lambda r, c: "sae_fisher" if c.startswith("Fisher")
             else "sae_correlation"),
    12: Spec(12, table_12, lambda r, c: "accuracy_frac"),
    13: Spec(13, table_13, _by_column({"Hamming loss": "hamming"}, "accuracy_frac")),
    14: Spec(14, table_14, lambda r, c: "f1"),
    15: Spec(15, table_15, _by_column({"dims": "exact"}, "accuracy_pct")),
    16: Spec(16, table_16, _by_column({"dims": "exact", "PC1 (%)": "explained_variance_pct",
                                       "Fisher dim": "exact", "Fisher score": "fisher"},
                                      "count")),
    17: Spec(17, table_17, _by_column({"dims": "exact", "ratio": "entanglement_ratio"},
                                      "distance")),
    18: Spec(18, table_18, lambda r, c: "accuracy_frac"),
    19: Spec(19, table_19, lambda r, c: "explained_variance_pct"),
    20: Spec(20, table_20, _by_row({"Fisher": "fisher", "Ratio": "entanglement_ratio"},
                                   "distance")),
    21: Spec(21, table_21, lambda r, c: "visual_ratio"),
}


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


#: Metrics whose cells are integers.
INTEGER_METRICS = {"count", "exact", "sae_count"}


def _decimals(published: Any, metric: str = "") -> int:
    if metric in INTEGER_METRICS or isinstance(published, int):
        return 0
    if isinstance(published, float):
        text = repr(published)
        return len(text.split(".")[1]) if "." in text and "e" not in text else 3
    return 3


def _fmt(value: Any, decimals: int) -> str:
    if value is None:
        return MISSING
    if isinstance(value, str):
        return value
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v != v:
        return MISSING
    return f"{v:.{decimals}f}"


@dataclass
class Cell:
    row: str
    column: str
    reproduced: Any
    published: Any
    metric: str
    ok: Optional[bool] = None

    @property
    def text(self) -> str:
        return _fmt(self.reproduced, _decimals(self.published, self.metric))

    @property
    def published_text(self) -> str:
        return _fmt(self.published, _decimals(self.published, self.metric))


@dataclass
class Rendered:
    number: int
    label: str
    title: str
    columns: List[str]
    cells: List[List[Cell]]
    static: bool = False
    notes: List[str] = field(default_factory=list)

    def counts(self) -> Tuple[int, int, int]:
        """``(inside tolerance, outside, not computed)`` over the published cells."""
        flat = [c for row in self.cells for c in row if c.published is not None]
        inside = sum(c.ok is True for c in flat)
        outside = sum(c.ok is False for c in flat)
        return inside, outside, len(flat) - inside - outside

    def to_markdown(self, compare: bool = True) -> str:
        head = f"### Table {self.number} (`{self.label}`): {self.title}"
        out = [head, ""]
        out.append("| | " + " | ".join(self.columns) + " |")
        out.append("|---" * (len(self.columns) + 1) + "|")
        for row in self.cells:
            parts = []
            for c in row:
                if self.static or not compare:
                    parts.append(c.published_text if self.static else c.text)
                    continue
                pub = c.published_text
                mark = {True: "ok", False: "X", None: ""}[c.ok]
                parts.append(f"{c.text} ({pub}) {mark}".strip())
            out.append(f"| {row[0].row} | " + " | ".join(parts) + " |")
        if compare and not self.static:
            inside, outside, missing = self.counts()
            out.append("")
            out.append(f"> reproduced (published) mark; {inside} inside tolerance, "
                       f"{outside} outside, {missing} not computed.")
        for note in self.notes:
            out.append(f"> {note}")
        out.append("")
        return "\n".join(out)

    def to_latex(self) -> str:
        esc = lambda s: (str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&")
                         .replace("%", "\\%").replace("_", "\\_").replace("#", "\\#"))
        cols = "l" + "c" * len(self.columns)
        out = ["\\begin{table}[h]", f"\\caption{{{esc(self.title)}}}",
               f"\\label{{{self.label}}}", "\\centering\\small",
               f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
               " & " + " & ".join(esc(c) for c in self.columns) + " \\\\", "\\midrule"]
        for row in self.cells:
            vals = [c.published_text if self.static else c.text for c in row]
            out.append(f"{esc(row[0].row)} & " + " & ".join(esc(v) for v in vals) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
        return "\n".join(out)


def render(number: int, rs: ResultStore) -> Rendered:
    """Compute and compare one table."""
    if number == 9:
        games, held = _game_list()
        cells = [[Cell(g, "index", i, i, "exact", True),
                  Cell(g, "held out", "yes" if g in held else "", None, "exact")]
                 for i, g in enumerate(games, start=1)]
        return Rendered(9, "tab:gamelist", "The 193 Retro games (held-out games marked).",
                        ["index", "held out"], cells, static=True)

    spec = SPECS[number]
    published = pv.TABLES[number]
    values = spec.compute(rs)
    cells: List[List[Cell]] = []
    for row, pub_cols in published["rows"].items():
        rep_cols = values.get(row, {})
        line = []
        for col in published["columns"]:
            pub = pub_cols.get(col)
            rep = rep_cols.get(col)
            metric = spec.metric(row, col)
            ok = None if spec.static else pv.check_within(metric, rep, pub)
            line.append(Cell(row, col, rep, pub, metric, ok))
        cells.append(line)
    return Rendered(number, published["label"], published["title"], list(published["columns"]),
                    cells, static=spec.static, notes=spec.notes(rs))


ALL_TABLES: Tuple[int, ...] = tuple(sorted(list(SPECS) + [9]))


def parse_tables(items: Optional[Sequence[str]]) -> List[int]:
    """Table numbers from numbers or LaTeX labels; all tables when empty."""
    if not items:
        return list(ALL_TABLES)
    out = []
    for item in items:
        key = item if item.startswith("tab:") else None
        number = pv.LABELS.get(key) if key else int(item) if item.isdigit() else None
        if number not in ALL_TABLES:
            raise SystemExit(f"ERROR: unknown table {item!r}; expected 1-21 or a tab: label")
        out.append(number)
    return out


def comparison_report(tables: Sequence[Rendered], note: str = "") -> str:
    """Per-table pass counts plus every cell outside tolerance."""
    out = ["# Reproduced vs published", ""]
    if note:
        out += [f"> {note}", ""]
    out += ["| Table | label | inside | outside | not computed |", "|---|---|---|---|---|"]
    failures = []
    total = [0, 0, 0]
    for t in tables:
        if t.static:
            out.append(f"| {t.number} | `{t.label}` | static | | |")
            continue
        counts = t.counts()
        total = [a + b for a, b in zip(total, counts)]
        out.append(f"| {t.number} | `{t.label}` | {counts[0]} | {counts[1]} | {counts[2]} |")
        failures += [(t, c) for row in t.cells for c in row if c.ok is False]
    out.append(f"| all | | {total[0]} | {total[1]} | {total[2]} |")
    if failures:
        out += ["", "## Cells outside tolerance", "",
                "| Table | row | column | reproduced | published | metric |",
                "|---|---|---|---|---|---|"]
        for t, c in failures:
            out.append(f"| {t.number} | {c.row} | {c.column} | {c.text} | "
                       f"{c.published_text} | {c.metric} |")
    return "\n".join(out) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.report.tables",
        description="Render the paper's tables from a results tree and compare them "
        "with the published values.",
    )
    p.add_argument("--results", default="results", help="results root")
    p.add_argument("--tables", nargs="*", default=None,
                   help="table numbers or tab: labels (default: all)")
    p.add_argument("--out", default=None, help="Markdown output (default: stdout)")
    p.add_argument("--latex", default=None, help="LaTeX output (reproduced values)")
    p.add_argument("--report", default=None, help="comparison summary (Markdown)")
    p.add_argument("--no-compare", action="store_true",
                   help="omit the published values and marks")
    p.add_argument("--note", default="", help="line to print at the top of the report")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rs = ResultStore(Path(args.results))
    rendered = [render(n, rs) for n in parse_tables(args.tables)]

    md = "\n".join(t.to_markdown(compare=not args.no_compare) for t in rendered)
    if args.note:
        md = f"> {args.note}\n\n" + md
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md)
        print(f"[tables] wrote {args.out}")
    else:
        print(md)
    if args.latex:
        Path(args.latex).parent.mkdir(parents=True, exist_ok=True)
        Path(args.latex).write_text("\n".join(t.to_latex() for t in rendered))
        print(f"[tables] wrote {args.latex}")
    report = comparison_report(rendered, args.note)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report)
        print(f"[tables] wrote {args.report}")
    elif args.out:
        print(report)
    return 0


__all__ = ["ALL_TABLES", "ResultStore", "SPECS", "comparison_report", "render"]


if __name__ == "__main__":
    raise SystemExit(main())
