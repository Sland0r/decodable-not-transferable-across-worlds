"""Encode Retro frame pairs with the Olaf-World latent action model.

Twin of :mod:`atomic_action.extract.retro_adaworld`; it produces the paper's
``Olaf-World / Retro`` column. The cycle and pair logic is imported from
:mod:`atomic_action.extract.common` rather than duplicated, which is the whole
point of that module: the two encoders must see byte-identical frame pairs for
the comparison of Tables 2 and 3 to mean anything.

Olaf-World ships two LAM checkpoints and both are encoded in the same pass over
the same decoded frames, since decoding -- not the encoder -- is the bottleneck:

``vae``
    ``lam/lam.ckpt``, the plain MSE + beta*KL objective. Objective-matched to
    AdaWorld's LAM, so it is the fair head for a representation probe.
``align``
    ``lam/lam_vjepa_align.ckpt``, which adds a Seq-Delta-REPA regression onto
    frozen V-JEPA 2 features. This is the checkpoint Olaf-World's world model
    actually runs on, and the one the paper reports; its latents are partly
    inherited from V-JEPA 2, which is exactly what the probe is measuring.

Output adds a head level above the target rule::

    <save-dir>/<game>/<shard>/<clip>/latent_actions.pt
    {action_names, index_to_desc, n_cycles, cycle_violations,
     vae:   {per_action: {z_mu, meta}, fixed: {z_mu, meta}},
     align: {per_action: {z_mu, meta}, fixed: {z_mu, meta}}}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from ..config import add_path_arguments, paths_from_args
from .common import (
    RULES,
    add_common_arguments,
    add_upstream_path,
    build_pairs,
    clip_video_path,
    clips_for_game,
    decode_frames,
    load_action_cycles,
    read_clip_actions,
    relative_clip_path,
    resolve_checkpoint,
    select_games,
    upstream_import_error,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch

#: Variant name -> path of its checkpoint inside the Olaf-World release, which
#: doubles as the HuggingFace filename under ``YuxinJ/Olaf-World``.
VARIANTS: Dict[str, str] = {"vae": "lam/lam.ckpt", "align": "lam/lam_vjepa_align.ckpt"}

RESOLUTION = 256

HF_REPO = "YuxinJ/Olaf-World"


def load_encoders(
    olafworld_root,
    ckpts: Dict[str, str],
    device: str = "cuda",
) -> Dict[str, object]:
    """Load one ``LatentActionModel`` per variant, keyed by variant name.

    ``load_lam_encoder`` returns Olaf-World's inference wrapper; ``.base`` is the
    raw latent action model, whose ``encode()`` matches AdaWorld's signature and
    returns ``z_mu`` directly (in eval mode ``z_rep == z_mu``).
    """
    root = add_upstream_path(olafworld_root)
    try:
        from lam.inference import load_lam_encoder
    except ImportError as exc:
        raise upstream_import_error("Olaf-World", root, exc)

    models: Dict[str, object] = {}
    for variant, ckpt in ckpts.items():
        enc = load_lam_encoder(ckpt, variant=variant, device=device)
        models[variant] = enc.base
        print(f"loaded {variant}: {ckpt}", flush=True)
    return models


def encode_pairs(
    base,
    pairs: Sequence[Dict[str, object]],
    frames: Dict[int, "torch.Tensor"],
    device: str,
    batch_size: int,
) -> Tuple[Optional["torch.Tensor"], List[Dict[str, object]]]:
    """Encode ``pairs`` with one Olaf-World head into ``(z_mu, kept_meta)``."""
    import torch

    usable = [p for p in pairs if p["src_idx"] in frames and p["tgt_idx"] in frames]
    if not usable:
        return None, []

    out = []
    with torch.no_grad():
        for i in range(0, len(usable), batch_size):
            chunk = usable[i : i + batch_size]
            batch = torch.stack(
                [
                    torch.stack([frames[p["src_idx"]], frames[p["tgt_idx"]]], dim=0)
                    for p in chunk
                ],
                dim=0,
            ).to(device)
            z = base.encode(batch)["z_mu"]
            out.append(z.float().cpu())
            # Upstream's encode() appends every eval z_mu to self.mu_record and
            # never frees it, so a full extraction run accumulates every latent
            # it has ever produced and OOMs. Dropping the record each call is
            # required, not an optimisation.
            base.mu_record = None

    return torch.cat(out, dim=0), list(usable)


def process_clip(models: Dict[str, object], clip_dir: Path, args) -> dict:
    """Encode one clip with every loaded head, reusing a single decode pass."""
    actions_json = read_clip_actions(clip_dir)
    video_path = clip_video_path(clip_dir)

    cycles, index_to_desc, action_names, violations = load_action_cycles(
        actions_json, strict=args.strict_cycles
    )
    rules = {
        r: build_pairs(
            cycles, r, null_transition=args.null_transition
        )
        for r in RULES
    }

    wanted = {p[k] for pairs in rules.values() for p in pairs for k in ("src_idx", "tgt_idx")}
    frames = decode_frames(str(video_path), wanted, args.resolution)

    result: dict = {
        "action_names": action_names,
        "index_to_desc": index_to_desc,
        "n_cycles": len(cycles),
        "cycle_violations": violations,
    }
    for variant, base in models.items():
        result[variant] = {}
        for rule, pairs in rules.items():
            z_mu, meta = encode_pairs(base, pairs, frames, args.device, args.batch_size)
            result[variant][rule] = {"z_mu": z_mu, "meta": meta}
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m atomic_action.extract.retro_olafworld",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common_arguments(parser)
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS),
                        help="which LAM heads to encode (default: both)")
    parser.add_argument("--ckpt", nargs="*", default=None, metavar="VARIANT=FILE",
                        help="explicit checkpoint per variant, e.g. align=/path/lam_vjepa_align.ckpt "
                             "(default: paths.olafworld_{vae,align}_ckpt)")
    parser.add_argument("--allow-download", action="store_true",
                        help=f"fetch missing checkpoints from {HF_REPO} "
                             "(off by default: compute nodes are often offline)")
    parser.add_argument("--resolution", type=int, default=RESOLUTION,
                        help="encoder input resolution (default: 256)")
    add_path_arguments(parser)
    return parser


def _ckpt_overrides(values: Optional[Sequence[str]]) -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"--ckpt expects VARIANT=FILE, got {item!r}")
        variant, _, path = item.partition("=")
        if variant not in VARIANTS:
            raise SystemExit(f"--ckpt variant must be one of {sorted(VARIANTS)}, got {variant!r}")
        overrides[variant] = path
    return overrides


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = paths_from_args(args)

    import torch  # after parsing so --help works without the stage-2 stack

    data_root = Path(args.data_root) if args.data_root else paths.retro_root
    save_dir = Path(args.save_dir) if args.save_dir else paths.retro_olafworld

    games = select_games(
        data_root, args.games, args.games_from, args.start_game, args.end_game
    )
    if not games:
        print("no games selected", file=sys.stderr)
        return 1

    overrides = _ckpt_overrides(args.ckpt)
    defaults = {"vae": paths.olafworld_vae_ckpt, "align": paths.olafworld_align_ckpt}
    ckpts = {}
    for variant in args.variants:
        candidate = Path(overrides.get(variant, defaults[variant]))
        ckpts[variant] = resolve_checkpoint(
            candidate,
            repo_id=HF_REPO,
            filename=VARIANTS[variant],
            # The HF filename carries a "lam/" prefix, so the download lands in
            # the same layout the release uses.
            local_dir=paths.checkpoints / "olafworld",
            allow_download=args.allow_download,
        )

    models = load_encoders(paths.olafworld_root, ckpts, device=args.device)
    print(f"{len(games)} game(s): {games[0]} .. {games[-1]}", flush=True)

    head = args.variants[0]
    n_clips = 0
    for gi, game in enumerate(games, 1):
        clip_dirs = clips_for_game(data_root, game)
        print(f"[{gi}/{len(games)}] {game}  ({len(clip_dirs)} clips)", flush=True)

        last: Optional[dict] = None
        for clip_dir in clip_dirs:
            rel = relative_clip_path(clip_dir, data_root)
            out_path = save_dir / rel / "latent_actions.pt"
            if out_path.exists() and not args.overwrite:
                continue

            try:
                result = process_clip(models, clip_dir, args)
            except Exception as exc:
                print(f"    ERROR {rel}: {exc}", file=sys.stderr, flush=True)
                continue

            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(result, out_path)
            last = result
            n_clips += 1

        if last is not None:
            counts = {
                r: (0 if last[head][r]["z_mu"] is None else int(last[head][r]["z_mu"].shape[0]))
                for r in RULES
            }
            print(
                f"    last clip: {last['n_cycles']} cycles -> "
                f"per_action {counts['per_action']}, fixed {counts['fixed']} pairs",
                flush=True,
            )

    print(f"done: {n_clips} clips written to {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
