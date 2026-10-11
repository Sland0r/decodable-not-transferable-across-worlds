"""Encode Retro frame pairs with the AdaWorld latent action model.

This is the stage that produces the paper's main ``AdaWorld / Retro`` column:
one 32-d latent per action cycle, under both target rules, for every clip of
every game. Every AdaWorld/Retro number of the paper (Tables 1-4, 6, 8, 10-12
and 19-21; Figures 1, 2, 5, 8 and 10) is computed from the files this module
writes.

Only the LAM's *encoder* is used -- ``z_mu`` at eval, where AdaWorld's own
sampling is a no-op -- so nothing here depends on the world model or the
adaptation stack; the checkpoint is loaded purely as a frame-pair featuriser.

Output, mirroring the input tree::

    <save-dir>/<game>/<shard>/<clip>/latent_actions.pt
    {action_names:     {index: button name},
     index_to_desc:    {index: canonical action},
     n_cycles:         int,
     cycle_violations: {reason: count},   # cycles dropped for being off-script
     per_action: {z_mu: (N, 32) float32, meta: [{cycle, action_index, desc,
                                                 src_idx, tgt_idx}, ...]},
     fixed:      {...}}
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

#: Architecture of the released ``lam.ckpt``. These are not tunable: the
#: checkpoint's state dict only loads into exactly this shape.
LAM_CONFIG = dict(
    image_channels=3,
    lam_model_dim=1024,
    lam_latent_dim=32,
    lam_patch_size=16,
    lam_enc_blocks=16,
    lam_dec_blocks=16,
    lam_num_heads=16,
)

RESOLUTION = 256

HF_REPO = "Little-Podi/AdaWorld"
HF_FILENAME = "lam.ckpt"


def load_lam(adaworld_root, ckpt_path: str, device: str = "cuda"):
    """Instantiate the AdaWorld LAM from an upstream checkout and a checkpoint.

    The LAM lives under ``worldmodel/external/lam`` in the AdaWorld tree, so the
    import root is one level inside the checkout.
    """
    root = add_upstream_path(adaworld_root, "worldmodel")
    try:
        from external.lam.model import LAM
    except ImportError as exc:
        raise upstream_import_error("AdaWorld", root, exc)

    model = LAM(ckpt_path=ckpt_path, **LAM_CONFIG)
    model = model.to(device).eval()
    print(f"AdaWorld LAM loaded from {ckpt_path} (device={device})", flush=True)
    return model


def encode_pairs(
    model,
    pairs: Sequence[Dict[str, object]],
    frames: Dict[int, "torch.Tensor"],
    device: str,
    batch_size: int,
) -> Tuple[Optional["torch.Tensor"], List[Dict[str, object]]]:
    """Encode ``pairs`` into ``(z_mu (N, 32), kept_meta)``.

    Pairs whose target frame ran past the end of the clip are silently dropped
    -- the last cycle of a clip is often truncated -- so ``meta`` is returned
    alongside rather than reconstructed by index later.
    """
    import torch

    usable = [p for p in pairs if p["src_idx"] in frames and p["tgt_idx"] in frames]
    if not usable:
        return None, []

    out = []
    with torch.no_grad():
        for i in range(0, len(usable), batch_size):
            chunk = usable[i : i + batch_size]
            # LAM takes (B, T, H, W, C) with T = 2.
            batch = torch.stack(
                [
                    torch.stack([frames[p["src_idx"]], frames[p["tgt_idx"]]], dim=0)
                    for p in chunk
                ],
                dim=0,
            ).to(device)
            z = model.lam.encode(batch)["z_mu"]
            out.append(z.float().cpu())

    return torch.cat(out, dim=0), list(usable)


def process_clip(model, clip_dir: Path, args) -> dict:
    """Encode one clip under both target rules, reusing a single decode pass."""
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

    # Decoding dominates the runtime, so both rules' frames are fetched at once.
    wanted = {p[k] for pairs in rules.values() for p in pairs for k in ("src_idx", "tgt_idx")}
    frames = decode_frames(str(video_path), wanted, args.resolution)

    result: dict = {
        "action_names": action_names,
        "index_to_desc": index_to_desc,
        "n_cycles": len(cycles),
        "cycle_violations": violations,
    }
    for rule, pairs in rules.items():
        z_mu, meta = encode_pairs(model, pairs, frames, args.device, args.batch_size)
        result[rule] = {"z_mu": z_mu, "meta": meta}
    return result


def _pair_counts(result: dict) -> Dict[str, int]:
    return {
        r: (0 if result[r]["z_mu"] is None else int(result[r]["z_mu"].shape[0]))
        for r in RULES
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m atomic_action.extract.retro_adaworld",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common_arguments(parser)
    parser.add_argument("--ckpt", default=None, metavar="FILE",
                        help="AdaWorld lam.ckpt (default: paths.adaworld_lam_ckpt)")
    parser.add_argument("--allow-download", action="store_true",
                        help=f"fetch the checkpoint from {HF_REPO} if missing "
                             "(off by default: compute nodes are often offline)")
    parser.add_argument("--resolution", type=int, default=RESOLUTION,
                        help="encoder input resolution (default: 256)")
    add_path_arguments(parser)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = paths_from_args(args)

    import torch  # after parsing so --help works without the stage-2 stack

    data_root = Path(args.data_root) if args.data_root else paths.retro_root
    save_dir = Path(args.save_dir) if args.save_dir else paths.retro_adaworld
    ckpt = Path(args.ckpt) if args.ckpt else paths.adaworld_lam_ckpt

    games = select_games(
        data_root, args.games, args.games_from, args.start_game, args.end_game
    )
    if not games:
        print("no games selected", file=sys.stderr)
        return 1

    ckpt_path = resolve_checkpoint(
        ckpt,
        repo_id=HF_REPO,
        filename=HF_FILENAME,
        local_dir=Path(ckpt).parent,
        allow_download=args.allow_download,
    )
    model = load_lam(paths.adaworld_root, ckpt_path, device=args.device)
    print(f"{len(games)} game(s): {games[0]} .. {games[-1]}", flush=True)

    n_clips = 0
    for gi, game in enumerate(games, 1):
        clip_dirs = clips_for_game(data_root, game)
        print(f"[{gi}/{len(games)}] {game}  ({len(clip_dirs)} clips)", flush=True)

        # The last clip written, if any: a game whose outputs all exist
        # already writes none.
        last: Optional[dict] = None
        for clip_dir in clip_dirs:
            rel = relative_clip_path(clip_dir, data_root)
            out_path = save_dir / rel / "latent_actions.pt"
            if out_path.exists() and not args.overwrite:
                continue

            try:
                result = process_clip(model, clip_dir, args)
            except Exception as exc:
                print(f"    ERROR {rel}: {exc}", file=sys.stderr, flush=True)
                continue

            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(result, out_path)
            last = result
            n_clips += 1

        if last is not None:
            counts = _pair_counts(last)
            print(
                f"    last clip: {last['n_cycles']} cycles -> "
                f"per_action {counts['per_action']}, fixed {counts['fixed']} pairs",
                flush=True,
            )

    print(f"done: {n_clips} clips written to {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
