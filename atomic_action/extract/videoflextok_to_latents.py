"""Convert VideoFlexTok FSQ tokens into the shared latent-action format.

``retro_videoflextok`` writes discrete FSQ token IDs; every analysis in this
repository expects a real-valued ``z_mu`` matrix. This stage bridges the two by
dequantising the tokens back to their codebook vectors, i.e. the quantised FSQ
values on the per-channel grid in ``[-1, 1]``. These are the vectors behind every
published VideoFlexTok number. The paper describes them as "continuous
pre-quantization FSQ vectors"; the encoder's pre-quantization activations are
not stored, so what is analysed is their quantised value (see
``docs/IMPLEMENTATION_NOTES.md``).

The FSQ codebook is *implicit* — a token ID is a mixed-radix encoding of six
per-channel levels — so no model or checkpoint is needed here, just the level
spec. That makes this the one extraction stage that runs anywhere, on CPU, in
seconds.

Only the latent frame aligned with the 4 action frames is kept (index 2 of the
retained latents), which is the vector the paper treats as VideoFlexTok's
"latent action". Flattened, that is 256 tokens x 6 channels = 1536 dims; the
32x6 = 192 condition is a prefix truncation applied later at analysis time.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

#: Per-channel quantisation levels of ``videoflextok_d18_d28``; the product
#: 8*8*8*5*5*5 = 64000 is the codebook size.
FSQ_LEVELS: Sequence[int] = (8, 8, 8, 5, 5, 5)

#: Index into ``kept_latents`` of the latent frame covering the action block.
ACTION_LATENT = 2

#: The latent frame immediately before it, covering raw frames 1..4 of the
#: window -- all of them idle, for jump windows as much as for the others, since
#: the forward shift moves only the *action* block. Reading this frame instead of
#: :data:`ACTION_LATENT` is VideoFlexTok's null-transition control, and it needs
#: no re-tokenisation: the token dump already stores it.
PREV_LATENT = 1


def fsq_dequantize(indices):
    """Map FSQ token IDs back to their quantised codes in ``[-1, 1]``.

    Mirrors ``FSQ.indices_to_embedding`` upstream: the ID is a mixed-radix
    number over :data:`FSQ_LEVELS`, so each channel is recovered by an integer
    divide and a modulo, then centred and scaled.
    """
    import torch

    levels = torch.tensor(FSQ_LEVELS, dtype=torch.int64, device=indices.device)
    basis = torch.cumprod(
        torch.cat([torch.ones(1, dtype=torch.int64, device=indices.device), levels[:-1]]),
        dim=0,
    )
    half = levels // 2
    codes = (indices.unsqueeze(-1) // basis) % levels
    return (codes - half).float() / half.float()


def _jump_position(action_descriptions: Sequence[str]) -> Optional[int]:
    """One-hot index of ``jump`` within the non-noop descriptions."""
    tail = list(action_descriptions[1:])
    return tail.index("jump") if "jump" in tail else None


def convert_one(
    data: dict, dequantize: bool = True, latent_frame: int = ACTION_LATENT
) -> Optional[dict]:
    """Convert one tokenised clip into the flat latent-action schema.

    ``latent_frame`` selects which retained latent frame becomes ``z_mu``;
    :data:`PREV_LATENT` gives the null-transition control. The *labels* always
    come from :data:`ACTION_LATENT`, jump repair included, because the question
    the control asks is how much of the action label a pre-action latent already
    predicts -- which needs the same label on the same row.
    """
    import torch

    tokens = data.get("tokens")
    if not tokens:
        return None
    seq = tokens[0]
    kept = list(data.get("kept_latents") or [])
    if ACTION_LATENT not in kept or latent_frame not in kept:
        return None
    action_pos = kept.index(ACTION_LATENT)
    latent_pos = kept.index(latent_frame)

    ids = seq[:, latent_pos, :].to(torch.int64)
    z_mu = (
        fsq_dequantize(ids).reshape(ids.shape[0], -1)
        if dequantize
        else ids.float()
    )

    descriptions = list(data.get("action_descriptions") or ["noop"])
    n_pos = max(len(descriptions) - 1, 1)
    jump_pos = _jump_position(descriptions)
    windows = data.get("actions") or []
    is_jump = list(data.get("window_is_jump") or [])

    actions: List[dict] = []
    for w in range(ids.shape[0]):
        block = windows[w][action_pos] if w < len(windows) else []
        first = block[0] if block else {}
        last = block[-1] if block else {}
        entry = {
            "block": w,
            "action": list(first.get("action") or [0] * n_pos),
            "desc": str(first.get("action_name") or "noop"),
            "src_idx": first.get("src_id"),
            "tgt_idx": last.get("tgt_id"),
        }

        # A jump's visual effect lands ~10 frames after the button press, so the
        # window is shifted forward and the frames it covers carry the *noop*
        # label in the raw annotations. The window was selected because a jump
        # occurred, so the label is restored here.
        if w < len(is_jump) and is_jump[w] and jump_pos is not None:
            one_hot = [0] * n_pos
            one_hot[jump_pos] = 1
            entry["action"] = one_hot
            entry["desc"] = "jump"

        actions.append(entry)

    payload = {"z_mu": z_mu, "z_var": None, "z_rep": None, "actions": actions}

    # Carry the game name through. The loader prefers it over the directory
    # name, so without it a converted dump would group its rows under
    # different keys than the same dump read straight from tokens.
    game = data.get("game")
    if game:
        payload["game"] = str(game)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.extract.videoflextok_to_latents",
        description="Dequantise VideoFlexTok FSQ tokens into latent_actions.pt files.",
    )
    p.add_argument("--src-root", required=True,
                   help="root of the tokenised dump (contains */*/*/latents.pt)")
    p.add_argument("--dst-root", required=True, help="destination root for latent_actions.pt")
    p.add_argument("--no-dequantize", action="store_true",
                   help="store raw token IDs instead of dequantised codes (256-d, not 1536-d)")
    p.add_argument("--latent-frame", type=int, default=ACTION_LATENT,
                   help=f"retained latent frame to keep as z_mu (default: "
                        f"{ACTION_LATENT}, the action block; {PREV_LATENT} is the "
                        f"pre-action null-transition control)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--write-csv", action="store_true", help="also write z_mu.csv per clip")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    import numpy as np
    import torch

    args = build_parser().parse_args(argv)
    src_root, dst_root = Path(args.src_root), Path(args.dst_root)

    files = sorted(src_root.glob("*/*/*/latents.pt"))
    if not files:
        raise SystemExit(
            f"ERROR: no */*/*/latents.pt under {src_root}. "
            "Run `python -m atomic_action.extract.retro_videoflextok` first."
        )

    converted = skipped = failed = 0
    for path in files:
        out_dir = dst_root / path.parent.relative_to(src_root)
        out_file = out_dir / "latent_actions.pt"
        if out_file.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            payload = convert_one(
                torch.load(path, map_location="cpu", weights_only=False),
                dequantize=not args.no_dequantize,
                latent_frame=args.latent_frame,
            )
        except Exception as exc:  # a corrupt shard must not kill a 4000-clip run
            print(f"[vft-convert] {path}: failed ({exc})")
            failed += 1
            continue
        if payload is None:
            failed += 1
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_file)
        if args.write_csv:
            z = payload["z_mu"].numpy()
            np.savetxt(
                out_dir / "z_mu.csv", z, delimiter=",",
                header=",".join(f"dim_{i}" for i in range(z.shape[1])),
            )
        converted += 1
        if not args.quiet and converted % 200 == 0:
            print(f"[vft-convert] {converted}/{len(files)}", flush=True)

    print(
        f"[vft-convert] done: {converted} converted, {skipped} skipped, {failed} failed "
        f"-> {dst_root}"
    )
    return 0 if converted or skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
