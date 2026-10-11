"""Tokenize Retro clips with VideoFlexTok.

VideoFlexTok is not a latent action model — it is a general video tokenizer
trained purely on reconstruction, with no inverse-dynamics objective and no game
data. The paper repurposes it as a latent action model for comparison, and
within an environment it decodes actions better than either dedicated LAM
(Table 2, ``tab:probes``).

Repurposing it as a LAM needs a window layout that is not its native one. Each
latent frame covers 4 input frames after the VidTok 3D VAE's temporal
compression, so a 17-frame window maps to latent frames covering
``[0], [1..4], [5..8], ...``. We build windows as **5 idle frames, 4 action
frames, 8 trailing frames** so that latent frame 2 lands exactly on the action
block; that latent is what becomes the "latent action".

Jumps need a shifted window. A jump's visible effect arrives about 10 frames
after the button press, so a contiguous window would capture the press and none
of its consequence. Jump windows therefore sample non-contiguously, and the
frames they land on carry the *noop* label in the raw annotations —
:mod:`atomic_action.extract.videoflextok_to_latents` repairs the label
afterwards.

Writes FSQ token IDs; run ``videoflextok_to_latents`` next to dequantize them.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import retro_actions as ra
from .common import HF_REVISIONS, iter_clips, read_clip_actions, select_games

#: Window layout, in raw frames: idle prefix, held action, trailing context.
NOOP_BEFORE = 5
ACTION_LEN = 4
NOOP_AFTER = 8

#: A jump's visible effect lags the button press by roughly this many frames.
JUMP_OFFSET = 10

#: Latent frames retained per window; index 2 covers the action block.
KEEP_LATENTS: Tuple[int, ...] = (0, 1, 2)

DEFAULT_HF_MODEL = "EPFL-VILAB/videoflextok_d18_d28"


def window_frame_indices(start: int, is_jump: bool) -> List[int]:
    """Raw frame indices for one window.

    Non-jump windows are contiguous. Jump windows keep the idle prefix, then
    jump forward to where the jump is actually visible, then fill the trailing
    slots — still 17 frames, but sampled out of order.
    """
    if not is_jump:
        return list(range(start, start + NOOP_BEFORE + ACTION_LEN + NOOP_AFTER))
    return (
        list(range(start, start + NOOP_BEFORE))
        + list(range(start + NOOP_BEFORE + JUMP_OFFSET,
                     start + NOOP_BEFORE + JUMP_OFFSET + ACTION_LEN))
        + list(range(start + NOOP_BEFORE + ACTION_LEN,
                     start + NOOP_BEFORE + ACTION_LEN + NOOP_AFTER))
    )


def select_windows(actions: Sequence[dict], num_frames: int) -> List[Tuple[int, int, bool]]:
    """Find ``(window_start, action_frame, is_jump)`` for every usable action.

    A window is kept only when the action is held for the full 4 frames, is not
    the continuation of a longer hold, and belongs to the paper's 4-class
    taxonomy. Windows following a jump are dropped because the previous jump's
    shifted window already consumed those frames.
    """
    frame_action = {a["tgt_id"]: a for a in actions if a.get("tgt_id") is not None}
    action_frames = sorted(
        fid for fid, a in frame_action.items() if any(a.get("action") or [])
    )

    windows: List[Tuple[int, int, bool]] = []
    for fid in action_frames:
        block = [frame_action.get(fid + k) for k in range(ACTION_LEN)]
        if any(entry is None or not any(entry.get("action") or []) for entry in block):
            continue
        if fid - 1 in frame_action and any(frame_action[fid - 1].get("action") or []):
            continue

        names = {str(entry.get("action_name") or "noop") for entry in block}
        matched = names & ra.REQUIRED_ACTIONS
        if not matched:
            continue

        pos = bisect_left(action_frames, fid)
        if pos > 0:
            prev = frame_action.get(action_frames[pos - 1])
            if prev is not None and str(prev.get("action_name")) == "jump":
                continue

        is_jump = "jump" in matched
        start = fid - NOOP_BEFORE
        end = fid + (JUMP_OFFSET + ACTION_LEN if is_jump else ACTION_LEN + NOOP_AFTER)
        if start < 0 or end > num_frames:
            continue
        windows.append((start, fid, is_jump))
    return windows


def load_model(hf_model: str, device: str, compile_model: bool, precision: str,
               revision: Optional[str] = None):
    """Load VideoFlexTok, optionally with the compiled fast paths.

    Both patches are pure speed: compiling ``flex_attention`` avoids a fallback
    to full-score math attention, and compiling the VidTok VAE encoder removes
    the remaining Python overhead. Together they were measured at ~3.7x, which is
    the difference between a 15-hour and a 55-hour tokenization run.
    """
    import torch
    from videoflextok.wrappers import VideoFlexTokFromHub

    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high" if precision != "fp32" else "highest")

    model = VideoFlexTokFromHub.from_pretrained(hf_model, revision=revision).eval().to(device)

    from torch.nn.attention.flex_attention import flex_attention
    from videoflextok.model.layers.attention import FlexAttention

    # Upstream compiles flex_attention when the module is built; set it
    # explicitly either way, so --no-compile really runs eager attention.
    attention = torch.compile(flex_attention, dynamic=False) if compile_model else flex_attention
    for module in model.modules():
        if isinstance(module, FlexAttention):
            module.flex_attention = attention
    if compile_model:
        model.video_tokenizer.vae.vidtok.encoder = torch.compile(
            model.video_tokenizer.vae.vidtok.encoder, dynamic=False
        )
    return model


def preprocess(frames_u8, device: str, size: int):
    """``(B, C, T, H, W)`` uint8 RGB -> normalised float in ``[-1, 1]``."""
    import torch
    import torch.nn.functional as F
    from videoflextok.utils.demo import MEAN, STD

    x = frames_u8.to(device).float().div_(255.0)
    b, c, t, h, w = x.shape
    if (h, w) != (size, size):
        # Resize per frame, so time has to move into the batch dimension first.
        flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        scale = size / min(h, w)
        nh, nw = round(h * scale), round(w * scale)
        flat = F.interpolate(
            flat, size=(nh, nw), mode="bicubic", antialias=True
        ).clamp_(0, 1)
        top, left = (nh - size) // 2, (nw - size) // 2
        flat = flat[:, :, top : top + size, left : left + size]
        x = flat.reshape(b, t, c, size, size).permute(0, 2, 1, 3, 4).contiguous()

    mean = torch.tensor(MEAN, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(STD, device=device).view(1, -1, 1, 1, 1)
    return x.sub_(mean).div_(std)


def read_frames(video_path: Path, indices: Sequence[int]):
    """Decode the requested frame indices as ``(C, T, H, W)`` uint8."""
    import decord
    import numpy as np

    reader = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
    wanted = np.asarray([min(i, len(reader) - 1) for i in indices], dtype=np.int32)
    batch = reader.get_batch(wanted)
    tensor = batch if hasattr(batch, "permute") else batch.asnumpy()
    if not hasattr(tensor, "permute"):
        import torch

        tensor = torch.from_numpy(tensor)
    return tensor.permute(3, 0, 1, 2).contiguous()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.extract.retro_videoflextok",
        description="Tokenize Retro clips with VideoFlexTok into FSQ token IDs.",
    )
    p.add_argument("--data-root", required=True, help="Retro dataset root")
    p.add_argument("--out-root", required=True, help="destination for latents.pt")
    p.add_argument("--retroact-csv", required=True,
                   help="RetroAct CSV mapping per-game buttons to semantic actions")
    p.add_argument("--hf-model", default=DEFAULT_HF_MODEL)
    p.add_argument("--hf-revision", default=HF_REVISIONS[DEFAULT_HF_MODEL],
                   help="model revision on the Hugging Face hub (default: the pinned one)")
    p.add_argument("--games", nargs="*", default=None)
    p.add_argument("--games-from", default=None)
    p.add_argument("--start-game", type=int, default=0)
    p.add_argument("--end-game", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=1,
                   help="windows per GPU call; throughput saturates at 1 on an H100")
    p.add_argument("--precision", default="fp32", choices=["fp32", "tf32", "bf16"],
                   help="bf16 flips ~53%% of FSQ tokens, tf32 ~6.7%%; fp32 is the default")
    p.add_argument("--no-compile", action="store_true",
                   help="skip the compiled fast paths (~3.7x slower)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch

    args = build_parser().parse_args(argv)
    data_root, out_root = Path(args.data_root), Path(args.out_root)

    retroact = ra.load_retroact(args.retroact_csv)
    games = select_games(data_root, args.games, args.games_from,
                         args.start_game, args.end_game)
    if not games:
        raise SystemExit(f"ERROR: no games selected under {data_root}")

    model = load_model(args.hf_model, args.device, not args.no_compile, args.precision,
                       revision=args.hf_revision)
    num_frames = 1 + model.stride
    size = model.video_preprocess_args.get("size", 256)
    use_bf16 = args.precision == "bf16"

    done = skipped = failed = 0
    for game in games:
        info_path = data_root / game / "info.json"
        try:
            game_name = json.loads(info_path.read_text())["info"]["game"]
        except (OSError, KeyError, json.JSONDecodeError):
            print(f"[vft] {game}: no readable info.json, skipping")
            failed += 1
            continue

        row = retroact.get(ra.normalize_game_name(game_name))
        if row is None:
            print(f"[vft] {game}: '{game_name}' not in the RetroAct CSV, skipping")
            failed += 1
            continue

        for _, clip_dir in iter_clips(data_root, [game]):
            out_file = out_root / clip_dir.relative_to(data_root) / "latents.pt"
            if out_file.exists() and not args.overwrite:
                skipped += 1
                continue

            try:
                data = read_clip_actions(clip_dir)
                idx_to_semantic = ra.build_idx_to_semantic(
                    data.get("available_actions") or [], row
                )
                actions = data.get("actions") or []
                ra.annotate_actions(actions, idx_to_semantic)

                video = clip_dir / "frames.mp4"
                windows = select_windows(actions, len(actions))
                if not windows:
                    failed += 1
                    continue

                descriptions = ["noop"] + sorted(set(idx_to_semantic.values()))
                tokens, window_actions, starts, jumps = [], [], [], []

                for start, fid, is_jump in windows:
                    indices = window_frame_indices(start, is_jump)
                    clip = preprocess(
                        read_frames(video, indices).unsqueeze(0), args.device, size
                    )
                    with torch.autocast("cuda", torch.bfloat16, enabled=use_bf16):
                        out = model.tokenize(clip)
                    tokens.append(out[0][:, list(KEEP_LATENTS)].cpu())

                    per_latent = []
                    for latent in KEEP_LATENTS:
                        span = [0] if latent == 0 else list(
                            range((latent - 1) * 4 + 1, latent * 4 + 1)
                        )
                        per_latent.append([
                            actions[start + k] if start + k < len(actions) else
                            {"src_id": None, "tgt_id": None, "action": [0] * 7,
                             "extras": {}, "action_name": "noop"}
                            for k in span
                        ])
                    window_actions.append(per_latent)
                    starts.append(start)
                    jumps.append(is_jump)

                out_file.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "tokens": [torch.cat(tokens, dim=0)],
                        "actions": window_actions,
                        "action_descriptions": descriptions,
                        "latent_to_frames": [[0], [1, 2, 3, 4], [5, 6, 7, 8]],
                        "kept_latents": list(KEEP_LATENTS),
                        "num_frames": num_frames,
                        "n_windows": len(windows),
                        "window_starts": starts,
                        "window_is_jump": jumps,
                        "source_video": str(video),
                        "game": game_name,
                        "precision": args.precision,
                        "flex_compiled": not args.no_compile,
                        "batch_size": args.batch_size,
                    },
                    out_file,
                )
                done += 1
                if not args.quiet:
                    print(f"[vft] {clip_dir.name}: {len(windows)} windows", flush=True)
            except Exception as exc:
                print(f"[vft] {clip_dir}: failed ({exc})")
                failed += 1

    print(f"[vft] done: {done} tokenized, {skipped} skipped, {failed} failed -> {out_root}")
    return 0 if done or skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
