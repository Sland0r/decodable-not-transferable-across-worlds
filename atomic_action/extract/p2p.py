"""Extract latent actions from Open Pixels2Play sessions.

P2P differs from Retro in every way that matters to the extraction code: the
episodes are human gameplay rather than scripted rollouts, the labels are
multi-hot keyboard states rather than a single held action, and there is no
idle/action cycle — every consecutive frame pair is a sample.

Labels live in a per-session ``annotation.proto``. Rather than depend on the
upstream schema definition (which is not published alongside the data), this
reads the protobuf wire format directly: field numbers and types are enough to
recover the keyboard and metadata records.

The field map below was recovered from the released subset by decoding the wire
format and reading the byte payloads; see ``docs/DATA.md`` for the full layout.
The keyboard is a **repeated string** of the key names held on that frame, not a
multi-hot vector over a fixed column order, so the vocabulary is open: 28
distinct keys appear in the subset and only the 9 most frequent are reported.

Output feeds the P2P cells of Tables 2, 7, 13, 14 and 19-21.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..data.taxonomy import P2P_KEYS, p2p_multi_hot
from ..config import add_path_arguments, paths_from_args
from .common import add_upstream_path, resolve_checkpoint, upstream_import_error

#: Wire-format field map for ``annotation.proto``, recovered from the data.
#: ``session.field_2`` is the metadata message and ``session.field_3`` the
#: repeated per-frame record; getting these wrong is silent, not fatal, which is
#: why they are named here rather than inlined.
F_SESSION_META = "field_2"
F_SESSION_FRAMES = "field_3"
F_META_ID, F_META_TIME, F_META_USER = "field_1", "field_2", "field_3"
F_META_FPS, F_META_ENV = "field_5", "field_6"
F_ENV_PLATFORM, F_ENV_GAME = "field_1", "field_2"
F_FRAME_ACTION = "field_1"
F_ACTION_KEYBOARD = "field_2"
F_KEYBOARD_KEY = "field_1"

#: Keys that appear in the released subset, most frequent first. The paper
#: reports the first nine plus ``none``; the long tail (``RightShift``,
#: ``Space``, ``DownArrow``, ``BackQuote``, ``e``, ``q``, digits, ...) is real
#: but each accounts for well under 0.1% of frames and is dropped by
#: :func:`~atomic_action.data.taxonomy.p2p_multi_hot`.
P2P_ANNOTATION_KEYS: Tuple[str, ...] = (
    "w", "UpArrow", "RightArrow", "LeftArrow", "d", "a", "LeftShift", "s", "f",
)

#: Mouse button encoding; 2 means "no button held". No mouse record is present
#: in the released subset (the action message carries only the keyboard), so
#: this is retained for forward compatibility and the columns come out empty.
MOUSE_NONE = 2

ADAWORLD_RESOLUTION = 256
#: Olaf-World is trained at 272x480 and its positional encoding assumes it.
OLAFWORLD_RESOLUTION = (272, 480)

LAM_CONFIG = dict(
    image_channels=3,
    lam_model_dim=1024,
    lam_latent_dim=32,
    lam_patch_size=16,
    lam_enc_blocks=16,
    lam_dec_blocks=16,
    lam_num_heads=16,
)


# --------------------------------------------------------------------------
# Protobuf wire-format decoding
# --------------------------------------------------------------------------


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
    raise ValueError("truncated varint")


def decode_raw_proto(buf: bytes) -> Dict[str, list]:
    """Decode protobuf wire format into ``{"field_<n>": [values]}``.

    Length-delimited fields are returned as raw bytes; the caller decides
    whether a given field is a nested message or a string, because the wire
    format does not distinguish them.
    """
    out: Dict[str, list] = {}
    pos = 0
    while pos < len(buf):
        try:
            tag, pos = _read_varint(buf, pos)
        except ValueError:
            break
        field, wire = tag >> 3, tag & 0x07

        if wire == 0:
            value, pos = _read_varint(buf, pos)
        elif wire == 1:
            value = struct.unpack("<d", buf[pos : pos + 8])[0]
            pos += 8
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            value = buf[pos : pos + length]
            pos += length
        elif wire == 5:
            value = struct.unpack("<f", buf[pos : pos + 4])[0]
            pos += 4
        else:
            break

        out.setdefault(f"field_{field}", []).append(value)
    return out


def _as_message(value: object) -> Dict[str, list]:
    return decode_raw_proto(value) if isinstance(value, (bytes, bytearray)) else {}


def _first(msg: Dict[str, list], key: str, default=None):
    values = msg.get(key)
    return values[0] if values else default


def parse_annotation(path: Path) -> Tuple[List[dict], dict]:
    """Return ``(per_frame_records, metadata)`` for one session.

    Each record carries ``pressed`` -- the list of key *names* held on that
    frame, straight out of the annotation -- plus empty ``mouse``/``button``
    slots for releases that carry them. A frame with no keys held yields an
    empty list, which :func:`remap_keyboard` turns into ``none``.
    """
    root = decode_raw_proto(path.read_bytes())

    meta_msg = _as_message(_first(root, F_SESSION_META, b""))
    env_msg = _as_message(_first(meta_msg, F_META_ENV, b""))
    metadata = {
        "id": _decode_str(_first(meta_msg, F_META_ID)),
        "timestamp": _first(meta_msg, F_META_TIME),
        "user": _decode_str(_first(meta_msg, F_META_USER)),
        "fps": _first(meta_msg, F_META_FPS),
        "env": {
            "platform": _decode_str(_first(env_msg, F_ENV_PLATFORM)),
            "game": _decode_str(_first(env_msg, F_ENV_GAME)),
        },
    }

    records: List[dict] = []
    for frame_bytes in root.get(F_SESSION_FRAMES, []):
        frame = _as_message(frame_bytes)
        action = _as_message(_first(frame, F_FRAME_ACTION, b""))
        kb_msg = _as_message(_first(action, F_ACTION_KEYBOARD, b""))
        pressed = [
            name
            for name in (
                _decode_str(raw) for raw in kb_msg.get(F_KEYBOARD_KEY, [])
            )
            if name
        ]
        records.append({"pressed": pressed, "mouse": [0.0, 0.0, 0.0],
                        "button": MOUSE_NONE})

    return records, metadata


#: Game slugs that appear under more than one spelling in the subset. Left
#: unmerged, each spelling becomes its own "game" and the entanglement test and
#: the per-game probes both split a single game's frames across two labels.
GAME_ALIASES: Dict[str, str] = {
    "blade ball": "blade-ball",
    "be-a-t-rex": "be-a-trex",
}


def normalize_game(name: Optional[str]) -> str:
    """Canonical game slug: lowercased, whitespace to hyphens, aliases merged."""
    slug = "-".join((name or "").strip().lower().split())
    return GAME_ALIASES.get(slug, slug) or "unknown"


def _decode_str(value: object) -> Optional[str]:
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8", errors="replace")
        except Exception:
            return None
    return str(value) if value is not None else None


# --------------------------------------------------------------------------
# Frames and encoding
# --------------------------------------------------------------------------


def _fitter(resize_mode: str, height: int, width: int):
    """Return the function that maps a decoded frame onto ``(height, width)``.

    Retro clips are all 256x256, so this never mattered there. P2P is the
    opposite case: the subset holds 18 distinct capture widths against a fixed
    480 height, so aspect ratios run from 1.29 to 2.51 -- and they vary *within*
    a game, not just between games.

    ``stretch`` is what the Retro extractors do: resize to the target and let
    the aspect ratio go. On P2P that means the same in-game motion lands at a
    different scale depending on how wide the player's window happened to be,
    which adds a per-session nuisance factor to exactly the signal the probes
    are trying to find.

    ``cover`` scales by the larger of the two ratios and centre-crops the
    overflow, so geometry is preserved and every session arrives at the same
    scale. It is what VideoFlexTok's own preprocessing does, and it costs the
    edges of the wider captures.
    """
    import cv2

    if resize_mode == "stretch":
        def fit(frame):
            return cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)
        return fit

    def fit(frame):
        h, w = frame.shape[:2]
        scale = max(height / h, width / w)
        nh, nw = max(round(h * scale), height), max(round(w * scale), width)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_CUBIC)
        top, left = (nh - height) // 2, (nw - width) // 2
        return resized[top : top + height, left : left + width]

    return fit


def iter_pair_batches(video_path: Path, resolution, batch_size: int,
                      max_frames: Optional[int] = None,
                      resize_mode: str = "cover", pair_stride: int = 1):
    """Yield ``(b, 2, H, W, C)`` float32 batches of frame pairs in ``[0, 1]``.

    Decoding a whole session at once is what the Retro extractors do, but P2P
    sessions run to tens of thousands of frames: at Olaf-World's 272x480 a
    10k-frame session is ~16 GB of float32 before a single pair is encoded, and
    the longest session in the subset is 40984 frames. So pairs are streamed.

    ``pair_stride`` keeps only pairs starting at frames ``0, s, 2s, ...``.
    Sessions are annotated at 20 fps and keys are held for many frames at a
    time, so consecutive pairs are near-duplicates of each other *and* of each
    other's labels; striding trades redundancy the probes cannot use for a
    proportional cut in GPU time. Frames no pair needs are grabbed past without
    being decoded, so the saving is real rather than just fewer encoder calls.
    """
    import cv2
    import numpy as np
    import torch

    height, width = (
        (resolution, resolution) if isinstance(resolution, int) else resolution
    )
    fit = _fitter(resize_mode, height, width)
    cap = cv2.VideoCapture(str(video_path))

    batch: List["np.ndarray"] = []
    prev = None
    idx = 0
    seen = 0

    def convert(raw):
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        if raw.shape[:2] != (height, width):
            raw = fit(raw)
        return np.ascontiguousarray(raw)

    try:
        while max_frames is None or idx < max_frames:
            starts_pair = idx % pair_stride == 0
            ends_pair = (idx - 1) % pair_stride == 0 and idx > 0
            if not (starts_pair or ends_pair):
                if not cap.grab():
                    break
                idx += 1
                continue

            ok, raw = cap.read()
            if not ok:
                break
            seen += 1
            frame = convert(raw)

            if ends_pair and prev is not None:
                batch.append(np.stack([prev, frame]))
                if len(batch) == batch_size:
                    yield torch.from_numpy(np.stack(batch)).float().div_(255.0)
                    batch = []
            prev = frame if starts_pair else None
            idx += 1
    finally:
        cap.release()

    if batch:
        yield torch.from_numpy(np.stack(batch)).float().div_(255.0)
    elif seen < 2:
        raise ValueError(f"{video_path} yielded {seen} frame(s); need at least 2")


def remap_keyboard(pressed: Sequence[str]) -> List[int]:
    """Encode the held key names as a multi-hot row over :data:`P2P_KEYS`.

    Keys outside the paper's ten -- the long tail, and ``Space``, which is
    annotated but not reported -- are dropped, and a frame left with nothing
    held is encoded as ``none``, which *is* a reported class.
    """
    return p2p_multi_hot(pressed)


def encode_batch(model, batch, model_type: str, device: str):
    """Latents for one ``(b, 2, H, W, C)`` batch of frame pairs."""
    import torch

    batch = batch.to(device)
    with torch.no_grad():
        if model_type == "olafworld":
            z = model.encode(batch)["z_mu"]
            # Upstream appends every eval z_mu to `mu_record` and never frees
            # it; without this a long session exhausts host memory.
            if hasattr(model, "mu_record"):
                model.mu_record = None
        else:
            z = model.lam.encode(batch)["z_mu"]
    return z.float().cpu()


def encode_session(model, video: Path, resolution, model_type: str,
                   batch_size: int, device: str,
                   max_frames: Optional[int] = None,
                   resize_mode: str = "cover", pair_stride: int = 1):
    """Stream a whole session through the encoder, one batch of pairs at a time."""
    import torch

    parts = [
        encode_batch(model, batch, model_type, device)
        for batch in iter_pair_batches(video, resolution, batch_size, max_frames,
                                       resize_mode, pair_stride)
    ]
    return torch.cat(parts, dim=0) if parts else None


def load_encoder(args):
    """Load whichever LAM ``--model`` names, from the fetched upstream code."""
    if args.model == "adaworld":
        root = add_upstream_path(args.adaworld_root, "worldmodel")
        try:
            from external.lam.model import LAM
        except ImportError as exc:
            raise upstream_import_error("AdaWorld", root, exc)
        ckpt = resolve_checkpoint(
            args.ckpt or Path(args.checkpoints) / "adaworld" / "lam.ckpt",
            "Little-Podi/AdaWorld",
            "lam.ckpt",
            Path(args.checkpoints) / "adaworld",
            args.allow_download,
        )
        return LAM(ckpt_path=str(ckpt), **LAM_CONFIG).to(args.device).eval()

    root = add_upstream_path(args.olafworld_root)
    try:
        from lam.inference import load_lam_encoder
    except ImportError as exc:
        raise upstream_import_error("Olaf-World", root, exc)
    filename = "lam/lam_vjepa_align.ckpt" if args.variant == "align" else "lam/lam.ckpt"
    ckpt = resolve_checkpoint(
        args.ckpt or Path(args.checkpoints) / "olafworld" / filename,
        "YuxinJ/Olaf-World",
        filename,
        Path(args.checkpoints) / "olafworld",
        args.allow_download,
    )
    return load_lam_encoder(str(ckpt), variant=args.variant, device=args.device).base


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m atomic_action.extract.p2p",
        description="Extract latent actions and keyboard labels from P2P sessions.",
    )
    p.add_argument("--p2p-dir", required=True,
                   help="root holding <uuid>/{annotation.proto, video.mp4}")
    p.add_argument("--save-dir", required=True, help="destination root")
    p.add_argument("--model", default="adaworld", choices=["adaworld", "olafworld"])
    p.add_argument("--variant", default="align", choices=["align", "vae"],
                   help="Olaf-World head (default: align)")
    p.add_argument("--ckpt", default=None, help="checkpoint path")
    p.add_argument("--allow-download", action="store_true",
                   help="fetch the checkpoint from HuggingFace if absent")
    p.add_argument("--resolution", type=int, default=None,
                   help="override input resolution (default: per-model)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--resize-mode", default="cover", choices=["cover", "stretch"],
                   help="how a session's native frame maps onto the model's "
                        "input size (default: %(default)s)")
    p.add_argument("--pair-stride", type=int, default=1,
                   help="keep every Nth frame pair (1 = every consecutive pair)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--sessions-from", default=None,
                   help="session list whose first column is the uuid "
                        "(configs/p2p_sessions.txt); the slice below then applies "
                        "to that list rather than the whole tree")
    p.add_argument("--allow-missing", action="store_true",
                   help="with --sessions-from, extract the listed sessions that are "
                        "present instead of failing (a partial download)")
    p.add_argument("--start-session", type=int, default=0)
    p.add_argument("--end-session", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--quiet", action="store_true")
    # --adaworld-root, --olafworld-root and --checkpoints, like every stage.
    add_path_arguments(p)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    import numpy as np
    import torch

    args = build_parser().parse_args(argv)
    paths = paths_from_args(args)
    args.adaworld_root = paths.adaworld_root
    args.olafworld_root = paths.olafworld_root
    args.checkpoints = paths.checkpoints
    p2p_dir, save_dir = Path(args.p2p_dir), Path(args.save_dir)

    sessions = sorted(d for d in p2p_dir.iterdir() if (d / "annotation.proto").exists())
    if args.sessions_from:
        wanted = [
            line.split()[0]
            for line in Path(args.sessions_from).read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        by_name = {d.name: d for d in sessions}
        missing = [u for u in wanted if u not in by_name]
        if missing and args.allow_missing:
            print(f"[p2p] {len(missing)} listed session(s) not present; "
                  f"extracting the {len(wanted) - len(missing)} that are", flush=True)
            wanted = [u for u in wanted if u in by_name]
            missing = []
        if missing:
            raise SystemExit(
                f"ERROR: {len(missing)} session(s) in {args.sessions_from} are not "
                f"under {p2p_dir}, first: {missing[0]}"
            )
        sessions = [by_name[u] for u in wanted]
    sessions = sessions[args.start_session : args.end_session]
    if not sessions:
        raise SystemExit(f"ERROR: no <uuid>/annotation.proto sessions under {p2p_dir}")

    resolution = args.resolution or (
        ADAWORLD_RESOLUTION if args.model == "adaworld" else OLAFWORLD_RESOLUTION
    )
    model = load_encoder(args)

    done = skipped = failed = 0
    for session in sessions:
        out_file = save_dir / session.name / "latent_actions.pt"
        if out_file.exists() and not args.overwrite:
            skipped += 1
            continue

        video = session / "video.mp4"
        if not video.exists():
            failed += 1
            continue

        try:
            records, metadata = parse_annotation(session / "annotation.proto")
            z_mu = encode_session(
                model, video, resolution, args.model, args.batch_size,
                args.device, args.max_frames, args.resize_mode,
                args.pair_stride,
            )
            if z_mu is None:
                failed += 1
                continue

            # One latent per kept frame pair, so labels are taken from the
            # source frame of each pair -- which, with a stride, is every
            # stride-th record rather than every record.
            sources = list(range(0, len(records), args.pair_stride))
            n = min(z_mu.shape[0], len(sources))
            sources = sources[:n]
            keyboard = np.asarray(
                [remap_keyboard(records[i]["pressed"]) for i in sources],
                dtype=np.int64,
            )
            torch.save(
                {
                    "z_mu": z_mu[:n],
                    "z_var": None,
                    "z_rep": None,
                    "keyboard_labels": torch.from_numpy(keyboard),
                    "keyboard_keys": list(P2P_KEYS),
                    # Row i is the pair (i, i+1); recorded rather than implied
                    # so the visual decoders of Table 21 can find their frames.
                    "src_frames": torch.tensor(sources, dtype=torch.int64),
                    "frames_per_latent": 1,
                    "pair_stride": args.pair_stride,
                    "resize_mode": args.resize_mode,
                    "mouse_floats": torch.tensor(
                        [records[i]["mouse"] for i in sources], dtype=torch.float32
                    ),
                    "mouse_buttons": torch.tensor(
                        [records[i]["button"] for i in sources], dtype=torch.int64
                    ),
                    "metadata": metadata,
                    "game_name": normalize_game((metadata.get("env") or {}).get("game")),
                },
                _ensure(out_file),
            )
            done += 1
            if not args.quiet:
                print(f"[p2p] {session.name}: {n} pairs", flush=True)
        except Exception as exc:
            print(f"[p2p] {session.name}: failed ({exc})")
            failed += 1

    print(f"[p2p] done: {done} extracted, {skipped} skipped, {failed} failed -> {save_dir}")
    return 0 if done or skipped else 1


def _ensure(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    raise SystemExit(main())
