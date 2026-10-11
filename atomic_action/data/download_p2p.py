"""Stage 1: download the Open-P2P sessions the paper uses.

The subset is listed in ``configs/p2p_sessions.txt`` (291 sessions, 999,720
frame pairs, 15 games). The sessions live inside the ``dataset/batch_*.tar.gz``
archives of the Hugging Face dataset ``elefantai/p2p-full-data`` (public,
"Modified MIT" licence; see ``THIRD_PARTY_NOTICES.md``), about 13 GB each. This
module streams each needed archive at the pinned revision and writes only
``<uuid>/annotation.proto`` and ``<uuid>/video.mp4`` of the listed sessions to
``<out>/<uuid>/``; nothing else is kept on disk. A batch is read only up to its
last listed session, using the archive position recorded in the session list.

    python -m atomic_action.data.download_p2p --out data/open-p2p-subset
    python -m atomic_action.data.download_p2p --limit 2     # a quick subset

Already-complete sessions are skipped, so an interrupted download resumes.
"""

from __future__ import annotations

import argparse
import re
import shutil
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..config import REPO_ROOT, add_path_arguments, paths_from_args

REPO_ID = "elefantai/p2p-full-data"
REVISION = "1553d6b8190d270dcd256528ffa2066098225dba"
SESSIONS_FILE = REPO_ROOT / "configs" / "p2p_sessions.txt"

#: The two files of a session the extractor reads.
KEEP_FILES = ("annotation.proto", "video.mp4")

_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@dataclass(frozen=True)
class Session:
    uuid: str
    game: str
    pairs: int
    batch: str
    position: int


def read_sessions(path: Path = SESSIONS_FILE) -> List[Session]:
    """Parse the tab-separated session list (``#`` lines are comments)."""
    sessions = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        uuid, game, pairs, batch, position = line.split("\t")[:5]
        if not _UUID.match(uuid):
            raise ValueError(f"{path}: malformed session id {uuid!r}")
        sessions.append(Session(uuid, game, int(pairs), batch, int(position)))
    return sessions


def select(sessions: Sequence[Session], limit: Optional[int]) -> List[Session]:
    """The sessions to fetch: all, or the ``limit`` cheapest to reach in archive order."""
    if limit is None:
        return list(sessions)
    return sorted(sessions, key=lambda s: (s.batch, s.position))[:limit]


def is_complete(out: Path, uuid: str) -> bool:
    return all((out / uuid / name).is_file() for name in KEEP_FILES)


def _open_archive(batch: str):
    try:
        from huggingface_hub import HfFileSystem
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit("ERROR: download-p2p needs huggingface_hub "
                         "(pip install -e '.[fetch]')") from exc
    path = f"datasets/{REPO_ID}/dataset/batch_{batch}.tar.gz"
    return HfFileSystem().open(path, "rb", revision=REVISION, block_size=8 << 20)


def fetch_batch(batch: str, wanted: Sequence[Session], out: Path, verbose: bool = True) -> int:
    """Stream one archive and write the wanted sessions' files; returns sessions done."""
    todo = {s.uuid: set(KEEP_FILES) for s in wanted}
    done = 0
    with _open_archive(batch) as fh, tarfile.open(fileobj=fh, mode="r|gz") as tar:
        for member in tar:
            parts = member.name.strip("/").split("/")
            if len(parts) != 2 or parts[0] not in todo or parts[1] not in todo[parts[0]]:
                continue
            if not member.isfile():
                continue
            uuid, name = parts
            dest = out / uuid / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tar.extractfile(member) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, length=8 << 20)
            tmp.replace(dest)
            todo[uuid].discard(name)
            if not todo[uuid]:
                del todo[uuid]
                done += 1
                if verbose:
                    print(f"[p2p] batch {batch}: {uuid} ({done}/{len(wanted)})", flush=True)
            if not todo:
                break
    if todo:
        raise RuntimeError(f"batch {batch}: {len(todo)} listed session(s) not found in the "
                           f"archive, first: {next(iter(todo))}")
    return done


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m atomic_action.data.download_p2p",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=None, metavar="DIR",
                   help="destination (default: paths.p2p_root)")
    p.add_argument("--sessions", default=str(SESSIONS_FILE),
                   help="session list (default: configs/p2p_sessions.txt)")
    p.add_argument("--limit", type=int, default=None,
                   help="fetch only the first N sessions in archive order (a quick subset)")
    p.add_argument("--dry-run", action="store_true",
                   help="print the archives and sessions that would be fetched")
    p.add_argument("--quiet", action="store_true")
    add_path_arguments(p)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out) if args.out else paths_from_args(args).p2p_root
    sessions = select(read_sessions(Path(args.sessions)), args.limit)
    pending = [s for s in sessions if not is_complete(out, s.uuid)]

    by_batch: Dict[str, List[Session]] = defaultdict(list)
    for s in pending:
        by_batch[s.batch].append(s)
    print(f"[p2p] {len(sessions)} session(s) listed, {len(sessions) - len(pending)} already "
          f"in {out}; {len(pending)} to fetch from {len(by_batch)} archive(s) of "
          f"{REPO_ID}@{REVISION[:7]}", flush=True)
    for batch, wanted in sorted(by_batch.items()):
        print(f"[p2p]   batch_{batch}.tar.gz: {len(wanted)} session(s), read up to member "
              f"#{max(s.position for s in wanted)} of the archive", flush=True)
    if args.dry_run:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    for batch, wanted in sorted(by_batch.items()):
        fetch_batch(batch, wanted, out, verbose=not args.quiet)
    missing = [s.uuid for s in sessions if not is_complete(out, s.uuid)]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} session(s) incomplete, first: {missing[0]}")
    print(f"[p2p] {len(sessions)} session(s) complete under {out} "
          f"({sum(s.pairs for s in sessions)} frame pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
