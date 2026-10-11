#!/usr/bin/env bash
# Download the AdaWorld and Olaf-World LAM checkpoints at the Hugging Face
# revisions the paper used. VideoFlexTok downloads its weights on first use, at
# the revision pinned in atomic_action/extract/common.py.
#
#   scripts/fetch_checkpoints.sh [CHECKPOINT_DIR]
#
# Run on a machine with network access; the extractors download only when
# passed --allow-download.
set -euo pipefail

CKPT_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/checkpoints}"
mkdir -p "$CKPT_ROOT"

python - "$CKPT_ROOT" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from atomic_action.extract.common import HF_REVISIONS

root = Path(sys.argv[1])
targets = [
    ("Little-Podi/AdaWorld", "lam.ckpt", root / "adaworld"),
    ("YuxinJ/Olaf-World", "lam/lam.ckpt", root / "olafworld"),
    ("YuxinJ/Olaf-World", "lam/lam_vjepa_align.ckpt", root / "olafworld"),
]
for repo, filename, dest in targets:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"==> {repo}:{filename} @ {HF_REVISIONS[repo][:7]}")
    print("   ", hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest),
                                revision=HF_REVISIONS[repo]))
PY

echo
echo "Checkpoints are in $CKPT_ROOT"
