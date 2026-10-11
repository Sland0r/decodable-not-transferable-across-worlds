#!/usr/bin/env bash
# Fetch the upstream model code that latent extraction (stage 2) needs, at the
# commits the paper used.
#
# The repositories are not vendored: AdaWorld is Apache-2.0, Olaf-World is MIT,
# and ml-videoflextok is under the Apple/EPFL Sample Code License (non-commercial
# use only); see THIRD_PARTY_NOTICES.md.
#
#   scripts/fetch_upstream.sh [THIRD_PARTY_DIR]
#
# Run `pip install -e third_party/ml-videoflextok` afterwards in the environment
# used for VideoFlexTok extraction (see docs/REPRODUCTION.md).
set -euo pipefail

THIRD_PARTY="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/third_party}"

ADAWORLD_REPO="https://github.com/Little-Podi/AdaWorld.git"
ADAWORLD_REF="fe3701e607d025376b54aad28d04121f592ddbb3"
OLAFWORLD_REPO="https://github.com/showlab/Olaf-World.git"
OLAFWORLD_REF="3729342d42722e8c2d3ac8db2bc5f53c09d30d08"
VIDEOFLEXTOK_REPO="https://github.com/apple-aiml-research/ml-videoflextok.git"
VIDEOFLEXTOK_REF="4fd72ec0c0c8c05f879012cce285d5a14c81920f"

mkdir -p "$THIRD_PARTY"

clone_at() {
    local repo="$1" ref="$2" dest="$3"
    if [ ! -d "$dest/.git" ]; then
        echo "==> cloning $repo"
        git clone --quiet "$repo" "$dest"
    fi
    git -C "$dest" fetch --quiet origin
    git -C "$dest" checkout --quiet "$ref"
    echo "    $dest @ $(git -C "$dest" rev-parse --short HEAD)"
}

clone_at "$ADAWORLD_REPO"     "$ADAWORLD_REF"     "$THIRD_PARTY/AdaWorld"
clone_at "$OLAFWORLD_REPO"    "$OLAFWORLD_REF"    "$THIRD_PARTY/Olaf-World"
clone_at "$VIDEOFLEXTOK_REPO" "$VIDEOFLEXTOK_REF" "$THIRD_PARTY/ml-videoflextok"

cat <<MSG

Upstream code is in $THIRD_PARTY. The default paths (configs/paths.example.yaml)
already point there; otherwise pass --adaworld-root / --olafworld-root.

Next:
  pip install -e $THIRD_PARTY/ml-videoflextok   # in the VideoFlexTok environment
  scripts/fetch_checkpoints.sh
MSG
