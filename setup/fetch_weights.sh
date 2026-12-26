#!/bin/bash
# The first rung's weights from the release weights-v1.0, into checkpoints/, checked against their checksums.
#   bash setup/fetch_weights.sh [t0 t3 t5 t9]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../checkpoints"
REPO=JerryPlain/RecoveryLadder TAG=weights-v1.0
for task in "${@:-t0 t3 t5 t9}"; do for t in $task; do
    if [ ! -f "$t/world_model.pt" ]; then
        if gh auth status > /dev/null 2>&1; then
            gh release download "$TAG" --repo "$REPO" --pattern "$t.tar" --clobber
        else
            curl -fL -o "$t.tar" "https://github.com/$REPO/releases/download/$TAG/$t.tar"
        fi
        tar -xf "$t.tar" && rm "$t.tar"
    fi
    grep " $t/" SHA256SUMS | sha256sum --quiet -c -
    echo "$t is in place"
done; done
