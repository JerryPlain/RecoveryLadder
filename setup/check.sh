#!/bin/bash
# Is everything that setup/install.sh installs in place, at the pinned versions? No GPU, no internet.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
pinned() { sed -n "s/^$1=\([0-9a-f]*\).*/\1/p" "$LADDER/setup/install.sh"; }
missing=0
check() {  # check <what> <command ...>
    if "${@:2}" > /dev/null 2>&1; then echo "  ok       $1"; else echo "  MISSING  $1"; missing=1; fi
}
at() { [ "$(git -C "$1" rev-parse HEAD)" = "$(pinned "$2")" ]; }
scenes() { (cd "$LIBERO_PRO_DIR" && sha256sum --quiet -c "$LADDER/setup/libero_pro.sha256"); }

echo "needed by everything"
check "openpi at its commit" at "$OPENPI_DIR" OPENPI_COMMIT
check "LIBERO at its commit" at "$OPENPI_DIR/third_party/libero" LIBERO_COMMIT
check "LIBERO-PRO's swapped scenes" scenes
check "the simulator's environment" env MUJOCO_GL=disable "$LIBERO_PYTHON" -c "
import mujoco, robosuite, openpi_client; from recoveryladder import episodes
assert (mujoco.__version__, robosuite.__version__) == ('3.2.3', '1.4.1'); assert len(list(episodes.askew(0, 'debug'))) == 20"
check "the models' environment" "$MODELS_PYTHON" -c "
from openpi.training import config; config.get_config('pi05_libero'); import recoveryladder.correct.checkpoint"
check "pi0.5's weights" test -d "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero/params"
check "the first rung's weights (checkpoints/README.md)" test -f "$LADDER/checkpoints/t0/world_model.pt"
echo "needed by the agent only"
check "Fast-RUA at its commit" at "$FAST_RUA_DIR" FAST_RUA_COMMIT
check "its harness" env PYTHONPATH="$FAST_RUA_DIR/harness/src" "$FAST_RUA_DIR/.venv-agent/bin/python" -c "import rua_harness.benches.run"
check "the segmentation model's environment" test -x "$FAST_RUA_DIR/.venv-sam3/bin/python"
check "sam3.pt" test -f "${SAM3_CHECKPOINT:-$LADDER_EXTERNAL/sam3/sam3.pt}"
exit $missing
