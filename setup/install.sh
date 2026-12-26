#!/bin/bash
# Install what the ladder stands on, at pinned versions, into $LADDER_EXTERNAL (default: external/). Needs uv, git and the internet, no
# GPU. Finished steps are skipped, so it can be run again.
#
#   bash setup/install.sh            openpi with LIBERO, LIBERO-PRO's swapped scenes, the weights of pi0.5 and of the image encoder
#   bash setup/install.sh agent      also Fast-RUA, the agent of the second rung (its model has 27 billion parameters)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
LIBERO_COMMIT=f78abd68ee283de9f9be3c8f7e2a9ad60246e95c                      # the one that openpi pins
LIBERO_PRO=https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/c86fc3b8293185a6f373677018ff3e37f8391602
FAST_RUA_COMMIT=2f4056a5d9bb1f208b6ac9e33d5209bb525ca67f
mkdir -p "$LADDER_EXTERNAL" "$OPENPI_DATA_HOME" "$HF_HOME" "$LIBERO_CONFIG_PATH"

echo "== openpi and LIBERO"
[ -d "$OPENPI_DIR/.git" ] || git clone https://github.com/Physical-Intelligence/openpi.git "$OPENPI_DIR"
git -C "$OPENPI_DIR" checkout --quiet "$OPENPI_COMMIT"
git -C "$OPENPI_DIR" submodule update --init --recursive
[ "$(git -C "$OPENPI_DIR/third_party/libero" rev-parse HEAD)" = "$LIBERO_COMMIT" ]

echo "== the models' environment (openpi's README, Installation)"
(cd "$OPENPI_DIR" && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .)

echo "== the simulator's environment (openpi's examples/libero/README.md, Without Docker)"
(
    cd "$OPENPI_DIR"
    [ -x examples/libero/.venv/bin/python ] || uv venv --python 3.8 examples/libero/.venv
    source examples/libero/.venv/bin/activate
    uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
    uv pip install -e packages/openpi-client -e third_party/libero pytest
)
# the first import asks for a dataset path; N keeps the default
[ -f "$LIBERO_CONFIG_PATH/config.yaml" ] || echo N | "$LIBERO_PYTHON" -c "import libero.libero"

echo "== LIBERO-PRO's swapped scenes: twenty small files"
while read -r _ file; do
    [ -f "$LIBERO_PRO_DIR/$file" ] || curl -sSfL --create-dirs -o "$LIBERO_PRO_DIR/$file" "$LIBERO_PRO/$file"
done < "$LADDER/setup/libero_pro.sha256"
(cd "$LIBERO_PRO_DIR" && sha256sum --quiet -c "$LADDER/setup/libero_pro.sha256")

echo "== the weights of pi0.5 on LIBERO, its tokenizer, and the image encoder"
"$MODELS_PYTHON" - <<'EOF'
from huggingface_hub import snapshot_download
from openpi.shared import download

from recoveryladder.correct.features import ENCODER, REVISION

print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero", token="anon"))
print(download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"}))
print(snapshot_download(ENCODER, revision=REVISION))
EOF

if [ "${1:-}" = agent ]; then
    echo "== Fast-RUA"
    [ -d "$FAST_RUA_DIR/.git" ] || git clone https://github.com/roboterax/Fast-RUA "$FAST_RUA_DIR"
    git -C "$FAST_RUA_DIR" checkout --quiet "$FAST_RUA_COMMIT"
    [ -x "$FAST_RUA_DIR/.venv-agent/bin/python" ] || uv venv --python 3.11 "$FAST_RUA_DIR/.venv-agent"
    uv pip install --python "$FAST_RUA_DIR/.venv-agent/bin/python" -r "$FAST_RUA_DIR/harness/requirements.txt"
    [ -x "$FAST_RUA_DIR/.venv-sam3/bin/python" ] || uv venv --python 3.11 "$FAST_RUA_DIR/.venv-sam3"
    uv pip install --python "$FAST_RUA_DIR/.venv-sam3/bin/python" torch==2.7.0 torchvision==0.22.0 timm==1.0.32 numpy==1.26.4 \
        pillow einops pycocotools psutil "git+https://github.com/facebookresearch/sam3@e5c4f025d249bee7882e25251e6c331f3830d101"
    # robosuite's camera tools import h5py, which openpi's environment lacks; it goes beside that environment, not into it
    uv pip install --python "$LIBERO_PYTHON" --target "$LADDER_EXTERNAL/agent-deps" --no-deps h5py==3.11.0
    echo "To fetch by hand: sam3.pt from huggingface.co/facebook/sam3 (after accepting its licence), into $LADDER_EXTERNAL/sam3/;"
    echo "the agent's model, huggingface.co/Haodong082399/Fast-RUA-27B-RL; and a Python with vLLM 0.26 to serve it (slurm/agent.sbatch)."
fi
echo "done; bash setup/check.sh tells whether everything is in place"
