# The environment of everything here:   source setup/env.sh
#
# Nothing is installed into this repository's own folder except external/, and that can live elsewhere: set LADDER_EXTERNAL first.
# The simulator (Python 3.8) and the models (Python 3.11) have an environment each, both openpi's own.

LADDER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LADDER
export LADDER_EXTERNAL="${LADDER_EXTERNAL:-$LADDER/external}"

export OPENPI_DIR="${OPENPI_DIR:-$LADDER_EXTERNAL/openpi}"
export LIBERO_PRO_DIR="${LIBERO_PRO_DIR:-$LADDER_EXTERNAL/LIBERO-PRO}"
export FAST_RUA_DIR="${FAST_RUA_DIR:-$LADDER_EXTERNAL/Fast-RUA}"
export MODELS_PYTHON="${MODELS_PYTHON:-$OPENPI_DIR/.venv/bin/python}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-$OPENPI_DIR/examples/libero/.venv/bin/python}"

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$LADDER_EXTERNAL/cache/openpi}"       # pi0.5's weights
export HF_HOME="${HF_HOME:-$LADDER_EXTERNAL/cache/huggingface}"                     # the image encoder, the agent's model
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE                                    # older settings that would override HF_HOME
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$LADDER_EXTERNAL/cache/libero}"   # LIBERO's paths, instead of ~/.libero
export PYTHONPATH="$LADDER/src:$OPENPI_DIR/third_party/libero:$LADDER_EXTERNAL/agent-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1

# By default JAX picks its GPU algorithms anew in every process, and the policy's actions differ by about 1e-3 from one to the next. With
# deterministic ones an episode repeats bit for bit, at 0.23 s instead of 0.14 s per query.
export XLA_FLAGS="--xla_gpu_deterministic_ops=true"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
