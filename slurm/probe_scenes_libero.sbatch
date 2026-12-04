#!/usr/bin/env bash
# Banco de escenas LIBERO de la sonda de π0 (docs/probe/Probe Design.md, etapa 1):
# scripts/probe_scenes.py congela el cuadro inicial de cada tarea × semilla de la
# config. MuJoCo renderiza con EGL: va en un nodo con GPU (alcanza una chica).
#
# Uso (desde la raíz del repo):
#     sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_scenes_libero.sbatch
#     SCENES_CONFIG=configs/probe/otro.yaml OUT=probe/scenes_otro sbatch slurm/probe_scenes_libero.sbatch
#
#SBATCH --job-name=probe-scenes-libero
#SBATCH --comment="VLA-Train-Harness: banco de escenas de LIBERO para la sonda de embeddings de pi0"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --partition=ialab-low            # <-- ajustá a tu sitio
#SBATCH --gres=gpu:1                     # render EGL de MuJoCo
#SBATCH --qos=regular
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --time=0:30:00

_COMMON=""
for _d in "${REPO_ROOT:-}/slurm" "${SLURM_SUBMIT_DIR:-}/slurm" "$(dirname "$0")"; do
    if [[ -f "${_d}/common.sh" ]]; then _COMMON="${_d}/common.sh"; break; fi
done
if [[ -z "${_COMMON}" ]]; then
    echo "ERROR: no encuentro slurm/common.sh (mandá el job desde la raíz del repo o exportá REPO_ROOT)." >&2
    exit 1
fi
source "${_COMMON}"
mkdir -p slurm/logs

SCENES_CONFIG="${SCENES_CONFIG:-configs/probe/scenes_libero.yaml}"
OUT="${OUT:-probe/scenes_libero}"

export UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-env"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/.libero}"

uv run --extra libero python scripts/probe_scenes.py \
    --config "${SCENES_CONFIG}" --out "${OUT}" < /dev/null
