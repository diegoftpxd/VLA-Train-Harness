#!/usr/bin/env bash
# Galería de cuadros iniciales de un ambiente ManiSkill3 (scripts/env_gallery.py):
# por cada tarea de la config, EPISODES resets con semillas distintas y su cuadro
# inicial, una grilla por tarea y un catálogo con todas. Para ver qué ejemplos trae
# el ambiente o cómo varía un escenario propio con la semilla.
#
# Uso (desde la raíz del repo):
#     sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/maniskill_gallery.sbatch
#     ENV_CONFIG=configs/env/maniskill_color_cube.yaml EPISODES=20 sbatch slurm/maniskill_gallery.sbatch
#
#SBATCH --job-name=maniskill-gallery
#SBATCH --comment="VLA-Train-Harness: galería de cuadros iniciales de las tareas de ManiSkill3"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --partition=ialab-low            # <-- ajustá a tu sitio
#SBATCH --gres=gpu:1                     # render Vulkan de SAPIEN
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

ENV_CONFIG="${ENV_CONFIG:-configs/env/maniskill_catalog.yaml}"
EPISODES="${EPISODES:-10}"
OUT="${OUT:-slurm/logs/maniskill-gallery-${SLURM_JOB_ID:-local}}"

export UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-maniskill"
export MS_ASSET_DIR="${MS_ASSET_DIR:-${REPO_ROOT}/.maniskill}"

uv run --extra maniskill python scripts/env_gallery.py \
    --config "${ENV_CONFIG}" --episodes "${EPISODES}" --out "${OUT}"
