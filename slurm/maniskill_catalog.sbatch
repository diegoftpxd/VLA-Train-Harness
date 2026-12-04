#!/usr/bin/env bash
# Catálogo de TODAS las tareas de ManiSkill3 (scripts/maniskill_catalog.py): por
# cada tarea registrada, EPISODES resets (con reconfigure) y su cuadro inicial desde la
# cámara de render, más un index.html con la descripción, lo que aleatoriza y el
# criterio de éxito de cada una. Las tareas con assets necesitan haberlos bajado antes
# en el login (el nodo de cómputo puede no tener red):
#     MS_ASSET_DIR=.maniskill .venv-maniskill/bin/python -m mani_skill.utils.download_asset all -y
#
# Uso (desde la raíz del repo):
#     sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/maniskill_catalog.sbatch
#     ONLY="PickCube-v1 RoboCasaKitchen-v1" sbatch slurm/maniskill_catalog.sbatch
#
#SBATCH --job-name=maniskill-catalog
#SBATCH --comment="VLA-Train-Harness: catálogo de todas las tareas de ManiSkill3 (cuadros iniciales por semilla)"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --partition=ialab-low            # <-- ajustá a tu sitio
#SBATCH --gres=gpu:1                     # render Vulkan de SAPIEN
#SBATCH --qos=regular
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --time=3:00:00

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

EPISODES="${EPISODES:-10}"
OUT="${OUT:-slurm/logs/maniskill-catalog-${SLURM_JOB_ID:-local}}"

export UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-maniskill"
export MS_ASSET_DIR="${MS_ASSET_DIR:-${REPO_ROOT}/.maniskill}"

# stdin cerrado: si ManiSkill pide confirmar una descarga con input(), falla esa tarea
# en vez de colgar el job.
uv run --extra maniskill python scripts/maniskill_catalog.py \
    --episodes "${EPISODES}" --out "${OUT}" ${ONLY:+--only ${ONLY}} < /dev/null
