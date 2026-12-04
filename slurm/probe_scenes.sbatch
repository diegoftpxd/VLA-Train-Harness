#!/usr/bin/env bash
# Banco de escenas de la sonda de π0 (docs/probe/Probe Design.md, etapa 1):
# scripts/probe_scenes.py congela el cuadro inicial de cada tarea × semilla de la
# config. ManiSkill renderiza con Vulkan: va en un nodo con GPU (alcanza una chica).
#
# Uso (desde la raíz del repo):
#     sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_scenes.sbatch
#     SCENES_CONFIG=configs/probe/otro.yaml OUT=probe/scenes_otro sbatch slurm/probe_scenes.sbatch
#
#SBATCH --job-name=probe-scenes
#SBATCH --comment="VLA-Train-Harness: banco de escenas de ManiSkill para la sonda de embeddings de pi0"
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

SCENES_CONFIG="${SCENES_CONFIG:-configs/probe/scenes_tabletop.yaml}"
OUT="${OUT:-probe/scenes}"

export UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-maniskill"
export MS_ASSET_DIR="${MS_ASSET_DIR:-${REPO_ROOT}/.maniskill}"

# stdin cerrado: si ManiSkill pide confirmar una descarga, esa tarea falla en vez de colgar.
uv run --extra maniskill python scripts/probe_scenes.py \
    --config "${SCENES_CONFIG}" --out "${OUT}" < /dev/null
