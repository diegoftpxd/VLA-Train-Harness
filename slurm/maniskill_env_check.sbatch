#!/usr/bin/env bash
# Chequeo del ambiente ManiSkill3 (docs/environment/Environment Design.md, "ManiSkill3").
#
# Corre lo que la máquina de desarrollo no puede (SAPIEN renderiza con Vulkan):
#   1. `vla-env --smoke` con la acción neutra, por cada config: el ambiente
#      arranca, informa formas, rangos y tiempos, y guarda las observaciones;
#   2. la suite ENV + SRVE contra ManiSkill real (test `heavy` genérico,
#      VLA_ENV_CONFIG=<config>), incluido el cambio de tarea.
# Por defecto prueba las tareas incluidas y el escenario propio de ejemplo.
#
# La primera vez, el venv se crea en el nodo de login (baja SAPIEN y torch):
#     UV_PROJECT_ENVIRONMENT=.venv-maniskill uv sync --extra maniskill
#
# Uso (desde la raíz del repo):
#     sbatch slurm/maniskill_env_check.sbatch
#     sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/maniskill_env_check.sbatch
#     ENV_CONFIGS="configs/env/maniskill_color_cube.yaml" STEPS=50 sbatch slurm/maniskill_env_check.sbatch
#
#SBATCH --job-name=maniskill-env-check
#SBATCH --comment="VLA-Train-Harness: chequeo del Environment ManiSkill3 (smoke, suite ENV/SRVE)"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --partition=ialab-low            # <-- ajustá a tu sitio (verificado en scylla, job 42332)
#SBATCH --gres=gpu:1                     # render Vulkan de SAPIEN (la física corre en CPU)
#SBATCH --qos=regular                    # ialab-low no admite debug
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --time=1:00:00

# Slurm copia este script a un spool temporal, así que "$0" NO apunta al repo.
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

ENV_CONFIGS="${ENV_CONFIGS:-configs/env/maniskill.yaml configs/env/maniskill_color_cube.yaml}"
STEPS="${STEPS:-20}"
OUT="${OUT:-slurm/logs/maniskill-env-check-${SLURM_JOB_ID:-local}}"

# Venv propio: el extra `maniskill` no pisa las dependencias de los otros procesos.
export UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-maniskill"
# Assets de ManiSkill (si una tarea los pide) dentro del repo, no en el home.
export MS_ASSET_DIR="${MS_ASSET_DIR:-${REPO_ROOT}/.maniskill}"

echo ">> Vulkan visible para SAPIEN:"
nvidia-smi -L || true

for CONFIG in ${ENV_CONFIGS}; do
    NOMBRE="$(basename "${CONFIG}" .yaml)"
    echo ">> Smoke: ${CONFIG} (${STEPS} pasos), observaciones en ${OUT}/${NOMBRE}"
    uv run --extra maniskill vla-env --config "${CONFIG}" --smoke "${STEPS}" --save "${OUT}/${NOMBRE}"

    echo ">> Suites ENV + SRVE contra ${CONFIG}"
    VLA_ENV_CONFIG="${CONFIG}" uv run --extra maniskill pytest -m heavy \
        packages/vla_env/tests/test_env_from_config.py
done

echo ">> Chequeo de ManiSkill OK."
