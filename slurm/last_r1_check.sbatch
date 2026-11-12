#!/usr/bin/env bash
# Chequeo de LaST-R1 con pesos reales (fase 2 de docs/learner/LaST-R1 Implementation Plan.md).
#
# Corre en el venv propio .venv-last (extra `last-r1`; choca con openvla/pi0/wan
# por transformers). La primera vez, instalarlo en el nodo de login:
#     UV_PROJECT_ENVIRONMENT=.venv-last uv sync --package vla-learner --extra last-r1
#
# Corre los tests heavy LAST-H01/H03/H04/H05 (packages/vla_learner/tests/
# test_last_r1_heavy.py): carga con LoRA, act, consistencia de la log-prob en
# bf16, gradientes solo en LoRA y valor, pico de memoria y guardar/cargar.
#
# Variables:
#   LAST_R1_CHECKPOINT  checkpoint (chenhao01/LaST-R1/LaST-R1-RL/last-r1-rl-libero_spatial).
#   SKIP_SYNC           1 para no sincronizar .venv-last.
#
# Uso (desde la raíz del repo):
#     sbatch slurm/last_r1_check.sbatch
#
#SBATCH --job-name=last-r1-check
#SBATCH --comment="VLA-Train-Harness: LaST-R1 con pesos reales (tests heavy)"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --partition=ialab-high-unlimit   # llaima (A40 48 GB); ajustá a tu sitio
#SBATCH --gres=gpu:a40:1
#SBATCH --qos=debug                       # 1 h y UN job por usuario
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --time=1:00:00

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

export LAST_R1_CHECKPOINT="${LAST_R1_CHECKPOINT:-chenhao01/LaST-R1/LaST-R1-RL/last-r1-rl-libero_spatial}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

if [[ "${SKIP_SYNC:-0}" != "1" ]]; then
    echo ">> Sincronizando .venv-last (extra last-r1)"
    UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-last" uv sync --package vla-learner --extra last-r1
fi

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
echo ">> Tests heavy de LaST-R1 con ${LAST_R1_CHECKPOINT}"
UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-last" uv run --no-sync python -m pytest -m heavy -s -v \
    -p no:cacheprovider packages/vla_learner/tests/test_last_r1_heavy.py
