#!/usr/bin/env bash
# Chequeo del world model de WoVR/RLinf (Wan2.2) para LIBERO, con pesos reales.
#
# Es el cierre de cluster de la fase 6 (docs/world-model/World Model Implementation
# Plan.md). Corre en el venv propio .venv-wm (extra `wan`; choca con openvla/pi0
# por transformers):
#   1. sincroniza .venv-wm (la primera vez conviene hacerlo en el nodo de login:
#      resolver y bajar todo tarda ~20 min sobre NFS; ver slurm/README.md);
#   2. baja el checkpoint al caché de HF (HF_HOME=.hf_cache), si falta;
#   3. corre `vla-wm --smoke` con `--record` (videos en slurm/logs/<job>/) e
#      informa el tiempo por acción imaginada;
#   4. corre los tests heavy: LIBWM-04 y 06 (test_wm_wan.py) y LIBWM-05, las suites
#      WM y WSRV contra el modelo de la config (test_wm_from_config.py).
#
# Variables:
#   CONFIG      YAML del world model (configs/wm/wan_libero_spatial.yaml).
#   SMOKE_SEQS  secuencias del smoke (1).
#   SKIP_SYNC   1 para no sincronizar .venv-wm (ya instalado).
#
# Uso (desde la raíz del repo):
#     sbatch slurm/wm_libero_check.sbatch
#     CONFIG=configs/wm/wan_libero_goal.yaml sbatch slurm/wm_libero_check.sbatch
#
# La QOS debug corta a la hora: la carga son ~2,5 min, cada ventana de 8 cuadros
# ~5 s en una TITAN RTX (job 37586) y los tests heavy unos 15 min. La primera
# descarga del checkpoint (~14 GB) puede no entrar: conviene bajarlo antes (paso 2
# a mano, ver slurm/README.md).
#
#SBATCH --job-name=wm-libero-check
#SBATCH --comment="VLA-Train-Harness: chequeo del world model Wan para LIBERO (fase 6)"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --partition=ialab-low-unlimit
#SBATCH --qos=debug
#SBATCH --gres=gpu:titan_rtx:1           # hydra: 24 GB; el pico con batch 1 fue 13,5 GiB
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

CONFIG="${CONFIG:-configs/wm/wan_libero_spatial.yaml}"
SMOKE_SEQS="${SMOKE_SEQS:-1}"
NAME="${SLURM_JOB_NAME:-wm-libero-check}-${SLURM_JOB_ID:-local}"
RECORD_DIR="${REPO_ROOT}/slurm/logs/${NAME}"
export UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-wm"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo ">> 1/4 .venv-wm"
if [[ "${SKIP_SYNC:-0}" == "1" ]]; then
    echo "   SKIP_SYNC=1: no se sincroniza."
else
    uv sync --package vla-wm --extra wan
fi

echo ">> 2/4 Checkpoint de ${CONFIG} en ${HF_HOME}"
CHECKPOINT=$(uv run --no-sync python -c "
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))['world_model']['checkpoint'])" "${CONFIG}")
uv run --no-sync python -c "
import sys
from huggingface_hub import snapshot_download
print('   ', snapshot_download(repo_id=sys.argv[1]))" "${CHECKPOINT}"
# Con todo en el caché, los modelos que arman los tests no consultan la red.
export HF_HUB_OFFLINE=1

echo ">> 3/4 Smoke (${SMOKE_SEQS} secuencia/s), videos en ${RECORD_DIR}"
uv run --no-sync vla-wm --config "${CONFIG}" --smoke "${SMOKE_SEQS}" --record "${RECORD_DIR}"
ls -l "${RECORD_DIR}"

echo ">> 4/4 Tests heavy (LIBWM-04…06, WM y WSRV)"
VLA_WM_CONFIG="${CONFIG}" uv run --no-sync pytest -m heavy -s -v -p no:cacheprovider \
    packages/vla_wm/tests/test_wm_wan.py packages/vla_wm/tests/test_wm_from_config.py

echo ">> Chequeo del world model OK (${CONFIG})"
