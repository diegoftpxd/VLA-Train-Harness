#!/usr/bin/env bash
# GRPO de LaST-R1 en lazo cerrado sobre el world model Wan de LIBERO (fase 4 de
# docs/learner/LaST-R1 Implementation Plan.md).
#
# Levanta en el mismo nodo, por sockets ipc:// propios del job:
#   - vla-env LIBERO (.venv-env, render EGL en la GPU): los inicios reales (`reset`);
#   - vla-wm Wan (.venv-wm, GPU): imagina cada chunk (`rollout_step`);
#   - vla-core (CPU, .venv-core): `simulate_step` + recompensa de éxito (×5);
#   - vla-learner LaST-R1 con LoRA (.venv-last, misma GPU): conduce el ciclo
#       reset real → act → simulate_step → act → … hasta terminar, y actualiza con GRPO.
#
# Variables:
#   SUITE        libero_spatial | libero_object | libero_goal (la del WM).
#   ITERATIONS   iteraciones del Learner (2: smoke del ciclo).
#   GROUP_SIZE   secuencias por inicio (4).  MAX_CHUNKS (35).
#   LEARNER_CONFIG (configs/last_r1_grpo_wm.yaml), SKIP_SYNC (0).
#
# Uso (desde la raíz del repo):
#     sbatch slurm/last_r1_grpo_wm.sbatch
#     ITERATIONS=50 GROUP_SIZE=8 sbatch slurm/last_r1_grpo_wm.sbatch
#
#SBATCH --job-name=last-r1-grpo-wm
#SBATCH --comment="VLA-Train-Harness: GRPO de LaST-R1 en el world model Wan (lazo cerrado)"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --partition=ialab-high-unlimit   # llaima; ajustá a tu sitio
#SBATCH --gres=gpu:a40:1                 # una A40 (48 GB) para todo: vla-wm ~15 GiB + LaST-R1 ~12 GiB + render EGL de LIBERO
#SBATCH --qos=debug                       # 1 h y UN job por usuario: no mandar junto con last_r1_check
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

SUITE="${SUITE:-libero_spatial}"
ITERATIONS="${ITERATIONS:-2}"
GROUP_SIZE="${GROUP_SIZE:-4}"
MAX_CHUNKS="${MAX_CHUNKS:-35}"
LEARNER_CONFIG="${LEARNER_CONFIG:-configs/last_r1_grpo_wm.yaml}"
WM_CONFIG="configs/wm/wan_${SUITE}.yaml"
WAIT_S="${WAIT_S:-900}"
NAME="${SLURM_JOB_NAME:-last-r1-grpo-wm}-${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

JOB_TMP="$(mktemp -d "/tmp/vla-last-r1-${SLURM_JOB_ID:-local}.XXXXXX")"
PIDS=()
cleanup() {
    echo ">> Bajando procesos: ${PIDS[*]:-ninguno}"
    for pid in "${PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done
    wait 2>/dev/null || true
    rm -rf "${JOB_TMP}"
}
trap cleanup EXIT

wait_for_socket() {  # wait_for_socket RUTA PID NOMBRE
    for _ in $(seq "${WAIT_S}"); do
        [[ -S "$1" ]] && return 0
        if ! kill -0 "$2" 2>/dev/null; then
            echo "ERROR: ${3} terminó antes de abrir $1 (ver .err)." >&2
            exit 1
        fi
        sleep 1
    done
    echo "ERROR: ${3} no abrió $1 tras ${WAIT_S}s." >&2
    exit 1
}

echo ">> 1/3 Venvs"
if [[ "${SKIP_SYNC:-0}" != "1" ]]; then
    UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-env" uv sync --extra libero
    UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-core" uv sync
    UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-wm" uv sync --package vla-wm --extra wan
    UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-last" uv sync --package vla-learner --extra last-r1
fi
CORE_PY=(env UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-core" uv run --no-sync)
# Los tres comparten la GPU del job: vla-env la necesita para el render EGL de MuJoCo.
WM_PY=(env UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-wm" uv run --no-sync)
ENV_PY=(env UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-env" uv run --no-sync)
LEARNER_PY=(env UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-last" uv run --no-sync)

echo ">> 2/3 Configs del job y procesos"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/.libero}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
"${CORE_PY[@]}" python - "${SUITE}" "${JOB_TMP}" "${LEARNER_CONFIG}" "${GROUP_SIZE}" \
    "${MAX_CHUNKS}" "slurm/logs/${NAME}" <<'EOF'
import sys
from pathlib import Path

import yaml

suite, tmp, learner_config, group, max_chunks, ckpt = sys.argv[1:7]
tmp = Path(tmp)
env = yaml.safe_load(open("configs/env/libero.yaml"))
env["environment"]["suites"] = [suite]
(tmp / "env.yaml").write_text(yaml.safe_dump(env))
core = yaml.safe_load(open("configs/core/last_r1_wm.yaml"))
core["server"] = {"address": f"ipc://{tmp}/core.ipc"}
core["environments"] = [{"id": "libero-0", "address": f"ipc://{tmp}/env.ipc"}]
core["world_model"] = {"address": f"ipc://{tmp}/wm.ipc"}
(tmp / "core.yaml").write_text(yaml.safe_dump(core))
learner = yaml.safe_load(open(learner_config))
learner["core"]["address"] = f"ipc://{tmp}/core.ipc"
learner["data"]["group_size"] = int(group)
learner["data"]["max_chunks"] = int(max_chunks)
learner["checkpoint"]["directory"] = f"{ckpt}/checkpoints"
(tmp / "learner.yaml").write_text(yaml.safe_dump(learner))
EOF
"${ENV_PY[@]}" vla-env --config "${JOB_TMP}/env.yaml" --address "ipc://${JOB_TMP}/env.ipc" &
PIDS+=($!); ENV_PID=$!
"${WM_PY[@]}" vla-wm --config "${WM_CONFIG}" --address "ipc://${JOB_TMP}/wm.ipc" &
PIDS+=($!); WM_PID=$!
"${CORE_PY[@]}" vla-core --config "${JOB_TMP}/core.yaml" &
PIDS+=($!); CORE_PID=$!
wait_for_socket "${JOB_TMP}/env.ipc" "${ENV_PID}" "vla-env"
wait_for_socket "${JOB_TMP}/wm.ipc" "${WM_PID}" "vla-wm"
wait_for_socket "${JOB_TMP}/core.ipc" "${CORE_PID}" "Core"

echo ">> 3/3 Learner LaST-R1: ${ITERATIONS} iteraciones, grupos de ${GROUP_SIZE}"
"${LEARNER_PY[@]}" vla-learner --config "${JOB_TMP}/learner.yaml" --iterations "${ITERATIONS}"
echo ">> GRPO en el world model terminado."
