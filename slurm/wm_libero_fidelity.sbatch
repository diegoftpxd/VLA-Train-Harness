#!/usr/bin/env bash
# Fidelidad del world model Wan contra LIBERO (WMAP) y sus tiempos (PERF).
#
# Es la fase 7 de docs/world-model/World Model Implementation Plan.md. Una suite
# por job (SUITE). Levanta en el mismo nodo, por sockets ipc:// propios del job:
#   - un vla-env LIBERO limitado a la suite (venv .venv-env, extra `libero`, EGL),
#   - un vla-wm Wan de la misma suite (venv .venv-wm, extra `wan`, GPU),
#   - Core conectado a los dos (venv .venv-core, configs/core/wm_libero.yaml),
# y corre scripts/check_wm_vs_env.py por Core. Con `perf` en CHECKS, antes de
# levantar vla-wm corre scripts/perf_wm.py en proceso (PERF-01/03/04: necesita la
# GPU para él solo).
#
# Variables:
#   SUITE        libero_spatial | libero_object | libero_goal (libero_spatial).
#   CHECKS       grupos separados por coma: replay, effect, neutral, perf (replay).
#                Cada grupo cabe en la hora de la QOS debug con sus valores por
#                defecto, no todos juntos: ver "Presupuesto" abajo.
#   EPISODES     demos de replay, K (20). EFFECT_EPISODES (5), NEUTRAL_EPISODES (10).
#   PERF_BATCHES max_batch de PERF-01 ("1 4 8"). PERF_SEQUENCES (16), PERF_CHUNKS (10).
#   WM_TIMEOUT_S timeouts.world_model_s de Core y timeout del cliente (3600).
#   DATASET      dataset local con las demos (data/pi0_libero).
#   EXTRA_ARGS   más argumentos para check_wm_vs_env.py.
#   SKIP_SYNC    1 para no sincronizar los tres venvs (ya instalados).
#   OUT_DIR      carpeta de resultados (slurm/logs/<job>-<id>).
#   WM_CUDA_DEVICES  GPU(s) de vla-wm y perf_wm.py (CUDA_VISIBLE_DEVICES); por
#                defecto, las del job. vla-env no se toca: su render EGL usa la
#                GPU por defecto (slurm/last_r1_full.sbatch corre esto en paralelo).
#
# Presupuesto (TITAN RTX, ~6,6 s por ventana de 8 cuadros, job 37632; carga ~2,5 min):
#   replay   K demos de ~140 acciones: ~2 min cada una → K=20 ≈ 45 min.
#   effect   por demo, 3 secuencias de 2 chunks (100 acciones): ~3 min → 5 ≈ 15 min.
#   neutral  280 acciones por inicio: ~4 min → 10 ≈ 40 min.
#   perf     PERF-01 con 1, 4 y 8 (~5 min) y PERF-02 (16 × 280 acciones con
#            max_batch 2: ~35 min). PERF-02 puede no entrar en una hora: pedir
#            más tiempo en otra QOS (sbatch --qos=... --time=...).
#
# Uso (desde la raíz del repo):
#     sbatch slurm/wm_libero_fidelity.sbatch
#     CHECKS=effect,neutral SUITE=libero_goal sbatch slurm/wm_libero_fidelity.sbatch
# Resultados en slurm/logs/wm-libero-fidelity-<JOB>/{wmap.json,perf.json}.
#
#SBATCH --job-name=wm-libero-fidelity
#SBATCH --comment="VLA-Train-Harness: fidelidad del world model Wan contra LIBERO (fase 7)"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --partition=ialab-low-unlimit
#SBATCH --qos=debug
#SBATCH --gres=gpu:titan_rtx:1           # hydra: 24 GB; vla-wm ~15 GiB con batch 2 + render de LIBERO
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

SUITE="${SUITE:-libero_spatial}"
CHECKS="${CHECKS:-replay}"
EPISODES="${EPISODES:-20}"
EFFECT_EPISODES="${EFFECT_EPISODES:-5}"
NEUTRAL_EPISODES="${NEUTRAL_EPISODES:-10}"
PERF_BATCHES="${PERF_BATCHES:-1 4 8}"
PERF_SEQUENCES="${PERF_SEQUENCES:-16}"
PERF_CHUNKS="${PERF_CHUNKS:-10}"
WM_TIMEOUT_S="${WM_TIMEOUT_S:-3600}"
DATASET="${DATASET:-data/pi0_libero}"
WAIT_S="${WAIT_S:-900}"   # vla-wm carga ~2,5 min; el primer reset de LIBERO baja assets
WM_CONFIG="configs/wm/wan_${SUITE}.yaml"
ENV_CONFIG="configs/env/libero.yaml"
NAME="${SLURM_JOB_NAME:-wm-libero-fidelity}-${SLURM_JOB_ID:-local}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/slurm/logs/${NAME}}"
mkdir -p "${OUT_DIR}"

if [[ ! -f "${WM_CONFIG}" ]]; then
    echo "ERROR: no hay config del world model para SUITE=${SUITE} (${WM_CONFIG})." >&2
    exit 1
fi
echo ">> Suite ${SUITE}, grupos ${CHECKS}; resultados en ${OUT_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

JOB_TMP="$(mktemp -d "/tmp/vla-wm-fidelity-${SLURM_JOB_ID:-local}.XXXXXX")"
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

# --- 1. Venvs: se sincronizan UNA vez; los procesos arrancan con --no-sync -------
echo ">> 1/5 Venvs"
if [[ "${SKIP_SYNC:-0}" == "1" ]]; then
    echo "   SKIP_SYNC=1: no se sincronizan."
else
    UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-env" uv sync --extra libero
    UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-core" uv sync
    UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-wm" uv sync --package vla-wm --extra wan
fi
CORE_PY=(env UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-core" uv run --no-sync)
WM_PY=(env ${WM_CUDA_DEVICES:+CUDA_VISIBLE_DEVICES="${WM_CUDA_DEVICES}"} UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-wm" uv run --no-sync)
# vla-env con red: LIBERO baja sus assets a ~/.cache/libero/assets del nodo si faltan.
ENV_PY=(env HF_HUB_OFFLINE=0 UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-env" uv run --no-sync)

# --- 2. Checkpoint en el caché de HF; desde acá, sin red ------------------------
echo ">> 2/5 Checkpoint de ${WM_CONFIG} en ${HF_HOME}"
CHECKPOINT=$("${WM_PY[@]}" python -c "
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))['world_model']['checkpoint'])" "${WM_CONFIG}")
"${WM_PY[@]}" python -c "
import sys
from huggingface_hub import snapshot_download
print('   ', snapshot_download(repo_id=sys.argv[1]))" "${CHECKPOINT}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# --- 3. PERF-01/03/04 en proceso, con la GPU libre ------------------------------
if [[ ",${CHECKS}," == *",perf,"* ]]; then
    echo ">> 3/5 PERF-01/03/04 (max_batch ${PERF_BATCHES})"
    # shellcheck disable=SC2086  # PERF_BATCHES es una lista separada por espacios
    "${WM_PY[@]}" python scripts/perf_wm.py --config "${WM_CONFIG}" \
        --batches ${PERF_BATCHES} --out "${OUT_DIR}/perf.json"
else
    echo ">> 3/5 PERF en proceso: no pedido."
fi

# --- 4. Procesos: vla-env (solo la suite), vla-wm y Core ------------------------
echo ">> 4/5 Arrancando vla-env, vla-wm y Core"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/.libero}"
ENV_SOCKET="${JOB_TMP}/env.ipc"
WM_SOCKET="${JOB_TMP}/wm.ipc"
CORE_SOCKET="${JOB_TMP}/core.ipc"
"${CORE_PY[@]}" python - "${ENV_CONFIG}" "${SUITE}" "configs/core/wm_libero.yaml" \
    "${JOB_TMP}" "${WM_TIMEOUT_S}" <<'EOF'
import sys
from pathlib import Path

import yaml

env_config, suite, core_config, tmp, timeout = sys.argv[1:6]
tmp = Path(tmp)
env = yaml.safe_load(open(env_config))
env["environment"]["suites"] = [suite]  # el spec trae solo las tareas de la suite
env["server"] = {"address": f"ipc://{tmp}/env.ipc"}
(tmp / "env.yaml").write_text(yaml.safe_dump(env))
core = yaml.safe_load(open(core_config))
core["server"] = {"address": f"ipc://{tmp}/core.ipc"}
core["environments"] = [{"id": "libero-0", "address": f"ipc://{tmp}/env.ipc"}]
core["world_model"] = {"address": f"ipc://{tmp}/wm.ipc"}
core["timeouts"]["world_model_s"] = float(timeout)
(tmp / "core.yaml").write_text(yaml.safe_dump(core))
EOF
"${ENV_PY[@]}" vla-env --config "${JOB_TMP}/env.yaml" --address "ipc://${ENV_SOCKET}" &
ENV_PID=$!
PIDS+=("${ENV_PID}")
"${WM_PY[@]}" vla-wm --config "${WM_CONFIG}" --address "ipc://${WM_SOCKET}" &
WM_PID=$!
PIDS+=("${WM_PID}")
"${CORE_PY[@]}" vla-core --config "${JOB_TMP}/core.yaml" &
CORE_PID=$!
PIDS+=("${CORE_PID}")
wait_for_socket "${ENV_SOCKET}" "${ENV_PID}" "vla-env"
wait_for_socket "${WM_SOCKET}" "${WM_PID}" "vla-wm"
wait_for_socket "${CORE_SOCKET}" "${CORE_PID}" "Core"
echo "   listos"

# --- 5. WMAP (y PERF-02) por Core ----------------------------------------------
echo ">> 5/5 check_wm_vs_env.py (${CHECKS})"
STATUS=0
# shellcheck disable=SC2086  # EXTRA_ARGS se parte en palabras a propósito
"${CORE_PY[@]}" python scripts/check_wm_vs_env.py \
    --core-address "ipc://${CORE_SOCKET}" --env-address "ipc://${ENV_SOCKET}" \
    --wm-address "ipc://${WM_SOCKET}" --env-id libero-0 --dataset "${DATASET}" \
    --checks "${CHECKS}" --episodes "${EPISODES}" \
    --effect-episodes "${EFFECT_EPISODES}" --neutral-episodes "${NEUTRAL_EPISODES}" \
    --perf-sequences "${PERF_SEQUENCES}" --perf-chunks "${PERF_CHUNKS}" \
    --timeout-s "${WM_TIMEOUT_S}" --out "${OUT_DIR}/wmap.json" ${EXTRA_ARGS:-} || STATUS=$?

if [[ "${STATUS}" -ne 0 ]]; then
    echo ">> Fidelidad con fallas (${SUITE}, ${CHECKS}); ver ${OUT_DIR}/wmap.json" >&2
    exit "${STATUS}"
fi
echo ">> Fidelidad OK (${SUITE}, ${CHECKS})"
