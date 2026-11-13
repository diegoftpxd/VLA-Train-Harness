#!/usr/bin/env bash
# LaST-R1 de punta a punta en un solo job, guardando todo lo necesario para depurar.
#
# Una A40 (48 GB) compartida: la GPU "WM" (vla-wm Wan, ~15 GiB) y la GPU "VLA"
# (LaST-R1 con LoRA, ~12 GiB) son la misma; pico estimado ~33 GiB con la
# fidelidad en paralelo. Con dos GPUs (--gres=gpu:2) se reparten solas. Los vla-env de
# LIBERO renderizan con EGL en la GPU por defecto (no se les toca CUDA_VISIBLE_DEVICES).
# Etapas (cada una con su log; una falla se registra y se sigue con la próxima):
#
#   0  meta          git, uv.lock, nvidia-smi, paquetes de cada venv, scontrol.
#   En paralelo:
#     GPU VLA  1 heavy        tests LAST-H01/H03/H04/H05 con el checkpoint RL (junit).
#              2 eval_rl      tasa de éxito del RL publicado en LIBERO real (videos).
#              3 eval_warmup  lo mismo con el warmup one-shot (la línea base del GRPO).
#     GPU WM   F fidelity     fase 7 del WM: WMAP `replay,effect` (FIDELITY_CHECKS).
#   Luego, con el stack del lazo cerrado (vla-env + vla-wm + Core):
#              4 debug_warmup el lazo LIBERO → LaST-R1 → WM con el warmup: cuadros
#                             imaginados, acciones y tiempos por secuencia.
#              5 grpo         GRPO con LoRA desde el warmup (ITERATIONS, con tope GRPO_TIMEOUT).
#              6 debug_grpo   el mismo lazo con el último checkpoint del GRPO.
#              7 eval_grpo    tasa de éxito del checkpoint del GRPO en LIBERO real.
#   8  resumen       stages.tsv, metrics.csv (de las líneas [step N] del Learner),
#                    videos MP4 de los .npz imaginados y summary.txt.
#
# Todo queda en slurm/logs/last-r1-full-<JOB>/ (RUN_DIR):
#   meta/          commit, diff, uv.lock, nvidia-smi -q, pip list de cada venv, configs.
#   logs/          un log por etapa y por proceso (env, wm, core, learner…).
#   monitor/       gpu.csv y gpu_apps.csv (cada 30 s), procs.txt (RSS/CPU cada 60 s).
#   heavy/         junit.xml.   eval_*/  JSON por tarea + un MP4 por episodio.
#   debug_*/       .npz por secuencia imaginada + MP4 + summary.json (tiempos).
#   fidelity/      wmap.json.   checkpoints/  del GRPO (LoRA + estado del Learner).
#   stages.tsv, metrics.csv, summary.txt.
#
# Variables (con su valor por defecto):
#   SUITE=libero_spatial  EVAL_EPISODES=5 (por tarea, 10 tareas)  N_ENVS=5
#   ITERATIONS=10  GROUP_SIZE=8  MAX_CHUNKS=35  CKPT_EVERY=5  GRPO_TIMEOUT=4h
#   DEBUG_TASKS=2 (primeras tareas)  DEBUG_SEQUENCES=2
#   RUN_FIDELITY=1  FIDELITY_CHECKS=replay,effect  RUN_HEAVY=1
#   RUN_BASELINES=1 (eval_rl y eval_warmup)  RUN_EVAL=1 (eval_grpo)
#   Para ir directo al GRPO (líneas base ya medidas):
#     RUN_HEAVY=0 RUN_FIDELITY=0 RUN_BASELINES=0 sbatch slurm/last_r1_full.sbatch
#   WM_MAX_BATCH=2 (max_batch de vla-wm; PERF-01 todavía no lo fijó)
#   SKIP_SYNC=1: los venvs se instalan en el nodo de login (los nodos de cómputo
#   no tienen cmake, ver CLAUDE.md); con SKIP_SYNC=0 se sincronizan acá.
#
# Cola: QOS regular (1 día, 4 jobs por usuario) en ialab-high (llaima). Una TITAN
# RTX sola (24 GB) no alcanza para los dos modelos; con dos TITAN en hydra:
#     sbatch --partition=ialab-low --gres=gpu:titan_rtx:2 slurm/last_r1_full.sbatch
#
# Uso (desde la raíz del repo):
#     sbatch slurm/last_r1_full.sbatch
#     ITERATIONS=30 GRPO_TIMEOUT=10h sbatch --time=14:00:00 slurm/last_r1_full.sbatch
#
#SBATCH --job-name=last-r1-full
#SBATCH --comment="VLA-Train-Harness: LaST-R1 completo (tests heavy, eval LIBERO, GRPO en el WM)"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72gb                       # pico medido ~25 GB (job 39441); bajo los 80 GB de ialab-low si se usa hydra
#SBATCH --partition=ialab-high           # llaima (A40); antuco (MI210) queda fuera por el tipo de GPU
#SBATCH --qos=regular                     # ialab-high solo admite regular (1 día, 4 jobs)
#SBATCH --gres=gpu:a40:1                  # una A40 para el WM y LaST-R1 (~33 GiB de pico estimado)
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --time=8:00:00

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
set +e          # una etapa que falla se registra; el job sigue con las demás
set -u -o pipefail
mkdir -p slurm/logs

# --- Parámetros ------------------------------------------------------------------
SUITE="${SUITE:-libero_spatial}"
EVAL_EPISODES="${EVAL_EPISODES:-5}"
N_ENVS="${N_ENVS:-5}"
ITERATIONS="${ITERATIONS:-10}"
GROUP_SIZE="${GROUP_SIZE:-8}"
MAX_CHUNKS="${MAX_CHUNKS:-35}"
CKPT_EVERY="${CKPT_EVERY:-5}"
GRPO_TIMEOUT="${GRPO_TIMEOUT:-4h}"
DEBUG_TASKS="${DEBUG_TASKS:-2}"
DEBUG_SEQUENCES="${DEBUG_SEQUENCES:-2}"
RUN_FIDELITY="${RUN_FIDELITY:-1}"
FIDELITY_CHECKS="${FIDELITY_CHECKS:-replay,effect}"
RUN_HEAVY="${RUN_HEAVY:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
RUN_BASELINES="${RUN_BASELINES:-1}"
WM_MAX_BATCH="${WM_MAX_BATCH:-2}"
WAIT_S="${WAIT_S:-900}"
SKIP_SYNC="${SKIP_SYNC:-1}"
RL_CKPT="chenhao01/LaST-R1/LaST-R1-RL/last-r1-rl-${SUITE}"
WARMUP_CKPT="chenhao01/LaST-R1/LaST-R1-Warmup/last-r1-warmup-${SUITE}-oneshot"
WM_CONFIG="configs/wm/wan_${SUITE}.yaml"

NAME="${SLURM_JOB_NAME:-last-r1-full}-${SLURM_JOB_ID:-local}"
RUN_DIR="${REPO_ROOT}/slurm/logs/${NAME}"
LOGS="${RUN_DIR}/logs"
mkdir -p "${RUN_DIR}"/{meta,logs,monitor,heavy}
JOB_TMP="$(mktemp -d "/tmp/vla-last-r1-full-${SLURM_JOB_ID:-local}.XXXXXX")"
STAGES="${RUN_DIR}/stages.tsv"
printf "etapa\tinicio\tfin\tsegundos\tcodigo\n" > "${STAGES}"
echo ">> Resultados en ${RUN_DIR}"

# GPUs: la primera para el WM, la segunda para LaST-R1 (la misma si hay una sola).
IFS=',' read -r -a _GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
GPU_WM="${_GPUS[0]}"
GPU_VLA="${_GPUS[1]:-${_GPUS[0]}}"
echo "   GPU WM=${GPU_WM}  GPU VLA=${GPU_VLA}  (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/.libero}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1            # traza de Python si un proceso muere por señal
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CORE_PY=(env UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-core" uv run --no-sync)
# vla-env necesita red: LIBERO baja sus assets a ~/.cache/libero/assets DEL NODO
# (el home no es compartido; el job 39441 cayó en llaima por eso con HF offline).
ENV_PY=(env HF_HUB_OFFLINE=0 UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-env" uv run --no-sync)
WM_PY=(env CUDA_VISIBLE_DEVICES="${GPU_WM}" UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-wm" uv run --no-sync)
VLA_PY=(env CUDA_VISIBLE_DEVICES="${GPU_VLA}" UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-last" uv run --no-sync)

# --- Procesos de fondo y limpieza -------------------------------------------------
MONITOR_PIDS=()
STACK_PIDS=()
cleanup() {
    echo ">> Limpieza: stack ${STACK_PIDS[*]:-ninguno}; monitores ${MONITOR_PIDS[*]:-ninguno}"
    for pid in "${STACK_PIDS[@]:-}" "${MONITOR_PIDS[@]:-}" "${FID_PID:-}"; do
        [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null
    done
    wait 2>/dev/null
    rm -rf "${JOB_TMP}"
}
trap cleanup EXIT

# stage NOMBRE CMD...: corre CMD con su salida en logs/NOMBRE.log y anota el resultado.
stage() {
    local nombre="$1"; shift
    local inicio fin rc
    inicio=$(date +%s)
    echo ">> [$(date +%T)] etapa ${nombre}"
    "$@" > "${LOGS}/${nombre}.log" 2>&1
    rc=$?
    fin=$(date +%s)
    printf "%s\t%s\t%s\t%s\t%s\n" "${nombre}" "$(date -d "@${inicio}" +%T)" \
        "$(date -d "@${fin}" +%T)" "$((fin - inicio))" "${rc}" >> "${STAGES}"
    if [[ "${rc}" -eq 0 ]]; then
        echo "   ${nombre}: OK en $((fin - inicio)) s"
    else
        echo "   ${nombre}: FALLÓ (código ${rc}); últimas líneas de logs/${nombre}.log:" >&2
        tail -n 30 "${LOGS}/${nombre}.log" >&2
    fi
    return "${rc}"
}

wait_for_socket() {  # wait_for_socket RUTA PID NOMBRE
    for _ in $(seq "${WAIT_S}"); do
        [[ -S "$1" ]] && return 0
        if ! kill -0 "$2" 2>/dev/null; then
            echo "ERROR: ${3} terminó antes de abrir $1 (ver logs/)." >&2
            return 1
        fi
        sleep 1
    done
    echo "ERROR: ${3} no abrió $1 tras ${WAIT_S}s." >&2
    return 1
}

stop_stack() {
    for pid in "${STACK_PIDS[@]:-}"; do [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null; done
    for pid in "${STACK_PIDS[@]:-}"; do [[ -n "${pid}" ]] && wait "${pid}" 2>/dev/null; done
    STACK_PIDS=()
}

# --- 0. Meta ------------------------------------------------------------------------
meta() {
    local m="${RUN_DIR}/meta"
    git rev-parse HEAD > "${m}/commit.txt"
    git status --short > "${m}/git_status.txt"
    git diff HEAD > "${m}/git_diff.patch"
    sha256sum uv.lock > "${m}/uv_lock.sha256"
    nvidia-smi > "${m}/nvidia-smi.txt"
    nvidia-smi -q > "${m}/nvidia-smi-q.txt"
    scontrol show job "${SLURM_JOB_ID:-0}" > "${m}/scontrol_job.txt" 2>&1
    env | grep -E '^(SLURM|CUDA|HF_|MUJOCO|PYOPENGL|LIBERO|PYTORCH|SUITE|ITERATIONS|GROUP|MAX_|EVAL|N_ENVS|RUN_|WM_)' \
        | sort > "${m}/env.txt"
    for v in .venv-env .venv-core .venv-wm .venv-last; do
        VIRTUAL_ENV="${REPO_ROOT}/${v}" uv pip list --python "${REPO_ROOT}/${v}/bin/python" \
            > "${m}/pip_${v#.venv-}.txt" 2>&1
    done
    cp configs/last_r1_grpo_wm.yaml configs/last_r1_eval.yaml configs/core/last_r1_wm.yaml \
        "${WM_CONFIG}" configs/env/libero.yaml "${m}/"
    # Pesos en el caché (el job corre sin red desde acá).
    "${VLA_PY[@]}" python - "${RL_CKPT}" "${WARMUP_CKPT}" <<'EOF'
import sys
from vla_learner.policy.adapters.last_r1_qwen import resolve_checkpoint
for ckpt in sys.argv[1:]:
    print(ckpt, "->", resolve_checkpoint(ckpt))
EOF
    "${WM_PY[@]}" python -c "
import sys, yaml
from huggingface_hub import snapshot_download
c = yaml.safe_load(open(sys.argv[1]))['world_model']['checkpoint']
print(c, '->', snapshot_download(repo_id=c))" "${WM_CONFIG}"
    "${VLA_PY[@]}" python -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('transformers', transformers.__version__, 'peft', peft.__version__)"
}
if [[ "${SKIP_SYNC}" != "1" ]]; then
    stage sync bash -c '
        UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-env" uv sync --extra libero &&
        UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-core" uv sync &&
        UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-wm" uv sync --package vla-wm --extra wan &&
        UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-last" uv sync --package vla-learner --extra last-r1'
fi
stage meta meta
# Assets de LIBERO una sola vez, antes de levantar varios vla-env en paralelo
# (si no, todos bajarían a la vez a la misma carpeta).
stage libero_assets "${ENV_PY[@]}" python -c "
from vla_env.libero import ensure_libero_config
ensure_libero_config()
from libero.libero import get_assets_path
print('assets de LIBERO en', get_assets_path())"
export HF_HUB_OFFLINE=1   # desde acá los pesos salen del caché (ENV_PY lo pisa con 0)

# --- Monitores ----------------------------------------------------------------------
nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu,temperature.gpu \
    --format=csv -l 30 > "${RUN_DIR}/monitor/gpu.csv" 2>&1 &
MONITOR_PIDS+=($!)
nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,process_name,used_memory \
    --format=csv -l 30 > "${RUN_DIR}/monitor/gpu_apps.csv" 2>&1 &
MONITOR_PIDS+=($!)
(
    while true; do
        echo "== $(date +%T)"
        ps -u "${USER}" -o pid,ppid,rss,pcpu,etime,args --sort=-rss | grep -E "python|vla-" | grep -v grep | head -25
        free -g | head -2
        sleep 60
    done
) > "${RUN_DIR}/monitor/procs.txt" 2>&1 &
MONITOR_PIDS+=($!)

# --- Configs del job -----------------------------------------------------------------
# write_configs: env de una suite, Core de evaluación con N_ENVS ambientes, Core
# del lazo cerrado, configs del Learner (warmup para evaluar, GRPO del job).
"${CORE_PY[@]}" python - "${SUITE}" "${JOB_TMP}" "${RUN_DIR}" "${N_ENVS}" "${GROUP_SIZE}" \
    "${MAX_CHUNKS}" "${CKPT_EVERY}" "${WARMUP_CKPT}" "${WM_CONFIG}" "${WM_MAX_BATCH}" <<'EOF'
import sys
from pathlib import Path

import yaml

(suite, tmp, run, n_envs, group, max_chunks, every, warmup, wm_config, wm_batch) = sys.argv[1:11]
tmp, run = Path(tmp), Path(run)
dump = lambda path, data: path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

env = yaml.safe_load(open("configs/env/libero.yaml"))
env["environment"]["suites"] = [suite]
dump(tmp / "env.yaml", env)

ev = yaml.safe_load(open("configs/core/libero.yaml"))
ev["server"] = {"address": f"ipc://{tmp}/core_eval.ipc"}
ev["environments"] = [
    {"id": f"libero-{i}", "address": f"ipc://{tmp}/env_eval{i}.ipc"} for i in range(int(n_envs))
]
ev["timeouts"] = {"environment_s": 120, "retries": 0}
dump(tmp / "core_eval.yaml", ev)

core = yaml.safe_load(open("configs/core/last_r1_wm.yaml"))
core["server"] = {"address": f"ipc://{tmp}/core.ipc"}
core["environments"] = [{"id": "libero-0", "address": f"ipc://{tmp}/env.ipc"}]
core["world_model"] = {"address": f"ipc://{tmp}/wm.ipc"}
dump(tmp / "core.yaml", core)

wm = yaml.safe_load(open(wm_config))
wm["world_model"]["max_batch"] = int(wm_batch)
dump(tmp / "wm.yaml", wm)

rl = yaml.safe_load(open("configs/last_r1_eval.yaml"))
rl["core"]["address"] = f"ipc://{tmp}/core_eval.ipc"
dump(tmp / "eval_rl.yaml", rl)
wu = dict(rl, policy={**rl["policy"], "pretrained": warmup})
dump(tmp / "eval_warmup.yaml", wu)

learner = yaml.safe_load(open("configs/last_r1_grpo_wm.yaml"))
learner["core"]["address"] = f"ipc://{tmp}/core.ipc"
learner["policy"]["pretrained"] = warmup
learner["data"]["group_size"] = int(group)
learner["data"]["max_chunks"] = int(max_chunks)
learner["checkpoint"] = {"directory": str(run / "checkpoints"), "every": int(every), "keep_last": 2}
dump(tmp / "learner.yaml", learner)
tasks = learner["data"]["tasks"]
(tmp / "tasks.txt").write_text("\n".join(tasks) + "\n")
print(f"{len(tasks)} tareas; configs en {tmp}")
EOF
cp "${JOB_TMP}"/*.yaml "${RUN_DIR}/meta/"
mapfile -t TASKS < "${JOB_TMP}/tasks.txt"
DEBUG_TASK_LIST=("${TASKS[@]:0:${DEBUG_TASKS}}")

# --- Stacks ---------------------------------------------------------------------------
# start_eval_stack TAG: N_ENVS vla-env grabando en RUN_DIR/TAG/videos + Core de evaluación.
start_eval_stack() {
    local tag="$1" i pid
    for ((i = 0; i < N_ENVS; i++)); do
        "${ENV_PY[@]}" vla-env --config "${JOB_TMP}/env.yaml" --address "ipc://${JOB_TMP}/env_eval${i}.ipc" \
            --record "${RUN_DIR}/${tag}/videos/libero-${i}" > "${LOGS}/${tag}_env${i}.log" 2>&1 &
        pid=$!; STACK_PIDS+=("${pid}")
        wait_for_socket "${JOB_TMP}/env_eval${i}.ipc" "${pid}" "vla-env ${i}" || return 1
    done
    "${CORE_PY[@]}" vla-core --config "${JOB_TMP}/core_eval.yaml" > "${LOGS}/${tag}_core.log" 2>&1 &
    pid=$!; STACK_PIDS+=("${pid}")
    wait_for_socket "${JOB_TMP}/core_eval.ipc" "${pid}" "Core de evaluación"
}

# eval_stage TAG CONFIG [CHECKPOINT]: tasa de éxito en LIBERO real, con videos.
eval_stage() {
    local tag="$1" config="$2" ckpt="${3:-}" envs=()
    for ((i = 0; i < N_ENVS; i++)); do envs+=("libero-${i}"); done
    start_eval_stack "${tag}" || { stop_stack; return 1; }
    "${VLA_PY[@]}" python scripts/eval_success.py --learner-config "${config}" \
        --core-address "ipc://${JOB_TMP}/core_eval.ipc" ${ckpt:+--checkpoint "${ckpt}"} --tasks "${TASKS[@]}" --episodes "${EVAL_EPISODES}" \
        --env-ids "${envs[@]}" --out "${RUN_DIR}/${tag}/result.json"
    local rc=$?
    stop_stack
    return "${rc}"
}

# start_wm_stack: vla-env (inicios reales) + vla-wm (GPU WM) + Core del lazo cerrado.
start_wm_stack() {
    local pid_env pid_wm pid_core
    "${ENV_PY[@]}" vla-env --config "${JOB_TMP}/env.yaml" --address "ipc://${JOB_TMP}/env.ipc" \
        > "${LOGS}/wm_stack_env.log" 2>&1 &
    pid_env=$!; STACK_PIDS+=("${pid_env}")
    "${WM_PY[@]}" vla-wm --config "${JOB_TMP}/wm.yaml" --address "ipc://${JOB_TMP}/wm.ipc" \
        > "${LOGS}/wm_stack_wm.log" 2>&1 &
    pid_wm=$!; STACK_PIDS+=("${pid_wm}")
    "${CORE_PY[@]}" vla-core --config "${JOB_TMP}/core.yaml" > "${LOGS}/wm_stack_core.log" 2>&1 &
    pid_core=$!; STACK_PIDS+=("${pid_core}")
    wait_for_socket "${JOB_TMP}/env.ipc" "${pid_env}" "vla-env" &&
        wait_for_socket "${JOB_TMP}/wm.ipc" "${pid_wm}" "vla-wm" &&
        wait_for_socket "${JOB_TMP}/core.ipc" "${pid_core}" "Core"
}

# debug_stage TAG [CHECKPOINT]: el lazo cerrado con cuadros imaginados guardados.
debug_stage() {
    local tag="$1" ckpt="${2:-}"
    "${VLA_PY[@]}" python scripts/wm_closed_loop_debug.py --learner-config "${JOB_TMP}/learner.yaml" \
        ${ckpt:+--checkpoint "${ckpt}"} --env-id libero-0 --tasks "${DEBUG_TASK_LIST[@]}" --seeds 0 \
        --sequences "${DEBUG_SEQUENCES}" --max-chunks "${MAX_CHUNKS}" --out "${RUN_DIR}/${tag}"
}

latest_ckpt() { ls -d "${RUN_DIR}"/checkpoints/step_* 2>/dev/null | sort | tail -n 1; }

# --- 1-3 (GPU VLA) en paralelo con F (GPU WM) ------------------------------------------
if [[ "${RUN_FIDELITY}" == "1" ]]; then
    echo ">> [$(date +%T)] fidelidad del WM en paralelo (${FIDELITY_CHECKS}), GPU ${GPU_WM}"
    (
        inicio=$(date +%s)
        SKIP_SYNC=1 SUITE="${SUITE}" CHECKS="${FIDELITY_CHECKS}" OUT_DIR="${RUN_DIR}/fidelity" \
            WM_CUDA_DEVICES="${GPU_WM}" bash "${REPO_ROOT}/slurm/wm_libero_fidelity.sbatch" \
            > "${LOGS}/fidelity.log" 2>&1
        rc=$?
        fin=$(date +%s)
        printf "%s\t%s\t%s\t%s\t%s\n" fidelity "$(date -d "@${inicio}" +%T)" \
            "$(date -d "@${fin}" +%T)" "$((fin - inicio))" "${rc}" >> "${STAGES}"
    ) &
    FID_PID=$!
fi

if [[ "${RUN_HEAVY}" == "1" ]]; then
    stage heavy env LAST_R1_CHECKPOINT="${RL_CKPT}" "${VLA_PY[@]}" python -m pytest -m heavy -s -v \
        -p no:cacheprovider --junitxml="${RUN_DIR}/heavy/junit.xml" \
        packages/vla_learner/tests/test_last_r1_heavy.py
fi
if [[ "${RUN_BASELINES}" == "1" ]]; then
    stage eval_rl eval_stage eval_rl "${JOB_TMP}/eval_rl.yaml"
    stage eval_warmup eval_stage eval_warmup "${JOB_TMP}/eval_warmup.yaml"
fi

if [[ -n "${FID_PID:-}" ]]; then
    echo ">> [$(date +%T)] esperando la fidelidad del WM (libera la GPU WM)"
    wait "${FID_PID}"
    FID_PID=""
fi

# --- 4-6 Lazo cerrado en el WM ---------------------------------------------------------
if stage wm_stack start_wm_stack; then
    stage debug_warmup debug_stage debug_warmup
    stage grpo timeout --signal=INT --kill-after=5m "${GRPO_TIMEOUT}" \
        "${VLA_PY[@]}" vla-learner --config "${JOB_TMP}/learner.yaml" --iterations "${ITERATIONS}"
    CKPT="$(latest_ckpt)"
    if [[ -n "${CKPT}" ]]; then
        echo "   último checkpoint: ${CKPT}"
        stage debug_grpo debug_stage debug_grpo "${CKPT}"
    else
        echo "   el GRPO no dejó checkpoints: sin debug_grpo ni eval_grpo" >&2
    fi
fi
stop_stack

# --- 7 Evaluación del checkpoint del GRPO -----------------------------------------------
CKPT="$(latest_ckpt)"
if [[ "${RUN_EVAL}" == "1" && -n "${CKPT}" ]]; then
    stage eval_grpo eval_stage eval_grpo "${JOB_TMP}/learner.yaml" "${CKPT}"
fi

# --- 8 Resumen ---------------------------------------------------------------------------
for pid in "${MONITOR_PIDS[@]}"; do kill "${pid}" 2>/dev/null; done
MONITOR_PIDS=()
resumen() {
    # Videos de las secuencias imaginadas (imageio está en .venv-env).
    "${ENV_PY[@]}" python - "${RUN_DIR}" <<'EOF'
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np

for npz in sorted(Path(sys.argv[1]).glob("debug_*/*.npz")):
    frames = np.load(npz)["frames"]
    iio.imwrite(npz.with_suffix(".mp4"), frames, fps=2)  # un cuadro por chunk
    print(npz.with_suffix(".mp4").name, frames.shape)
EOF
    # Métricas del Learner: líneas "[step N] clave=valor ...".
    python3 - "${LOGS}/grpo.log" "${RUN_DIR}/metrics.csv" <<'EOF'
import csv
import re
import sys
from pathlib import Path

log = Path(sys.argv[1])
filas = []
if log.exists():
    for linea in log.read_text(errors="replace").splitlines():
        m = re.match(r"\[step (\d+)\] (.*)", linea.strip())
        if m:
            fila = {"step": int(m.group(1))}
            fila.update(dict(par.split("=", 1) for par in m.group(2).split() if "=" in par))
            filas.append(fila)
claves = sorted({k for f in filas for k in f} - {"step"})
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, ["step", *claves])
    w.writeheader()
    w.writerows(filas)
print(f"{len(filas)} pasos con métricas")
EOF
    {
        echo "LaST-R1 completo — job ${SLURM_JOB_ID:-local} en ${SLURM_JOB_NODELIST:-$(hostname)}"
        echo "commit $(cat "${RUN_DIR}/meta/commit.txt")  suite ${SUITE}"
        echo
        column -t -s $'\t' "${STAGES}"
        echo
        for tag in eval_rl eval_warmup eval_grpo; do
            f="${RUN_DIR}/${tag}/result.json"
            [[ -f "${f}" ]] && echo "${tag}: tasa $(python3 -c "import json,sys; print(round(json.load(open(sys.argv[1]))['rate'], 3))" "${f}")"
        done
        for tag in debug_warmup debug_grpo; do
            f="${RUN_DIR}/${tag}/summary.json"
            [[ -f "${f}" ]] && python3 - "${f}" "${tag}" <<'EOF'
import json
import statistics
import sys

d = json.load(open(sys.argv[1]))
seqs, t = d["sequences"], d["timings"]
ex = sum(s["success"] for s in seqs)
act = statistics.mean(x["act_s"] for x in t) if t else float("nan")
sim = statistics.mean(x["simulate_s"] for x in t) if t else float("nan")
print(f"{sys.argv[2]}: éxitos imaginados {ex}/{len(seqs)}; act {act:.2f} s/paso, simulate_step {sim:.2f} s/paso")
EOF
        done
        [[ -f "${RUN_DIR}/heavy/junit.xml" ]] && python3 -c "
import sys, xml.etree.ElementTree as ET
r = ET.parse(sys.argv[1]).getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite')
print('heavy:', s.get('tests'), 'tests,', s.get('failures'), 'fallas,', s.get('errors'), 'errores,', s.get('skipped'), 'saltados')" "${RUN_DIR}/heavy/junit.xml"
        [[ -f "${RUN_DIR}/fidelity/wmap.json" ]] && echo "fidelidad: ${RUN_DIR}/fidelity/wmap.json"
        echo "metrics.csv: $(($(wc -l < "${RUN_DIR}/metrics.csv") - 1)) pasos"
        echo "pico de memoria por GPU (MiB):"
        python3 - "${RUN_DIR}/monitor/gpu.csv" <<'EOF'
import csv
import sys

pico = {}
for fila in csv.DictReader(open(sys.argv[1]), skipinitialspace=True):
    try:
        mem = int(fila["memory.used [MiB]"].split()[0])
    except (KeyError, ValueError):
        continue
    clave = f"GPU {fila['index']} ({fila['name']})"
    pico[clave] = max(pico.get(clave, 0), mem)
for k, v in sorted(pico.items()):
    print(f"  {k}: {v}")
EOF
    } > "${RUN_DIR}/summary.txt" 2>&1
}
stage resumen resumen
cat "${RUN_DIR}/summary.txt"
cp "slurm/logs/${NAME}.out" "slurm/logs/${NAME}.err" "${RUN_DIR}/" 2>/dev/null
# El job falla si falló alguna etapa (el detalle está en stages.tsv).
! awk -F'\t' 'NR > 1 && $5 != 0 { bad = 1 } END { exit !bad }' "${STAGES}"
