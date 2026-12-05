#!/usr/bin/env bash
# Bancos de escenas de LIBERO-PRO de la sonda de π0 (docs/probe/Probe Design.md, "LIBERO-PRO"):
# las perturbaciones de escena (object, swap; orig es el control con el código de PRO).
# Antes: `uv run python scripts/probe_libero_pro.py setup` en el login. MuJoCo usa EGL.
#
# Uso (desde la raíz del repo):
#     PERT=swap sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_scenes_libero_pro.sbatch
#
#SBATCH --job-name=probe-scenes-libero-pro
#SBATCH --comment="VLA-Train-Harness: bancos de escenas de LIBERO-PRO para la sonda de embeddings de pi0"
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
PERT="${PERT:?PERT=object, swap u orig}"
OUT="${OUT:-probe/scenes_libero_pro/${PERT}}"

export UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv-env"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"
# El paquete `libero` de LIBERO-PRO (objetos nuevos) y la raíz con los archivos perturbados.
export PYTHONPATH="${REPO_ROOT}/.libero_pro/py${PYTHONPATH:+:${PYTHONPATH}}"
export LIBERO_CONFIG_PATH="${REPO_ROOT}/.libero_pro/config/${PERT}"
# torch >= 2.6 no carga los estados iniciales (pickles de numpy) con weights_only=True;
# hf-libero hace lo mismo con los originales. `setup` ya verificó, sin ejecutarlos,
# que los de LIBERO-PRO solo contienen arreglos de numpy.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
test -f "${LIBERO_CONFIG_PATH}/config.yaml" || { echo "falta ${LIBERO_CONFIG_PATH}: corré probe_libero_pro.py setup" >&2; exit 1; }
uv run --extra libero python -c "import libero.libero as l; print(\"libero:\", l.__file__)"

uv run --extra libero python scripts/probe_scenes.py \
    --config "${SCENES_CONFIG}" --out "${OUT}" < /dev/null
