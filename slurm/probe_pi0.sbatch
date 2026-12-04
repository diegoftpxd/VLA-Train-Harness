#!/usr/bin/env bash
# Corrida de la sonda de embeddings de π0 (docs/probe/Probe Design.md, etapa 2):
# scripts/probe_pi0.py recorre la grilla escenas × instrucciones del banco
# (slurm/probe_scenes.sbatch) y guarda un registro por inferencia.
#
# π0 base en bfloat16 ocupa ~7 GB: cabe en una 2080 Ti (Turing emula bf16). En float32
# (~14 GB) hace falta una GPU más grande (TITAN RTX de hydra).
#
# Uso (desde la raíz del repo):
#     sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_pi0.sbatch
#     ARGS="--max-scenes 3 --max-instructions 3" sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_pi0.sbatch
#     DTYPE=float32 sbatch --nodelist=hydra --gres=gpu:titan_rtx:1 slurm/probe_pi0.sbatch
#
#SBATCH --job-name=probe-pi0
#SBATCH --comment="VLA-Train-Harness: sonda de embeddings de pi0 (imagen x instruccion) sobre escenas de ManiSkill"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --partition=ialab-low            # <-- ajustá a tu sitio
#SBATCH --gres=gpu:1
#SBATCH --qos=regular
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --time=2:00:00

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

PROBE_CONFIG="${PROBE_CONFIG:-configs/probe/pi0_base.yaml}"
OUT="${OUT:-probe/runs/pi0-${SLURM_JOB_ID:-local}}"
ARGS="${ARGS:-}"

# Los pesos de π0 base y el tokenizer de PaliGemma ya están en HF_HOME (.hf_cache):
# sin red, para no depender del acceso del nodo de cómputo.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

nvidia-smi -L || true
uv run --extra pi0 python scripts/probe_pi0.py \
    --config "${PROBE_CONFIG}" --out "${OUT}" ${DTYPE:+--dtype ${DTYPE}} ${ARGS}
