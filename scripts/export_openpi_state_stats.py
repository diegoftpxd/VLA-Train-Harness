"""Estadísticas de estado de un π0 de openpi → ``state_stats.pt`` de la sonda.

    uv run python scripts/export_openpi_state_stats.py \\
        --norm-stats checkpoints/pi0_libero_openpi/norm_stats.json \\
        --out checkpoints/pi0_libero_openpi/state_stats.pt

openpi guarda sus estadísticas en ``norm_stats.json`` y π0 normaliza el estado con media
y desviación. El archivo no trae mínimo ni máximo: se rellenan con ``q01``/``q99``, que
el modo ``mean_std`` no usa.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vla_learner.policy.normalizer import ActionNormalizer, ActionStats


def state_normalizer(norm_stats: Path) -> ActionNormalizer:
    estado = json.loads(norm_stats.read_text(encoding="utf-8"))["norm_stats"]["state"]
    media, desv, q01, q99 = (
        np.asarray(estado[k], dtype=np.float32) for k in ("mean", "std", "q01", "q99")
    )
    stats = ActionStats(mean=media, std=desv, min=q01, max=q99, q01=q01, q99=q99)
    return ActionNormalizer({"default": stats}, mode="mean_std")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    normalizador = state_normalizer(args.norm_stats)
    normalizador.save_file(args.out)
    print(f"estado de {normalizador.dim()} dimensiones -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
