"""Empaqueta corridas de la sonda para git, sin pérdida (``results/probe/README.md``).

    uv run python scripts/probe_pack.py --runs probe/runs/pi0_base-tabletop ... \\
        --scenes probe/scenes --out results/probe

Cada corrida queda en pocos ``.npz``: un arreglo ``[escena, instrucción, ...]`` por clave,
o ``[escena, ...]`` si no cambia con la instrucción (``escena.<clave>``). Las imágenes no
se repiten: se comprueba que son las del banco, que se copia aparte. Al final se relee
todo y se compara con los registros originales.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

GRUPOS = ("emb.vision", "emb.vlm_layer_09", "emb.vlm_final")


def load_run(run: Path) -> tuple[list[str], list[str], list[list[dict[str, np.ndarray]]]]:
    filas = [json.loads(x) for x in (run / "records.jsonl").read_text("utf-8").splitlines()]
    escenas = list(dict.fromkeys(f["scene_id"] for f in filas))
    textos = list(dict.fromkeys(f["instruction"] for f in filas))
    celdas = {}
    for f in filas:
        with np.load(run / f["file"]) as datos:
            celdas[f["scene_id"], f["instruction"]] = dict(datos)
    if len(filas) != len(escenas) * len(textos) or len(celdas) != len(filas):
        raise ValueError(f"{run} no es una grilla completa")
    return escenas, textos, [[celdas[s, i] for i in textos] for s in escenas]


def pack_run(run: Path, scenes: Path, out: Path) -> None:
    escenas, textos, grilla = load_run(run)
    out.mkdir(parents=True, exist_ok=True)
    claves = list(grilla[0][0])
    imagenes = [k for k in claves if k.startswith("image.")]
    for s, escena in enumerate(escenas):
        with np.load(scenes / f"{escena}.npz") as banco:
            originales = [banco[k] for k in banco.files if k.startswith("image.")]
        for celda in grilla[s]:
            for clave, original in zip(imagenes, originales, strict=True):
                if not np.array_equal(celda[clave], original):
                    raise ValueError(f"{escena}: {clave} no es la imagen del banco")
    paquetes: dict[str, dict[str, np.ndarray]] = {}
    for clave in claves:
        if clave in imagenes:
            continue
        arreglo = np.stack([np.stack([c[clave] for c in fila]) for fila in grilla])
        grupo = next((g for g in GRUPOS if clave.startswith(g)), "resto").removeprefix("emb.")
        fijo = all(np.array_equal(arreglo[:, 0], arreglo[:, j]) for j in range(len(textos)))
        nombre, valor = (f"escena.{clave}", arreglo[:, 0]) if fijo else (clave, arreglo)
        paquetes.setdefault(grupo, {})[nombre] = valor
    for grupo, arreglos in paquetes.items():
        np.savez_compressed(out / f"{grupo}.npz", **arreglos)  # pyright: ignore[reportArgumentType]
        with np.load(out / f"{grupo}.npz") as leido:
            for nombre in arreglos:
                clave = nombre.removeprefix("escena.")
                for s in range(len(escenas)):
                    for i in range(len(textos)):
                        valor = leido_cache(leido, nombre)[s]
                        valor = valor if nombre.startswith("escena.") else valor[i]
                        if not np.array_equal(valor, grilla[s][i][clave]):
                            raise ValueError(f"{out}: {clave} no se reconstruye")
        leido_cache.cache.clear()
    (out / "grid.json").write_text(
        json.dumps({"scenes": escenas, "instructions": textos}, indent=1) + "\n", encoding="utf-8"
    )
    for archivo in ("run.json", "summary.json", "records.jsonl"):
        shutil.copy2(run / archivo, out / archivo)
    print(f"{run.name}: {len(escenas)}x{len(textos)} verificado -> {out}", flush=True)


class _Cache:
    """Evita descomprimir el mismo arreglo en cada celda de la verificación."""

    def __init__(self) -> None:
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, npz: np.lib.npyio.NpzFile, nombre: str) -> np.ndarray:
        if nombre not in self.cache:
            self.cache[nombre] = npz[nombre]
        return self.cache[nombre]


leido_cache = _Cache()


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for run in args.runs:
        pack_run(run, args.scenes, args.out / run.name)
    shutil.copytree(args.scenes, args.out / "scenes", dirs_exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
