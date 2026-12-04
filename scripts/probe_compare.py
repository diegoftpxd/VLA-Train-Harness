"""Descomposición de varianza de corridas empaquetadas (``results/probe``).

    uv run python scripts/probe_compare.py --results results/probe --out results/probe/comparison.md

Por cada punto: qué porcentaje de la variación explica la escena, la instrucción y la
combinación de ambas. "Sin controles" quita las instrucciones de control. Con
``--prefix`` usa solo las escenas cuyo id empieza así y las instrucciones de sus tareas.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CONTROLES = ("", "sing a song")


def shares(x: np.ndarray) -> tuple[float, float, float]:
    """``x`` es ``[escena, instrucción, D]``; devuelve porcentajes que suman 100."""
    media = x.mean((0, 1))
    por_escena, por_texto = x.mean(1) - media, x.mean(0) - media
    total = float(((x - media) ** 2).sum())
    escena = 100 * float((por_escena**2).sum()) * x.shape[1] / total
    texto = 100 * float((por_texto**2).sum()) * x.shape[0] / total
    return escena, texto, 100 - escena - texto


def compare(results: Path, prefix: str = "") -> str:
    lineas = [
        "# Comparación de corridas de la sonda",
        "",
        "Generado por `scripts/probe_compare.py`.",
    ]
    for grid in sorted(results.glob("*/grid.json")):
        datos_grid = json.loads(grid.read_text(encoding="utf-8"))
        textos = datos_grid["instructions"]
        escenas = [i for i, e in enumerate(datos_grid["scenes"]) if e.startswith(prefix)]
        if not escenas:
            raise ValueError(f"{grid.parent}: ninguna escena empieza con {prefix!r}")
        tareas = [i for i, t in enumerate(textos) if t not in CONTROLES]
        elegidas = list(range(len(textos)))
        if prefix:
            filas = [
                json.loads(f)
                for f in (grid.parent / "records.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            propias = {f["scene_task"] for f in filas if f["scene_id"].startswith(prefix)}
            tareas = elegidas = [i for i, t in enumerate(textos) if t in propias]
        lineas += ["", f"## {grid.parent.name}", ""]
        if prefix:
            lineas += [f"Solo `{prefix}*`: {len(escenas)} escenas, {len(elegidas)} textos.", ""]
        lineas.append("| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |")
        lineas.append("|---|---|---|---|")
        for paquete in ("vision", "vlm_layer_09", "vlm_final", "resto"):
            with np.load(grid.parent / f"{paquete}.npz") as datos:
                for clave in sorted(datos.files):
                    nombre = clave.removeprefix("escena.")
                    if not (nombre.startswith("emb.") or nombre == "action_raw"):
                        continue
                    x = datos[clave].astype(np.float64)
                    if clave.startswith("escena."):
                        x = np.repeat(x[:, None], len(textos), axis=1)
                    if nombre == "action_raw":
                        x, nombre = x[..., :7], "action_raw (7 primeras)"
                    x = x.reshape(x.shape[0], x.shape[1], -1)[escenas]
                    todo, sin = (
                        " / ".join(f"{abs(round(v, 1)):.1f}" for v in shares(y))
                        for y in (x[:, elegidas], x[:, tareas])
                    )
                    norma = np.linalg.norm(x[:, elegidas], axis=-1).mean()
                    nombre = nombre.replace("observation.images.", "").removeprefix("emb.")
                    lineas.append(f"| `{nombre}` | {norma:.1f} | {todo} | {sin} |")
    return "\n".join(lineas) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", default="", help="solo escenas con este prefijo")
    args = parser.parse_args()
    args.out.write_text(compare(args.results, args.prefix), encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
