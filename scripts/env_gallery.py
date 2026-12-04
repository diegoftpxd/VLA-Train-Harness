"""Galería de cuadros iniciales de un ambiente: qué ve la política al empezar cada episodio.

    uv run --extra maniskill python scripts/env_gallery.py \\
        --config configs/env/maniskill_catalog.yaml --episodes 10 --out out/gallery

Construye el ambiente desde su YAML (``build_environment``, igual que ``vla-env``)
y, por cada tarea de ``spec.tasks``, hace ``--episodes`` resets con las semillas
``seed, seed + 1, …``. Guarda:

- ``<out>/<NN>_<tarea>/seed<S>.png``: el cuadro inicial (las cámaras lado a lado);
- ``<out>/<NN>_<tarea>/sheet.png``: los episodios de esa tarea en una grilla;
- ``<out>/catalog.png``: una fila por tarea y una columna por semilla;
- ``<out>/gallery.json``: spec, tareas, y el ``proprio`` inicial de cada episodio.

Sirve para ver qué ejemplos trae un ambiente y cuánto varía el estado inicial con
la semilla (por ejemplo, un escenario propio de ``scenarios/``). No hace ``step``.
Necesita Pillow (lo trae el extra del simulador).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from vla_common.types import Observation
from vla_env.cli import load_config
from vla_env.factory import build_environment


def frame(obs: Observation) -> np.ndarray:
    """Cámaras canónicas (float32 CHW en [0, 1]) lado a lado, en uint8 HWC."""
    partes = [
        (np.transpose(img, (1, 2, 0)) * 255).round().astype(np.uint8) for img in obs.images.values()
    ]
    return np.concatenate(partes, axis=1)


def grid(imagenes: list[np.ndarray], columnas: int, pad: int = 4) -> np.ndarray:
    alto = max(i.shape[0] for i in imagenes)
    ancho = max(i.shape[1] for i in imagenes)
    filas = -(-len(imagenes) // columnas)
    hoja = np.full((filas * (alto + pad) + pad, columnas * (ancho + pad) + pad, 3), 255, np.uint8)
    for k, img in enumerate(imagenes):
        f, c = divmod(k, columnas)
        y, x = pad + f * (alto + pad), pad + c * (ancho + pad)
        hoja[y : y + img.shape[0], x : x + img.shape[1]] = img
    return hoja


def slug(texto: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", texto.lower()).strip("_")[:50]


def main(argv: list[str] | None = None) -> int:
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*", help="subconjunto de tareas (por defecto, todas)")
    args = parser.parse_args(argv)

    env = build_environment(load_config(args.config)["environment"])
    tareas = args.tasks or env.spec.tasks
    print(f"spec: {env.spec}")
    args.out.mkdir(parents=True, exist_ok=True)
    resumen: dict = {"config": str(args.config), "spec": vars(env.spec), "tasks": []}
    filas: list[np.ndarray] = []
    try:
        for n, tarea in enumerate(tareas):
            carpeta = args.out / f"{n:02d}_{slug(tarea)}"
            carpeta.mkdir(exist_ok=True)
            cuadros, episodios = [], []
            inicio = time.perf_counter()
            for seed in range(args.seed, args.seed + args.episodes):
                obs = env.reset(task=tarea, seed=seed)
                img = frame(obs)
                Image.fromarray(img).save(carpeta / f"seed{seed}.png")
                cuadros.append(img)
                episodios.append({"seed": seed, "proprio": obs.proprio.round(4).tolist()})
            segundos = time.perf_counter() - inicio
            Image.fromarray(grid(cuadros, columnas=5)).save(carpeta / "sheet.png")
            print(
                f"[{n:02d}] {tarea!r}: {args.episodes} episodios en {segundos:.1f} s -> {carpeta}"
            )
            resumen["tasks"].append({"task": tarea, "dir": carpeta.name, "episodes": episodios})

            # Fila del catálogo: el nombre de la tarea encima de sus cuadros.
            fila = grid(cuadros, columnas=len(cuadros))
            rotulo = Image.new("RGB", (fila.shape[1], 18), "white")
            ImageDraw.Draw(rotulo).text((6, 3), f"{n:02d}  {tarea}", fill="black")
            filas.append(np.concatenate([np.asarray(rotulo), fila], axis=0))
    finally:
        env.close()
    Image.fromarray(np.concatenate(filas, axis=0)).save(args.out / "catalog.png")
    (args.out / "gallery.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")
    print(f"catálogo: {args.out / 'catalog.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
