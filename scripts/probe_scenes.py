"""Banco de escenas de la sonda de π0 (``docs/probe/Probe Design.md``, etapa 1).

    MS_ASSET_DIR=.maniskill uv run --extra maniskill python scripts/probe_scenes.py \\
        --config configs/probe/scenes_tabletop.yaml --out probe/scenes

Construye el ambiente del bloque ``environment`` (igual que ``vla-env``) y, por cada
tarea y cada semilla de ``probe.seeds``, hace ``reset`` y congela la observación
canónica en disco. Así todas las instrucciones de la sonda ven exactamente los mismos
píxeles, y el banco se reusa entre checkpoints. No hace ``step``.

Salida en ``--out``:

- ``<scene_id>.npz``: ``image.<cámara>`` (``uint8`` HWC), ``proprio`` (``float32``) e
  ``instruction`` (la de la tarea de origen); ``scene_id = <env_id>_s<semilla>``;
- ``scenes.jsonl``: una línea por escena (``scene_id``, ``env_id``, ``scene_task``,
  ``seed``, ``cameras``, ``file``);
- ``instructions.json``: el pool de instrucciones de la sonda (las de las tareas con
  escenas, más los controles de ``probe.controls``);
- ``failures.json``: las tareas que no se pudieron iniciar, con su error;
- ``sheet.png``: una fila por tarea, una columna por semilla (vista general), si hay
  Pillow.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from vla_common.environment import Environment
from vla_common.types import Observation
from vla_env.cli import load_config
from vla_env.factory import build_environment


def to_uint8_hwc(image: np.ndarray) -> np.ndarray:
    """Imagen canónica (``float32`` CHW en ``[0, 1]``) → ``uint8`` HWC."""
    return (np.transpose(image, (1, 2, 0)) * 255.0).round().clip(0, 255).astype(np.uint8)


def save_scene(path: Path, obs: Observation) -> None:
    arrays: dict[str, Any] = {f"image.{cam}": to_uint8_hwc(img) for cam, img in obs.images.items()}
    arrays["proprio"] = np.asarray(obs.proprio, dtype=np.float32)
    arrays["instruction"] = np.array(obs.instruction)
    np.savez_compressed(path, **arrays)


def build_scene_bank(
    env: Environment,
    env_ids: dict[str, str],
    seeds: list[int],
    controls: list[str],
    out: Path,
    tasks: list[str] | None = None,
) -> dict[str, Any]:
    """Congela una escena por (tarea, semilla). ``env_ids``: instrucción → ``env_id``.

    ``tasks`` limita el banco a esas tareas del ambiente (por defecto, todas).

    Una tarea que falla al iniciar queda en ``failures`` y no frena a las demás.
    Devuelve el resumen (escenas, pool de instrucciones y fallas), que también se
    escribe en ``out``.
    """
    tareas = list(env.spec.tasks) if tasks is None else list(tasks)
    faltan = set(tareas) - set(env.spec.tasks)
    if faltan:
        raise ValueError(f"tareas que el ambiente no tiene: {sorted(faltan)}")
    out.mkdir(parents=True, exist_ok=True)
    escenas: list[dict[str, Any]] = []
    fallas: dict[str, str] = {}
    for tarea in tareas:
        env_id = env_ids.get(tarea, tarea)
        for seed in seeds:
            try:
                obs = env.reset(task=tarea, seed=seed)
            except Exception as error:  # noqa: BLE001 - una tarea rota no frena el banco
                traceback.print_exc()
                fallas[env_id] = f"{type(error).__name__}: {error}"[:500]
                break
            scene_id = f"{env_id}_s{seed}"
            save_scene(out / f"{scene_id}.npz", obs)
            escenas.append(
                {
                    "scene_id": scene_id,
                    "env_id": env_id,
                    "scene_task": tarea,
                    "seed": seed,
                    "cameras": list(obs.images),
                    "file": f"{scene_id}.npz",
                }
            )
            print(f"{scene_id}: ok", flush=True)
    con_escenas = list(dict.fromkeys(e["scene_task"] for e in escenas))
    pool = [{"instruction": t, "env_id": env_ids.get(t, t), "kind": "task"} for t in con_escenas]
    pool += [{"instruction": c, "env_id": None, "kind": "control"} for c in controls]
    (out / "scenes.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in escenas), encoding="utf-8"
    )
    (out / "instructions.json").write_text(json.dumps(pool, indent=1), encoding="utf-8")
    (out / "failures.json").write_text(json.dumps(fallas, indent=1), encoding="utf-8")
    return {"scenes": escenas, "instructions": pool, "failures": fallas}


def contact_sheet(out: Path, escenas: list[dict[str, Any]], camera: str) -> None:
    """Una fila por tarea y una columna por semilla, con la cámara pedida."""
    from PIL import Image, ImageDraw

    filas: dict[str, list[np.ndarray]] = {}
    for e in escenas:
        with np.load(out / e["file"]) as datos:
            filas.setdefault(e["env_id"], []).append(datos[f"image.{camera}"])
    if not filas:
        return
    alto, ancho = next(iter(filas.values()))[0].shape[:2]
    columnas = max(len(v) for v in filas.values())
    hoja = Image.new("RGB", (columnas * (ancho + 4) + 4, len(filas) * (alto + 22) + 4), "white")
    dibujo = ImageDraw.Draw(hoja)
    for f, (env_id, imagenes) in enumerate(filas.items()):
        y = 4 + f * (alto + 22)
        dibujo.text((6, y), env_id, fill="black")
        for c, imagen in enumerate(imagenes):
            hoja.paste(Image.fromarray(imagen), (4 + c * (ancho + 4), y + 18))
    hoja.save(out / "sheet.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    bloque = config["environment"]
    sonda = config.get("probe", {})
    # Las tareas salen del ambiente (ManiSkill) o de ``probe.tasks`` (LIBERO, que las
    # trae todas: acá se elige un subconjunto y se le pone nombre corto).
    elegidas = sonda.get("tasks")
    env_ids = {t["instruction"]: t["env_id"] for t in elegidas or bloque.get("tasks", [])}
    env = build_environment(bloque)
    try:
        resumen = build_scene_bank(
            env,
            env_ids,
            seeds=list(sonda.get("seeds", [0])),
            controls=list(sonda.get("controls", [])),
            out=args.out,
            tasks=None if elegidas is None else list(env_ids),
        )
    finally:
        env.close()
    try:
        contact_sheet(args.out, resumen["scenes"], env.spec.cameras[0])
    except ImportError:
        print("sin Pillow: no se arma sheet.png", file=sys.stderr)
    n_tareas = len({e["env_id"] for e in resumen["scenes"]})
    print(
        f"{len(resumen['scenes'])} escenas de {n_tareas} tareas; "
        f"{len(resumen['instructions'])} instrucciones en el pool; "
        f"{len(resumen['failures'])} tareas fallaron -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
