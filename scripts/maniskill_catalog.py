"""Catálogo de **todas** las tareas registradas en ManiSkill3, con su cuadro inicial por semilla.

    MS_ASSET_DIR=.maniskill uv run --extra maniskill python scripts/maniskill_catalog.py \\
        --episodes 10 --out out/maniskill_catalog

A diferencia de ``scripts/env_gallery.py`` (que pasa por el adaptador del harness y
exige un solo ``action_dim``), este recorre ``REGISTERED_ENVS`` directamente, con el
robot, el control y la cámara por defecto de cada tarea. Cada reset usa
``reconfigure=True``, así también se ve la variación que ManiSkill solo sortea al
reconstruir la escena (objeto YCB, cajón, cocina de RoboCasa, …). Una tarea que falla
(assets faltantes, GPU requerida, …) queda anotada con su error y no frena al resto.

Salida:

- ``<out>/<categoría>/<env_id>/seed<S>.png`` y ``sheet.png``;
- ``<out>/<categoría>.png``: una fila por tarea de la categoría;
- ``<out>/index.html``: todas las tareas con su descripción, aleatorizaciones, criterio
  de éxito, robots, assets y cuadros (se abre en el navegador; rutas relativas);
- ``<out>/catalog.json``: lo mismo en datos, con los errores.
"""

from __future__ import annotations

import argparse
import html
import inspect
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

THUMB = 256
SECCIONES = {
    "descripcion": r"\*\*Task Description:?\*\*:?",
    "aleatorizaciones": r"\*\*Randomizations:?\*\*:?",
    "exito": r"\*\*Success Conditions:?\*\*:?",
}


class AssetFaltante(RuntimeError):
    """La tarea necesita assets que no están en ``MS_ASSET_DIR``."""


def _no_descargar(mensaje: str) -> bool:
    # Reemplaza la pregunta interactiva de ManiSkill: nunca descarga.
    raise AssetFaltante(" ".join(mensaje.split())[:300])


def _run_one(uid: str, spec: Any, seeds: list[int], carpeta: Path) -> dict[str, Any]:
    """Dentro del subproceso: cataloga una tarea y devuelve el resultado (o el error)."""
    from mani_skill.utils import download_asset  # pyright: ignore[reportMissingImports]

    download_asset.prompt_yes_no = _no_descargar
    try:
        return {**catalog_task(uid, spec, seeds, carpeta), "ok": True}
    except BaseException as error:  # noqa: BLE001 - incluye el exit() de ManiSkill
        if isinstance(error, KeyboardInterrupt):
            raise
        traceback.print_exc()
        return {"ok": False, "error": f"{type(error).__name__}: {error}"[:600]}


def _run_isolated(uid: str, args: argparse.Namespace, carpeta: Path) -> dict[str, Any]:
    """Cada tarea en su propio proceso: un segfault de SAPIEN no tumba el catálogo."""
    comando = [
        sys.executable, __file__, "--one", "--only", uid, "--out", str(args.out),
        "--episodes", str(args.episodes), "--seed", str(args.seed),
    ]  # fmt: skip
    resultado = carpeta / "result.json"
    resultado.unlink(missing_ok=True)
    inicio = time.perf_counter()
    try:
        proceso = subprocess.run(comando, stdin=subprocess.DEVNULL, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"se pasó de {args.timeout} s", "seconds": args.timeout}
    if resultado.exists():
        return json.loads(resultado.read_text(encoding="utf-8"))
    segundos = round(time.perf_counter() - inicio, 1)
    return {
        "ok": False,
        "error": f"el proceso murió (código {proceso.returncode})",
        "seconds": segundos,
    }


def doc_sections(doc: str) -> dict[str, str]:
    """Las secciones estándar del docstring de una tarea de ManiSkill."""
    salida = {}
    for clave, patron in SECCIONES.items():
        m = re.search(patron + r"(.*?)(?=\n\s*\*\*[A-Z][^*]*\*\*|\Z)", doc, re.S)
        salida[clave] = " ".join(m.group(1).split()) if m else ""
    return salida


def to_image(x: Any) -> np.ndarray:
    """Render de ManiSkill (tensor o array, con o sin batch) → uint8 HWC."""
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    x = np.asarray(x)
    if x.ndim == 4:
        x = x[0]
    if x.dtype != np.uint8:
        x = (np.clip(x, 0, 1) * 255).astype(np.uint8) if x.max() <= 1.0 else x.astype(np.uint8)
    return x[..., :3]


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


def catalog_task(uid: str, spec: Any, seeds: list[int], carpeta: Path) -> dict[str, Any]:
    import gymnasium as gym
    from PIL import Image

    carpeta.mkdir(parents=True, exist_ok=True)
    inicio = time.perf_counter()
    env = gym.make(uid, num_envs=1, render_mode="rgb_array")
    base = env.unwrapped
    info: dict[str, Any] = {
        "robot": str(getattr(base, "robot_uids", "")),
        "control_mode": str(getattr(base, "control_mode", "")),
        "action_shape": list(getattr(base, "single_action_space", env.action_space).shape or []),
        "sim_backend": str(getattr(getattr(base, "backend", None), "sim_backend", "")),
        "make_s": round(time.perf_counter() - inicio, 2),
    }
    cuadros = []
    try:
        for seed in seeds:
            env.reset(seed=seed, options={"reconfigure": True})
            img = Image.fromarray(to_image(env.render()))
            img.thumbnail((THUMB, THUMB))
            img.save(carpeta / f"seed{seed}.png")
            cuadros.append(np.asarray(img))
    finally:
        env.close()
    Image.fromarray(grid(cuadros, columnas=5)).save(carpeta / "sheet.png")
    info["seconds"] = round(time.perf_counter() - inicio, 1)
    info["frames"] = [f"seed{s}.png" for s in seeds]
    return info


def write_html(out: Path, tareas: list[dict[str, Any]]) -> None:
    def e(t: Any) -> str:
        return html.escape(str(t))

    categorias: dict[str, list[dict[str, Any]]] = {}
    for t in tareas:
        categorias.setdefault(t["category"], []).append(t)
    ok = sum(1 for t in tareas if t.get("ok"))
    partes = [
        "<!doctype html><meta charset='utf-8'><title>Catálogo ManiSkill3</title>",
        "<style>body{font:14px system-ui,sans-serif;margin:24px;max-width:1500px}"
        "h2{border-bottom:2px solid #888;margin-top:40px}"
        ".t{margin:18px 0 28px}.t h3{margin:0 0 4px}.m{color:#555;font-size:12px}"
        ".d{margin:4px 0;max-width:1100px}.d b{display:inline-block;min-width:120px}"
        ".f img{width:140px;height:auto;margin:2px;border:1px solid #ccc}"
        ".err{color:#b00;white-space:pre-wrap;font-size:12px}"
        "nav a{margin-right:12px}</style>",
        f"<h1>Catálogo ManiSkill3</h1><p>{ok} de {len(tareas)} tareas renderizadas; "
        "una fila de cuadros iniciales por tarea, una columna por semilla "
        "(cada reset con <code>reconfigure=True</code>).</p><nav>",
    ]
    partes += [f"<a href='#{e(c)}'>{e(c)} ({len(ts)})</a>" for c, ts in categorias.items()]
    partes.append("</nav>")
    for cat, ts in categorias.items():
        partes.append(f"<h2 id='{e(cat)}'>{e(cat)}</h2>")
        for t in ts:
            partes.append(f"<div class='t'><h3>{e(t['env_id'])}</h3>")
            meta = (
                f"robot: {e(t.get('robot') or t['supported_robots'])} · control: "
                f"{e(t.get('control_mode', ''))} · acción: {e(t.get('action_shape', ''))} · "
                f"max_episode_steps: {e(t['max_episode_steps'])} · assets: "
                f"{e(t['assets'] or 'ninguno')}"
            )
            partes.append(f"<div class='m'>{meta}</div>")
            for clave, rotulo in (
                ("descripcion", "Tarea"),
                ("aleatorizaciones", "Aleatoriza"),
                ("exito", "Éxito"),
            ):
                if t["doc"].get(clave):
                    partes.append(f"<div class='d'><b>{rotulo}</b> {e(t['doc'][clave])}</div>")
            if t.get("ok"):
                imgs = "".join(
                    f"<img src='{e(t['dir'])}/{e(f)}' title='{e(f)}'>" for f in t["frames"]
                )
                partes.append(f"<div class='f'>{imgs}</div>")
            else:
                partes.append(f"<div class='err'>No se pudo renderizar: {e(t.get('error'))}</div>")
            partes.append("</div>")
    (out / "index.html").write_text("\n".join(partes), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    import mani_skill.envs  # noqa: F401  # pyright: ignore[reportMissingImports]
    from mani_skill.utils.registration import (  # pyright: ignore[reportMissingImports]
        REGISTERED_ENVS,
    )
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="subconjunto de env_id")
    parser.add_argument("--timeout", type=int, default=900, help="segundos por tarea")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)  # subproceso
    args = parser.parse_args(argv)

    seeds = list(range(args.seed, args.seed + args.episodes))
    args.out.mkdir(parents=True, exist_ok=True)
    tareas: list[dict[str, Any]] = []
    uids = args.only or sorted(REGISTERED_ENVS)
    for n, uid in enumerate(uids, start=1):
        spec = REGISTERED_ENVS[uid]
        modulo = inspect.getmodule(spec.cls)
        categoria = (modulo.__name__ if modulo else "otros").replace("mani_skill.envs.", "")
        categoria = categoria.replace("tasks.", "").split(".")[0]
        entrada: dict[str, Any] = {
            "env_id": uid,
            "category": categoria,
            "dir": f"{categoria}/{uid}",
            "max_episode_steps": spec.max_episode_steps,
            "assets": list(spec.asset_download_ids or []),
            "supported_robots": str(getattr(spec.cls, "SUPPORTED_ROBOTS", None)),
            "doc": doc_sections(spec.cls.__doc__ or ""),
        }
        carpeta = args.out / categoria / uid
        if args.one:
            entrada.update(_run_one(uid, spec, seeds, carpeta))
        else:
            entrada.update(_run_isolated(uid, args, carpeta))
        estado = (
            f"ok en {entrada['seconds']} s" if entrada.get("ok") else f"FALLÓ {entrada['error']}"
        )
        if args.one:
            carpeta.mkdir(parents=True, exist_ok=True)
            (carpeta / "result.json").write_text(json.dumps(entrada), encoding="utf-8")
            return 0
        print(f"[{n}/{len(uids)}] {uid}: {estado}", flush=True)
        tareas.append(entrada)
        (args.out / "catalog.json").write_text(json.dumps(tareas, indent=1), encoding="utf-8")
        write_html(args.out, tareas)

    # Una hoja por categoría: el nombre de la tarea encima de sus cuadros.
    por_categoria: dict[str, list[np.ndarray]] = {}
    for t in tareas:
        if not t.get("ok"):
            continue
        cuadros = [np.asarray(Image.open(args.out / t["dir"] / f)) for f in t["frames"]]
        fila = grid(cuadros, columnas=len(cuadros))
        rotulo = Image.new("RGB", (fila.shape[1], 18), "white")
        ImageDraw.Draw(rotulo).text((6, 3), t["env_id"], fill="black")
        por_categoria.setdefault(t["category"], []).append(
            np.concatenate([np.asarray(rotulo), fila], axis=0)
        )
    for cat, filas in por_categoria.items():
        ancho = max(f.shape[1] for f in filas)
        filas = [
            np.pad(f, ((0, 0), (0, ancho - f.shape[1]), (0, 0)), constant_values=255) for f in filas
        ]
        Image.fromarray(np.concatenate(filas, axis=0)).save(args.out / f"{cat}.png")
    ok = sum(1 for t in tareas if t.get("ok"))
    print(f"{ok}/{len(tareas)} tareas; índice: {args.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
