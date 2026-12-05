"""Corrida de la sonda de π0 (``docs/probe/Probe Design.md``, etapa 2).

    uv run --extra pi0 python scripts/probe_pi0.py \\
        --config configs/probe/pi0_base.yaml --out probe/runs/pi0_base

Carga la política del bloque ``policy`` (igual que el Learner), la envuelve en
``RecordingPolicy`` y recorre la grilla escenas × instrucciones del banco de la etapa 1
(``probe.scenes``). Por cada escena hace **una** inferencia en batch con todas las
instrucciones del pool, y escribe un registro por llamada. No entrena ni pasa por Core.

Cortes: ``--scenes`` / ``--instructions`` limitan a esos ``scene_id`` / instrucciones;
``--max-scenes`` / ``--max-instructions`` toman los primeros N (para una prueba chica).

Ruido (``probe.noise``): ``per_scene`` (por defecto) usa la misma semilla para todas las
instrucciones de una escena, así las diferencias de acción vienen solo del texto;
``fixed`` usa ``probe.noise_seed`` en todas las llamadas.

Para un modelo ajustado: ``probe.camera_map`` traduce las cámaras del banco a las del
modelo y ``probe.state_stats`` normaliza el estado con las estadísticas del modelo. La
acción se guarda siempre sin desnormalizar, así es comparable entre modelos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from vla_common import Observation

REPO = Path(__file__).resolve().parents[1]


def load_bank(scenes_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    escenas = [
        json.loads(linea)
        for linea in (scenes_dir / "scenes.jsonl").read_text(encoding="utf-8").splitlines()
        if linea.strip()
    ]
    pool = json.loads((scenes_dir / "instructions.json").read_text(encoding="utf-8"))
    return escenas, pool


def select(
    escenas: list[dict[str, Any]],
    pool: list[dict[str, Any]],
    scene_ids: list[str] | None = None,
    instructions: list[str] | None = None,
    max_scenes: int | None = None,
    max_instructions: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aplica los cortes de la grilla, conservando el orden del banco."""
    if scene_ids:
        faltan = set(scene_ids) - {e["scene_id"] for e in escenas}
        if faltan:
            raise ValueError(f"escenas que no están en el banco: {sorted(faltan)}")
        escenas = [e for e in escenas if e["scene_id"] in scene_ids]
    if instructions is not None:
        faltan = set(instructions) - {p["instruction"] for p in pool}
        if faltan:
            raise ValueError(f"instrucciones que no están en el pool: {sorted(faltan)}")
        pool = [p for p in pool if p["instruction"] in instructions]
    return escenas[:max_scenes], pool[:max_instructions]


def call_metas(escena: dict[str, Any], pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Metadatos de cada llamada de una escena (una por instrucción del pool)."""
    return [
        {
            "scene_id": escena["scene_id"],
            "scene_env_id": escena["env_id"],
            "scene_task": escena["scene_task"],
            "seed": escena["seed"],
            "instruction": p["instruction"],
            "instruction_env_id": p.get("env_id"),
            "instruction_kind": p.get("kind", "task"),
            "matched": p["instruction"] == escena["scene_task"]
            or escena["env_id"] in p.get("env_ids", ()),
        }
        for p in pool
    ]


def noise_seed_for(escena: dict[str, Any], modo: str, fija: int) -> int:
    if modo == "per_scene":
        return zlib.crc32(escena["scene_id"].encode())  # estable entre procesos
    if modo == "fixed":
        return fija
    raise ValueError(f"probe.noise desconocido: {modo!r} (per_scene | fixed)")


def load_scene(
    scenes_dir: Path, escena: dict[str, Any], camera_map: dict[str, str] | None = None
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Imágenes canónicas (``float32`` CHW en ``[0, 1]``) y ``proprio`` de una escena.

    ``camera_map`` (cámara del banco → cámara del modelo) renombra las que nombra.
    """
    mapa = camera_map or {}
    with np.load(scenes_dir / escena["file"]) as datos:
        imagenes = {
            mapa.get(c := k.removeprefix("image."), c): np.transpose(datos[k], (2, 0, 1)).astype(
                np.float32
            )
            / 255.0
            for k in datos.files
            if k.startswith("image.")
        }
        proprio = datos["proprio"].astype(np.float32)
    return imagenes, proprio


def provenance() -> dict[str, Any]:
    """Commit de git y hash de ``uv.lock`` (como pide CLAUDE.md para cada corrida)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        sucio = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, sucio = None, None
    lock = REPO / "uv.lock"
    return {
        "git_commit": commit,
        "git_dirty": sucio,  # True: el código corrido no es exactamente ese commit
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
    }


def main(argv: list[str] | None = None) -> int:
    from vla_learner import builder  # noqa: F401 - registra las políticas
    from vla_learner.policy.normalizer import ActionNormalizer
    from vla_learner.probe import ProbeWriter, RecordingPolicy
    from vla_learner.registry import Registry

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*", help="solo estos scene_id")
    parser.add_argument("--instructions", nargs="*", help="solo estas instrucciones")
    parser.add_argument("--bank", help="banco de escenas (pisa probe.scenes)")
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--max-instructions", type=int)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], help="pisa policy.torch_dtype")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.dtype:
        config["policy"]["torch_dtype"] = args.dtype
    sonda = config.setdefault("probe", {})
    if args.bank:
        sonda["scenes"] = args.bank  # queda también en run.json
    scenes_dir = Path(sonda.get("scenes", "probe/scenes"))
    escenas, pool = select(
        *load_bank(scenes_dir),
        scene_ids=args.scenes,
        instructions=args.instructions,
        max_scenes=args.max_scenes,
        max_instructions=args.max_instructions,
    )
    capas = [int(k) for k in sonda.get("probe_layers", [9])]
    modo_ruido = sonda.get("noise", "per_scene")
    torch.manual_seed(int(config.get("seed", 0)))

    inicio = time.perf_counter()
    policy = Registry.build("policy", dict(config["policy"]))
    if sonda.get("state_stats"):
        # Solo en el procesador (CPU): normaliza el estado, no toca la acción.
        policy.processor.state_normalizer = ActionNormalizer.from_file(Path(sonda["state_stats"]))
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    policy.to(device).eval()
    carga_s = round(time.perf_counter() - inicio, 1)
    print(f"política cargada en {carga_s} s en {device}", flush=True)

    writer = ProbeWriter(
        args.out,
        {
            "config": config,
            "config_file": str(args.config),
            "scenes_dir": str(scenes_dir),
            "n_scenes": len(escenas),
            "instructions": [p["instruction"] for p in pool],
            "probe_layers": capas,
            "noise": modo_ruido,
            "device": str(device),
            "torch": torch.__version__,
            "load_s": carga_s,
            **provenance(),
        },
    )
    grabadora = RecordingPolicy(policy, writer, layers=capas)
    tiempos: list[float] = []
    for n, escena in enumerate(escenas, start=1):
        imagenes, proprio = load_scene(scenes_dir, escena, sonda.get("camera_map"))
        metas = call_metas(escena, pool)
        observaciones = [
            Observation(images=imagenes, proprio=proprio, instruction=m["instruction"])
            for m in metas
        ]
        semilla = noise_seed_for(escena, modo_ruido, int(sonda.get("noise_seed", 0)))
        t0 = time.perf_counter()
        grabadora.record(policy.processor(observaciones), metas, noise_seed=semilla)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tiempos.append(time.perf_counter() - t0)
        print(
            f"[{n}/{len(escenas)}] {escena['scene_id']}: {len(metas)} llamadas "
            f"en {tiempos[-1]:.2f} s",
            flush=True,
        )
    resumen = {
        "calls": len(escenas) * len(pool),
        "scenes": len(escenas),
        "instructions": len(pool),
        "s_per_scene_mean": round(float(np.mean(tiempos)), 3) if tiempos else None,
        "max_memory_gib": (
            round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")
    print(json.dumps(resumen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
