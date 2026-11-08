"""Punto de entrada de un proceso WorldModel (``uv run vla-wm --config ...``).

Definido en ``docs/world-model/World Model Architecture.md``. Dos modos:

- **Servidor** (por defecto): construye el world model del YAML y lo sirve por
  ZeroMQ hasta Ctrl-C. ``--address`` pisa ``server.address``.
- **``--smoke N``**: prueba el modelo sin Core ni Learner. Toma un inicio del
  propio modelo (``smoke_start()``), hace ``encode`` y un ``rollout`` de N
  secuencias con la acción de prueba (``world_model.smoke_action``, o ceros)
  hasta ``max_steps``, en chunks de ``native_chunk`` acciones, verifica lo
  mínimo del contrato (formas, imágenes canónicas, ``reward=None``) e informa
  los tiempos.

En los dos modos, ``--record DIR`` graba un MP4 por secuencia imaginada (pisa
``world_model.record.dir``; solo modelos de video, ver ``vla_wm/video.py``).
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import yaml

from vla_common.types import Action, Observation, StepResult
from vla_common.world_model import WorldModel
from vla_wm.factory import build_world_model
from vla_wm.server import WorldModelServer

DEFAULT_ADDRESS = "tcp://127.0.0.1:5701"


@runtime_checkable
class SmokeTestable(Protocol):
    """Lo que ``--smoke`` necesita además del contrato: un inicio propio."""

    def smoke_start(self) -> Observation: ...


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def world_model_config(config: dict[str, Any], record: Path | None = None) -> dict[str, Any]:
    """El bloque ``world_model``, con ``record.dir`` pisado por ``record`` si se da."""
    bloque = dict(config.get("world_model", {}))
    if record is not None:
        previo = bloque.get("record")
        bloque["record"] = {**(previo if isinstance(previo, dict) else {}), "dir": str(record)}
    return bloque


def build_server(
    config: dict[str, Any], address: str | None = None, record: Path | None = None
) -> WorldModelServer:
    """World model del bloque ``world_model`` servido en ``address`` (o en ``server.address``)."""
    model = build_world_model(world_model_config(config, record))
    direccion = address or config.get("server", {}).get("address", DEFAULT_ADDRESS)
    return WorldModelServer(model, direccion)


@dataclass
class SmokeReport:
    spec: str
    sequences: int
    steps: int  # StepResult devueltos, sumando todas las secuencias
    frames: int  # acciones de bajo nivel imaginadas, sumando todas las secuencias
    seconds_encode: float
    seconds_rollout: float

    @property
    def frames_per_second(self) -> float:
        return self.frames / self.seconds_rollout if self.seconds_rollout > 0 else float("inf")

    def text(self) -> str:
        return "\n".join(
            [
                f"spec: {self.spec}",
                f"secuencias: {self.sequences}  pasos: {self.steps}  acciones: {self.frames}",
                f"encode: {self.seconds_encode * 1000:.2f} ms",
                f"rollout: {self.seconds_rollout * 1000:.2f} ms "
                f"({self.frames_per_second:.1f} acciones/s)",
            ]
        )


def _verificar(pasos: list[list[StepResult]], model: WorldModel) -> None:
    """Lo mínimo del contrato, para que el smoke falle fuerte si el modelo no lo cumple."""
    spec = model.spec
    forma = (3, spec.image_size, spec.image_size)
    for secuencia in pasos:
        for paso in secuencia:
            if paso.reward is not None:
                raise ValueError("el world model devolvió una recompensa (la pone Core)")
            if set(paso.observation.images) != set(spec.cameras):
                raise ValueError(
                    f"cámaras {sorted(paso.observation.images)}; el spec declara {spec.cameras}"
                )
            for camara, imagen in paso.observation.images.items():
                if imagen.dtype != np.float32 or imagen.shape != forma:
                    raise ValueError(
                        f"cámara {camara}: {imagen.shape} {imagen.dtype}; "
                        f"se esperaba {forma} float32"
                    )
                if float(imagen.min()) < 0.0 or float(imagen.max()) > 1.0:
                    raise ValueError(f"cámara {camara}: valores fuera de [0, 1]")


def run_smoke(model: WorldModel, sequences: int, action: list[float] | None = None) -> SmokeReport:
    """``encode`` de ``model.smoke_start()`` y ``rollout`` de ``sequences`` secuencias
    de la acción de prueba hasta ``max_steps``, en chunks de ``native_chunk``
    acciones (así un modelo de video no rellena cada ventana: con Wan, un chunk de
    una acción costaría una ventana de 8 cuadros por acción)."""
    if not isinstance(model, SmokeTestable):
        raise ValueError(f"{type(model).__name__} no implementa smoke_start(); no admite --smoke")
    spec = model.spec
    valores = np.asarray(
        action if action is not None else np.zeros(spec.action_dim), dtype=np.float32
    )
    ancho = max(1, spec.native_chunk)
    secuencia = [
        [Action(values=valores) for _ in range(min(ancho, spec.max_steps - inicio))]
        for inicio in range(0, spec.max_steps, ancho)
    ]

    inicio = time.perf_counter()
    latent = model.encode(model.smoke_start())
    seconds_encode = time.perf_counter() - inicio
    inicio = time.perf_counter()
    pasos = model.rollout(latent, [secuencia] * sequences)
    seconds_rollout = time.perf_counter() - inicio

    _verificar(pasos, model)
    return SmokeReport(
        spec=str(spec),
        sequences=sequences,
        steps=sum(len(s) for s in pasos),
        frames=sum(int(s[-1].info["wm_steps"]) for s in pasos if s),
        seconds_encode=seconds_encode,
        seconds_rollout=seconds_rollout,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vla-wm")
    parser.add_argument("--config", required=True, type=Path, help="YAML del proceso WorldModel.")
    parser.add_argument("--address", help="Pisa server.address.")
    parser.add_argument(
        "--smoke", type=int, metavar="N", help="Prueba local de N secuencias, sin red."
    )
    parser.add_argument(
        "--record", type=Path, metavar="DIR", help="Graba un MP4 por secuencia imaginada en DIR."
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.smoke is not None:
        bloque = world_model_config(config, args.record)
        model = build_world_model(bloque)
        try:
            print(run_smoke(model, args.smoke, bloque.get("smoke_action")).text())
        finally:
            model.close()
        return 0

    server = build_server(config, args.address, args.record)
    direccion = server.start()
    print(f"WorldModel atendiendo en {direccion}. Ctrl-C para salir.", flush=True)
    try:
        threading.Event().wait()  # bloquea hasta Ctrl-C
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()  # también cierra el modelo
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
