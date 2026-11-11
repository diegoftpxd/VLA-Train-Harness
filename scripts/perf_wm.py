"""Suite PERF (01, 03 y 04): tiempos, memoria y latente del world model, en proceso.

    UV_PROJECT_ENVIRONMENT=.venv-wm uv run --no-sync python scripts/perf_wm.py \\
        --config configs/wm/wan_libero_spatial.yaml --batches 1 4 8 --out out/perf.json

Definida en ``docs/world-model/Test World Model.md``. La lanza
``slurm/wm_libero_fidelity.sbatch`` (con ``CHECKS`` que incluya ``perf``) **antes**
de levantar ``vla-wm``, porque mide la memoria de la GPU desde el mismo proceso
que carga el modelo. PERF-02 (un ``simulate`` por Core) está en
``scripts/check_wm_vs_env.py``.

- **PERF-01:** para cada ``max_batch`` arma el modelo con la misma config (los
  pesos se cargan una vez: ``WanLiberoWorldModel`` guarda el pipeline por
  checkpoint) y cronometra un ``rollout`` de ``max_batch`` secuencias de
  ``--windows`` ventanas, tras una ventana de calentamiento. Informa segundos
  por ventana (una llamada al modelo con todo el lote) y por cuadro imaginado.
  Sugiere el ``max_batch`` con menos segundos por cuadro que entra en memoria.
- **PERF-03:** pico de memoria de la GPU por ``max_batch`` (``torch.cuda``). No
  hay Reward Model real todavía, así que solo se mide ``vla-wm``.
- **PERF-04:** bytes del latente por el wire (msgpack + buffers, como viaja
  entre ``vla-wm`` y Core). Si pasa de 10 MB, se reabre D5.

La medición (``measure``) recibe una fábrica de modelos y una sonda de memoria
opcional: WMAP-T la prueba con ``FakeVideoWorldModel`` en CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from vla_common.serialization import encode
from vla_common.types import Action, Observation
from vla_common.world_model import LatentState, WorldModel, latent_to_wire

D5_LIMIT_BYTES = 10 * 1024 * 1024  # PERF-04: más que esto reabre D5
MEMORY_HEADROOM = 0.90  # PERF-01: un max_batch "entra" si su pico queda bajo el 90 %


class MemoryProbe(Protocol):
    """Sonda de memoria de la GPU (``TorchMemoryProbe`` en el cluster)."""

    def reset(self) -> None: ...
    def peak_bytes(self) -> int: ...
    def total_bytes(self) -> int: ...


class TorchMemoryProbe:
    def __init__(self, device: str = "cuda") -> None:
        import torch  # noqa: PLC0415

        self._torch = torch
        self._device = torch.device(device)

    def reset(self) -> None:
        self._torch.cuda.empty_cache()
        self._torch.cuda.reset_peak_memory_stats(self._device)

    def peak_bytes(self) -> int:
        return int(self._torch.cuda.max_memory_allocated(self._device))

    def total_bytes(self) -> int:
        return int(self._torch.cuda.get_device_properties(self._device).total_memory)


@dataclass
class BatchTiming:
    max_batch: int
    windows: int
    seconds: float = math.nan
    seconds_per_window: float = math.nan
    seconds_per_frame: float = math.nan
    peak_bytes: int | None = None
    error: str | None = None


@dataclass
class PerfReport:
    native_chunk: int
    batches: list[BatchTiming] = field(default_factory=list)
    latent_bytes: int = 0
    total_bytes: int | None = None

    @property
    def fits(self) -> list[BatchTiming]:
        tope = None if self.total_bytes is None else MEMORY_HEADROOM * self.total_bytes
        return [
            b
            for b in self.batches
            if b.error is None and (tope is None or b.peak_bytes is None or b.peak_bytes <= tope)
        ]

    @property
    def best_batch(self) -> int | None:
        """PERF-01: el ``max_batch`` con menos segundos por cuadro que entra en memoria."""
        candidatos = self.fits
        if not candidatos:
            return None
        return min(candidatos, key=lambda b: b.seconds_per_frame).max_batch

    @property
    def peak_bytes(self) -> int | None:
        picos = [b.peak_bytes for b in self.batches if b.peak_bytes is not None]
        return max(picos) if picos else None

    @property
    def reopen_d5(self) -> bool:
        return self.latent_bytes > D5_LIMIT_BYTES

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "best_batch": self.best_batch,
            "peak_bytes": self.peak_bytes,
            "reopen_d5": self.reopen_d5,
        }

    def text(self) -> str:
        gib = 1024**3
        lineas = ["max_batch  s/ventana  s/cuadro   pico GiB"]
        for b in self.batches:
            if b.error is not None:
                lineas.append(f"{b.max_batch:>9}  ERROR: {b.error}")
                continue
            pico = "—" if b.peak_bytes is None else f"{b.peak_bytes / gib:.2f}"
            lineas.append(
                f"{b.max_batch:>9}  {b.seconds_per_window:>9.2f}  {b.seconds_per_frame:>8.3f}"
                f"  {pico:>9}"
            )
        total = "—" if self.total_bytes is None else f"{self.total_bytes / gib:.1f} GiB"
        lineas.append(f"PERF-01: max_batch sugerido {self.best_batch} (GPU de {total})")
        pico = "—" if self.peak_bytes is None else f"{self.peak_bytes / gib:.2f} GiB"
        lineas.append(f"PERF-03: pico de vla-wm {pico} (sin Reward Model real en la GPU)")
        lineas.append(
            f"PERF-04: latente de {self.latent_bytes / 1024:.1f} KiB por el wire"
            f"{' — supera 10 MB: reabrir D5' if self.reopen_d5 else ''}"
        )
        return "\n".join(lineas)


def latent_wire_bytes(latent: LatentState) -> int:
    """Bytes del latente tal como viaja en la respuesta de ``encode``."""
    return sum(len(frame) for frame in encode({"ok": True, "latent": latent_to_wire(latent)}))


def _secuencias(
    n: int, acciones: int, action: Sequence[float], chunk: int | None = None
) -> list[list[list[Action]]]:
    valores = np.asarray(action, dtype=np.float32)
    largo = chunk or acciones
    chunks = [
        [Action(values=valores.copy()) for _ in range(min(largo, acciones - i))]
        for i in range(0, acciones, largo)
    ]
    return [chunks for _ in range(n)]


def measure(
    build: Callable[[int], WorldModel],
    start: Observation,
    batches: Sequence[int],
    windows: int,
    action: Sequence[float],
    probe: MemoryProbe | None = None,
) -> PerfReport:
    """PERF-01/03/04. ``build(max_batch)`` arma el modelo; los modelos se cierran
    todos al final (cerrar uno podría liberar recursos que comparten)."""
    abiertos: list[WorldModel] = []
    try:
        primero = build(batches[0])
        abiertos.append(primero)
        nativo = primero.spec.native_chunk
        reporte = PerfReport(
            native_chunk=nativo,
            latent_bytes=latent_wire_bytes(primero.encode(start)),
            total_bytes=None if probe is None else probe.total_bytes(),
        )
        for i, b in enumerate(batches):
            fila = BatchTiming(max_batch=b, windows=windows)
            reporte.batches.append(fila)
            try:
                model = primero if i == 0 else build(b)
                if i:
                    abiertos.append(model)
                latent = model.encode(start)
                model.rollout(latent, _secuencias(b, nativo, action))  # calentamiento
                if probe is not None:
                    probe.reset()
                t0 = time.perf_counter()
                model.rollout(latent, _secuencias(b, windows * nativo, action))
                fila.seconds = time.perf_counter() - t0
            except Exception as error:  # noqa: BLE001  (OOM u otra falla: se informa y sigue)
                fila.error = f"{type(error).__name__}: {error}"[:300]
                continue
            fila.seconds_per_window = fila.seconds / windows
            fila.seconds_per_frame = fila.seconds / (windows * nativo * b)
            if probe is not None:
                fila.peak_bytes = probe.peak_bytes()
        return reporte
    finally:
        for model in abiertos:
            model.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="perf_wm")
    parser.add_argument("--config", required=True, type=Path, help="YAML de vla-wm")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--windows", type=int, default=4, help="ventanas cronometradas")
    parser.add_argument("--out", type=Path, help="JSON con el resultado")
    args = parser.parse_args(argv)

    from vla_wm.cli import SmokeTestable, load_config  # noqa: PLC0415
    from vla_wm.factory import build_world_model  # noqa: PLC0415

    bloque = {k: v for k, v in load_config(args.config)["world_model"].items() if k != "record"}
    accion = bloque.get("smoke_action") or [0.0] * int(
        bloque.get("action", {}).get("env_action_dim", 7)
    )

    def build(max_batch: int) -> WorldModel:
        return build_world_model({**bloque, "max_batch": max_batch})

    referencia = build(args.batches[0])
    try:
        assert isinstance(referencia, SmokeTestable), "el modelo no tiene smoke_start()"
        inicio = referencia.smoke_start()
    finally:
        referencia.close()
    # Solo un modelo en CUDA tiene memoria de GPU que medir (el falso corre en CPU).
    dispositivo = str(bloque.get("device", "cpu"))
    sonda = (
        TorchMemoryProbe(dispositivo) if dispositivo.startswith("cuda") and _hay_cuda() else None
    )
    reporte = measure(build, inicio, args.batches, args.windows, accion, sonda)
    print(reporte.text())
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reporte.to_dict(), indent=2, default=str), "utf-8")
    return 0 if reporte.fits else 1


def _hay_cuda() -> bool:
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


if __name__ == "__main__":
    sys.exit(main())
