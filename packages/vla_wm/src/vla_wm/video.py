"""``RolloutRecorder``: un video MP4 por secuencia imaginada.

Definido en ``docs/world-model/World Model Architecture.md``. Sirve para ver qué
imagina el modelo, igual que ``--record`` en ``vla-env`` muestra lo que hace el
ambiente. Mismas reglas que ``EpisodeRecorder`` de ``vla_env`` (que no se
importa: ``vla_wm`` no depende de ``vla_env``): un cuadro por acción más el del
inicio, escritura a medida que avanza (sin acumular cuadros en memoria) e
``imageio`` importado perezosamente (extra ``video``).

    <dir>/<LLLL>_<SS>_<tarea>_{success,truncated,open}.mp4

``LLLL`` es el número de llamada a ``rollout`` y ``SS`` el de la secuencia.
``open`` es una secuencia cuyas acciones se acabaron sin terminar ni truncar.
Las que quedan abiertas al cerrar el grabador terminan como ``_incomplete``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from vla_common.types import Array

DEFAULT_FPS = 20

Outcome = Literal["success", "truncated", "open"]


class FrameWriter(Protocol):
    def append_data(self, frame: np.ndarray) -> None: ...
    def close(self) -> None: ...


WriterFactory = Callable[[Path, int], FrameWriter]


def imageio_writer(path: Path, fps: int) -> FrameWriter:
    """Escritor MP4 (H.264) de ``imageio``; se reproduce en navegadores."""
    import imageio.v2 as imageio  # pyright: ignore[reportMissingImports]

    return imageio.get_writer(  # type: ignore[no-any-return]
        str(path), fps=fps, codec="libx264", quality=7, macro_block_size=1
    )


def frame_from_views(views: Array) -> Array:
    """Vistas nativas ``[V, H, W, 3]`` ``uint8`` → un cuadro HWC, lado a lado."""
    return np.concatenate(list(np.asarray(views, dtype=np.uint8)), axis=1)


def _slug(texto: str, largo: int = 60) -> str:
    return re.sub(r"[^a-z0-9]+", "_", texto.lower()).strip("_")[:largo] or "tarea"


class RolloutRecorder:
    def __init__(
        self,
        directory: str | Path,
        fps: int = DEFAULT_FPS,
        writer_factory: WriterFactory = imageio_writer,
    ) -> None:
        self.directory = Path(directory)
        self.fps = int(fps)
        self._factory = writer_factory
        self._abiertos: dict[int, tuple[FrameWriter, Path, str]] = {}
        self.saved: list[Path] = []  # videos terminados, en orden

    def start(self, call_index: int, sequence_index: int, instruction: str) -> None:
        if sequence_index in self._abiertos:
            self._cerrar(sequence_index, "incomplete")
        self.directory.mkdir(parents=True, exist_ok=True)
        nombre = f"{call_index:04d}_{sequence_index:02d}_{_slug(instruction)}"
        ruta = self.directory / f"{nombre}.partial.mp4"
        self._abiertos[sequence_index] = (self._factory(ruta, self.fps), ruta, nombre)

    def add(self, sequence_index: int, views: Array) -> None:
        if sequence_index not in self._abiertos:
            raise RuntimeError(
                f"RolloutRecorder.add sin start() para la secuencia {sequence_index}"
            )
        self._abiertos[sequence_index][0].append_data(frame_from_views(views))

    def finish(self, sequence_index: int, outcome: Outcome) -> Path | None:
        return self._cerrar(sequence_index, outcome)

    def close(self) -> None:
        """Cierra lo que quedó abierto como ``_incomplete``."""
        for indice in list(self._abiertos):
            self._cerrar(indice, "incomplete")

    def _cerrar(self, sequence_index: int, resultado: str) -> Path | None:
        if sequence_index not in self._abiertos:
            return None
        writer, ruta, nombre = self._abiertos.pop(sequence_index)
        writer.close()
        destino = self.directory / f"{nombre}_{resultado}.mp4"
        ruta.replace(destino)
        self.saved.append(destino)
        return destino


def build_recorder(config: dict[str, Any] | str | Path) -> RolloutRecorder:
    """``record:`` de la config (un directorio, o ``{dir, fps}``) → grabador."""
    if isinstance(config, (str, Path)):
        return RolloutRecorder(config)
    opciones = dict(config)
    if "dir" not in opciones:
        raise ValueError("world_model.record necesita `dir` (carpeta de los videos)")
    desconocidas = set(opciones) - {"dir", "fps"}
    if desconocidas:
        raise ValueError(f"opciones desconocidas en world_model.record: {sorted(desconocidas)}")
    return RolloutRecorder(opciones["dir"], fps=opciones.get("fps", DEFAULT_FPS))
