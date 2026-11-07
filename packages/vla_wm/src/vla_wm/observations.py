"""``ObservationCodec``: imágenes canónicas ↔ cuadros nativos del world model.

Definido en ``docs/world-model/World Model Architecture.md``. Canónico es lo que
usa todo el harness: ``float32``, CHW, 3 canales, en ``[0, 1]``, con los nombres
de cámara del dataset y la orientación del dataset. Nativo es lo que usa el
modelo: ``uint8``, HWC, a ``native_size``, y quizás rotado 180° (el simulador de
LIBERO y su dataset difieren en eso; el modelo pudo entrenarse con cualquiera).

``cameras`` mapea nombre canónico → vista del modelo, en el orden de las vistas.
Las cámaras canónicas que el modelo no predice (``all_cameras`` menos las de
``cameras``) se completan con ``missing_cameras``: ``hold`` repite la imagen del
inicio y ``drop`` las omite. El reescalado es por vecino más cercano: no hace
falta otra dependencia y no inventa valores.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from vla_common.types import Array, Observation

MissingCameras = Literal["hold", "drop"]


def _resize(image: Array, size: int) -> Array:
    """Reescala HWC a ``size``×``size`` por vecino más cercano."""
    alto, ancho = image.shape[:2]
    if (alto, ancho) == (size, size):
        return image
    filas = (np.arange(size) * alto // size).clip(0, alto - 1)
    columnas = (np.arange(size) * ancho // size).clip(0, ancho - 1)
    return image[filas][:, columnas]


class ObservationCodec:
    def __init__(
        self,
        cameras: dict[str, str],
        *,
        native_size: int,
        canonical_size: int,
        rotate_180: bool = False,
        all_cameras: list[str] | None = None,
    ) -> None:
        if not cameras:
            raise ValueError("ObservationCodec necesita al menos una cámara")
        self.cameras = dict(cameras)
        self.views = list(cameras.values())
        self.native_size = native_size
        self.canonical_size = canonical_size
        self.rotate_180 = rotate_180
        self.all_cameras = list(all_cameras) if all_cameras is not None else list(cameras)
        faltan = [c for c in cameras if c not in self.all_cameras]
        if faltan:
            raise ValueError(f"cámaras del modelo {faltan} que no están en all_cameras")

    @property
    def missing(self) -> list[str]:
        """Cámaras canónicas que el modelo no predice."""
        return [c for c in self.all_cameras if c not in self.cameras]

    def output_cameras(self, missing_cameras: MissingCameras) -> list[str]:
        """Las cámaras que trae cada observación predicha (las que publica el ``spec``)."""
        if missing_cameras == "hold":
            return list(self.all_cameras)
        if missing_cameras == "drop":
            return list(self.cameras)
        raise ValueError(f"missing_cameras desconocido: {missing_cameras!r}")

    def to_native(self, observation: Observation) -> Array:
        """``[V, native_size, native_size, 3]`` ``uint8``, una vista por cámara del modelo."""
        faltan = [c for c in self.cameras if c not in observation.images]
        if faltan:
            raise ValueError(f"faltan las cámaras {faltan} en la observación")
        vistas = []
        for camara in self.cameras:
            imagen = np.asarray(observation.images[camara], dtype=np.float32)
            hwc = np.clip(np.transpose(imagen, (1, 2, 0)), 0.0, 1.0) * 255.0 + 0.5
            hwc = hwc.astype(np.uint8)
            if self.rotate_180:
                hwc = hwc[::-1, ::-1]
            vistas.append(_resize(hwc, self.native_size))
        return np.stack(vistas)

    def to_canonical(self, frame: Array) -> Array:
        """Una vista nativa (``[H, W, 3]`` ``uint8``) → canónica ``float32`` CHW."""
        hwc = np.asarray(frame)
        if self.rotate_180:
            hwc = hwc[::-1, ::-1]
        hwc = _resize(hwc, self.canonical_size)
        return np.ascontiguousarray(np.transpose(hwc, (2, 0, 1))).astype(np.float32) / np.float32(
            255.0
        )

    def to_images(
        self,
        frames: Array,
        start_images: dict[str, Array],
        missing_cameras: MissingCameras,
    ) -> dict[str, Array]:
        """Cuadros nativos ``[V, H, W, 3]`` → imágenes canónicas de ``output_cameras``.

        ``start_images`` son las imágenes canónicas del inicio, para ``hold``.
        """
        imagenes = {c: self.to_canonical(frames[v]) for v, c in enumerate(self.cameras)}
        if missing_cameras == "hold":
            for camara in self.missing:
                if camara not in start_images:
                    raise ValueError(f"falta la imagen de inicio de {camara!r} para `hold`")
                imagenes[camara] = start_images[camara]
        return {c: imagenes[c] for c in self.output_cameras(missing_cameras)}
