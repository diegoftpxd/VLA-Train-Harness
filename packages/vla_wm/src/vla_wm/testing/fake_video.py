"""``FakeVideoWorldModel`` y ``ScriptedSuccessDetector``: la base de video sin GPU.

Ver ``docs/world-model/Test World Model.md`` ("Herramientas comunes"). El modelo
falso cumple el contrato de un modelo de video sin aprender nada, y es
determinista para que un test prediga exactamente qué cuadro sale de cada
acción:

- cada cuadro es un color uniforme cuyo canal **rojo** es la suma acumulada de
  la primera dimensión de las acciones (nativas), recortada a ``[0, 255]``;
- el contexto guarda el último rojo;
- con ``noise > 0``, el canal **verde** es aleatorio (de ``self._rng``), para
  probar las semillas;
- registra cada llamada a ``_predict_window`` (tamaño de batch y acciones) y
  las acciones que recibe ``_advance_context``.

También es el ``type: fake_video`` de la factory, para probar la CLI y los
videos sin pesos (``configs/wm/fake_video.yaml``).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from vla_common.types import Array, Observation
from vla_wm.actions import ActionAdapter
from vla_wm.observations import MissingCameras, ObservationCodec
from vla_wm.success import NullSuccessDetector, SuccessDetector
from vla_wm.video import RolloutRecorder
from vla_wm.video_model import ProprioMode, VideoContext, VideoWorldModel


class ScriptedSuccessDetector(SuccessDetector):
    """Éxito cuando el rojo del cuadro llega a ``red``. Con acciones de valor 1 en
    ``FakeVideoWorldModel`` (inicio negro), eso es la acción número ``red``."""

    def __init__(self, red: int, threshold: float = 0.5) -> None:
        super().__init__(threshold)
        self.red = red

    def probability(self, frames: Array, instructions: list[str]) -> Array:
        return (frames[:, 0, 0, 0, 0] >= self.red).astype(np.float32)


class FakeVideoWorldModel(VideoWorldModel):
    TYPE: ClassVar[str] = "fake_video"

    def __init__(
        self,
        *,
        native_chunk: int = 4,
        max_steps: int = 20,
        max_batch: int = 8,
        missing_cameras: MissingCameras = "hold",
        proprio: ProprioMode = "hold",
        size: int = 8,
        noise: int = 0,
        action_adapter: ActionAdapter | None = None,
        codec: ObservationCodec | None = None,
        success: SuccessDetector | None = None,
        recorder: RolloutRecorder | None = None,
        seed: int = 0,
    ) -> None:
        self.noise = noise
        self.size = size
        self.loads = 0
        self.batch_sizes: list[int] = []  # B de cada llamada a _predict_window
        self.windows: list[Array] = []  # acciones recibidas en cada llamada
        self.advanced: list[Array] = []  # acciones de cada llamada a _advance_context
        super().__init__(
            action_adapter=action_adapter or ActionAdapter(2),
            codec=codec
            or ObservationCodec({"front": "main"}, native_size=size, canonical_size=size),
            success=success or NullSuccessDetector(),
            max_steps=max_steps,
            native_chunk=native_chunk,
            max_batch=max_batch,
            missing_cameras=missing_cameras,
            proprio=proprio,
            recorder=recorder,
            seed=seed,
        )

    def _load(self) -> None:
        self.loads += 1

    def smoke_start(self) -> Observation:
        inicio = super().smoke_start()
        negro = {c: np.zeros_like(img) for c, img in inicio.images.items()}
        return Observation(images=negro, proprio=np.zeros(2, np.float32), instruction="smoke")

    def _encode_context(self, frames: Array, observation: Observation) -> VideoContext:
        return VideoContext(arrays={"red": np.array([frames[-1, 0, 0, 0, 0]], dtype=np.float32)})

    def _predict_window(self, contexts: list[VideoContext], actions: Array) -> Array:
        self.batch_sizes.append(len(contexts))
        self.windows.append(np.array(actions, copy=True))
        n = actions.shape[1]
        vistas = len(self.codec.views)
        cuadros = np.zeros((len(contexts), n, vistas, self.size, self.size, 3), dtype=np.uint8)
        for b, contexto in enumerate(contexts):
            rojos = np.clip(contexto.arrays["red"][0] + np.cumsum(actions[b, :, 0]), 0, 255)
            cuadros[b, ..., 0] = np.round(rojos).astype(np.uint8)[:, None, None, None]
            if self.noise:
                verdes = self._rng.integers(0, self.noise + 1, size=n)
                cuadros[b, ..., 1] = verdes.astype(np.uint8)[:, None, None, None]
        return cuadros

    def _advance_context(
        self, context: VideoContext, frames: Array, actions: Array
    ) -> VideoContext:
        self.advanced.append(np.array(actions, copy=True))
        return VideoContext(arrays={"red": np.array([frames[-1, 0, 0, 0, 0]], dtype=np.float32)})
