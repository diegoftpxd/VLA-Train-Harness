"""``SuccessDetector``: decide el éxito sobre cuadros predichos.

Definido en ``docs/world-model/World Model Architecture.md`` (decisión D8 del
diseño). Un world model de video no tiene un ``done`` propio: la terminación de
un episodio imaginado sale de un detector que mira los cuadros. El éxito es
``probability >= threshold`` (inclusivo): con ``threshold=0`` todo cuadro cuenta
como éxito, que es lo que usa la fábrica de la suite WM para ``always_success``.

``ClassifierSuccessDetector`` es el clasificador ResNet de WoVR. Necesita
``torch`` y el fork de DiffSynth (extra ``wan``), que importa recién al cargar:
``import vla_wm.success`` funciona sin el extra (ARCH-WM-03).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from vla_common.types import Array

# Cómo se instala lo que necesitan el adaptador Wan y su clasificador.
WAN_INSTALL = "UV_PROJECT_ENVIRONMENT=.venv-wm uv sync --package vla-wm --extra wan"


class SuccessDetector(ABC):
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)

    @abstractmethod
    def probability(self, frames: Array, instructions: list[str]) -> Array:
        """``frames``: ``[B, V, H, W, 3]`` ``uint8`` nativos → ``[B]`` en ``[0, 1]``."""

    def is_success(self, frames: Array, instructions: list[str]) -> Array:
        return self.probability(frames, instructions) >= self.threshold


class NullSuccessDetector(SuccessDetector):
    """Nunca da éxito (salvo con ``threshold=0``): las secuencias solo truncan."""

    def probability(self, frames: Array, instructions: list[str]) -> Array:
        return np.zeros(len(frames), dtype=np.float32)


class ClassifierSuccessDetector(SuccessDetector):
    """El clasificador de éxito de WoVR (``resnet_rm.pth``, ``ResnetRewModel`` del
    fork de DiffSynth de RLinf).

    Mira la **primera vista** de cada cuadro (la del modelo de video, que tiene una
    sola), la pasa a ``[-1, 1]`` CHW ``float32`` como en RLinf y devuelve la salida
    del clasificador, que ya viene redondeada a 0 o 1 (ver "Respuestas del
    reconocimiento" en ``World Model Design.md``): con salida binaria, ``threshold``
    0,5 o 0,9 dan lo mismo.

    Con ``task_embedding=True`` usa la variante condicionada por la tarea
    (``TaskEmbedResnetRewModel``), que necesita ``task_suite`` y sí usa
    ``instructions``.

    Los pesos se cargan con ``load()``, que el adaptador llama al cargar el modelo
    para resolver una ruta relativa contra su checkpoint y, si ``device`` no se
    fijó, para correr en el mismo dispositivo que el modelo. Si nadie lo llamó, se
    cargan en la primera ``probability`` (en ``cuda``).
    """

    def __init__(
        self,
        weights: str,
        threshold: float = 0.5,
        device: str | None = None,
        task_embedding: bool = False,
        task_suite: str | None = None,
        batch_size: int = 64,
    ) -> None:
        super().__init__(threshold)
        if task_embedding and not task_suite:
            raise ValueError("task_embedding=True necesita `task_suite` (p. ej. libero_spatial)")
        if batch_size <= 0:
            raise ValueError(f"batch_size debe ser > 0; vale {batch_size}")
        self.weights = weights
        self.device = device
        self.task_embedding = task_embedding
        self.task_suite = task_suite
        self.batch_size = batch_size
        self._model: Any = None

    @classmethod
    def from_module(
        cls,
        module: Any,
        *,
        threshold: float = 0.5,
        device: str = "cpu",
        task_embedding: bool = False,
    ) -> ClassifierSuccessDetector:
        """Detector sobre un módulo ya armado (con ``predict_rew``). Sirve para
        probar el preprocesado sin los pesos ni el fork (SUC-02)."""
        detector = cls("<módulo>", threshold, device, task_embedding, task_suite="<módulo>")
        detector._model = module.to(device).eval()
        return detector

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self, base_dir: str | Path | None = None, device: str | None = None) -> None:
        """Carga los pesos. Una ruta relativa se busca primero en ``base_dir`` (el
        checkpoint del world model) y si no, desde el directorio actual."""
        if self._model is not None:
            return
        try:
            from diffsynth.models.reward_model import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
                ResnetRewModel,
                TaskEmbedResnetRewModel,
            )
        except ImportError as error:
            raise ImportError(
                f"ClassifierSuccessDetector necesita el extra `wan`: {WAN_INSTALL} ({error})"
            ) from error
        if self.device is None:
            self.device = device or "cuda"
        ruta = Path(self.weights)
        if not ruta.is_absolute() and base_dir is not None and (Path(base_dir) / ruta).exists():
            ruta = Path(base_dir) / ruta
        if not ruta.exists():
            raise FileNotFoundError(f"no están los pesos del clasificador: {ruta}")
        if self.task_embedding:
            modelo = TaskEmbedResnetRewModel(
                checkpoint_path=str(ruta), task_suite_name=str(self.task_suite)
            )
        else:
            modelo = ResnetRewModel(str(ruta))
        self._model = modelo.to(self.device).eval()

    def probability(self, frames: Array, instructions: list[str]) -> Array:
        import torch  # noqa: PLC0415

        self.load()
        cuadros = np.asarray(frames)
        if cuadros.ndim != 5 or cuadros.dtype != np.uint8:
            raise ValueError(f"se esperaban cuadros [B, V, H, W, 3] uint8; llegó {cuadros.shape}")
        salida = []
        for a in range(0, len(cuadros), self.batch_size):
            vista = cuadros[a : a + self.batch_size, 0].astype(np.float32) / 255.0
            x = torch.from_numpy(np.ascontiguousarray(vista.transpose(0, 3, 1, 2)) * 2.0 - 1.0)
            x = x.to(self.device)
            with torch.no_grad():
                if self.task_embedding:
                    y = self._model.predict_rew(x, list(instructions[a : a + self.batch_size]))
                else:
                    y = self._model.predict_rew(x)
            salida.append(y.detach().float().cpu().numpy().reshape(-1))
        if not salida:
            return np.zeros(0, dtype=np.float32)
        return np.clip(np.concatenate(salida), 0.0, 1.0).astype(np.float32)

    def close(self) -> None:
        """Suelta el modelo (y su memoria de GPU)."""
        self._model = None
