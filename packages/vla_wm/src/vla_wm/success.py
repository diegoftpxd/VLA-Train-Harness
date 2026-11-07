"""``SuccessDetector``: decide el éxito sobre cuadros predichos.

Definido en ``docs/world-model/World Model Architecture.md`` (decisión D8 del
diseño). Un world model de video no tiene un ``done`` propio: la terminación de
un episodio imaginado sale de un detector que mira los cuadros. El éxito es
``probability >= threshold`` (inclusivo): con ``threshold=0`` todo cuadro cuenta
como éxito, que es lo que usa la fábrica de la suite WM para ``always_success``.

``ClassifierSuccessDetector`` (el clasificador ResNet de WoVR) llega con el
adaptador Wan, porque necesita ``torch``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from vla_common.types import Array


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
