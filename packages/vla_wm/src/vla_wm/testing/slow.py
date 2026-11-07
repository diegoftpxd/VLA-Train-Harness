"""``SlowWorldModel``: un world model que tarda, para probar los timeouts de Core."""

from __future__ import annotations

import time

from vla_common.types import ActionChunk, Observation, StepResult
from vla_common.world_model import LatentState, WorldModel, WorldModelSpec


class SlowWorldModel(WorldModel):
    """Envuelve otro modelo y duerme ``delay_s`` antes de ``encode`` y ``rollout``.

    ``spec`` y ``close`` responden al instante: Core pide el ``spec`` al arrancar y
    el timeout que se prueba (CWM-05) es el del trabajo pesado.
    """

    def __init__(self, inner: WorldModel, delay_s: float) -> None:
        self.inner = inner
        self.delay_s = delay_s

    @property
    def spec(self) -> WorldModelSpec:
        return self.inner.spec

    def encode(self, observation: Observation) -> LatentState:
        time.sleep(self.delay_s)
        return self.inner.encode(observation)

    def rollout(
        self, latent: LatentState, action_sequences: list[list[ActionChunk]]
    ) -> list[list[StepResult]]:
        time.sleep(self.delay_s)
        return self.inner.rollout(latent, action_sequences)

    def close(self) -> None:
        self.inner.close()
