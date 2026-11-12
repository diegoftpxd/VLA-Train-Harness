"""Contrato de Core: la interfaz que el Learner ve y que Core implementa.

Definido en ``docs/Architecture.md`` y ``docs/core/Core Design.md``. Vive en
``vla_common`` para que haya una única definición que compartan el cliente
(``CoreClient``), el servidor (``CoreServer``) y los backends (``FakeCoreClient``
en memoria y el ``Core`` real). Así cliente y servidor no pueden divergir.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from vla_common.types import ActionChunk, Observation, StepResult, Transition

if TYPE_CHECKING:
    from vla_common.world_model import LatentState


class CoreInterface(Protocol):
    """Interfaz de Core. Todas las llamadas aceptan listas para atender varios
    ambientes en paralelo con un solo mensaje (ver ``docs/Architecture.md``).
    """

    def reset(
        self, env_ids: list[str], task: str | None = ..., seed: int | None = ...
    ) -> list[tuple[str, Observation]]: ...

    def step(
        self, env_ids: list[str], actions: list[ActionChunk], with_reward: bool
    ) -> list[StepResult]: ...

    def simulate(
        self,
        start: Observation | tuple[str, int],
        action_sequences: list[list[ActionChunk]],
        with_reward: bool,
    ) -> list[list[StepResult]]: ...

    def simulate_step(
        self,
        observations: list[Observation],
        latents: list[LatentState | None],
        actions: list[ActionChunk],
        with_reward: bool,
    ) -> list[tuple[StepResult, LatentState]]:
        """**Imaginación en lazo cerrado:** un chunk en el WorldModel por secuencia.

        ``observations[i]`` es la observación desde la que se decidió
        ``actions[i]`` (real al empezar, imaginada después) y ``latents[i]`` el
        latente donde quedó esa secuencia (``None`` al empezar: Core la codifica
        con ``encode``). Devuelve el paso predicho (con recompensa si se pidió, una
        sola llamada a ``score``) y el latente desde donde seguir. Core no guarda
        estado: el latente viaja con el Learner. Ver ``docs/Architecture.md``.
        """
        ...

    def sample_supervised(
        self, n: int, filters: dict | None = ...
    ) -> list[tuple[Observation, ActionChunk]]: ...

    def get_episode(self, episode_id: str) -> list[Transition]: ...

    def close(self) -> None: ...
