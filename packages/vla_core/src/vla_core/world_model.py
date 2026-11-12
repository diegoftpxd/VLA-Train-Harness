"""Cliente ZeroMQ del ``WorldModel``.

Definido en ``docs/core/Core Design.md`` y ``docs/world-model/World Model
Architecture.md``. El contrato (``WorldModel``, ``LatentState``,
``WorldModelSpec``, ``handle_world_model``) vive en ``vla_common.world_model``,
porque lo comparten Core y ``vla_wm``, que no dependen entre sí; se reexporta
aquí para que el código de Core que lo importa de este módulo no cambie.

**Decisión (desvío del diseño original):** ``rollout`` devuelve ``StepResult`` por
paso (no solo ``Observation``), con ``reward=None``. El motivo es que la
terminación (``terminated``/``truncated``) es parte de la dinámica que el
WorldModel conoce; Core, que es *model-free*, no podría calcularla a partir de
una observación suelta. La recompensa sí la agrega Core con el Reward Model. Así
``simulate`` produce ``StepResult`` válidos y coherentes con los del ambiente
real, y el camino RL-sobre-world-model del Learner recibe los mismos datos que
con el ``ToyWorldModel`` de prueba.
"""

from __future__ import annotations

from vla_common import wire
from vla_common.environment import EnvSpec
from vla_common.types import ActionChunk, Observation, StepResult
from vla_common.world_model import (
    LatentState,
    WorldModel,
    WorldModelSpec,
    handle_world_model,
    latent_from_wire,
    latent_to_wire,
    spec_from_wire,
)
from vla_core.errors import DownstreamTimeout
from vla_core.rpc import RpcChannel

__all__ = [
    "LatentState",
    "WorldModel",
    "WorldModelClient",
    "WorldModelSpec",
    "handle_world_model",
    "latent_from_wire",
    "latent_to_wire",
    "validate_world_model_spec",
]


def validate_world_model_spec(wm_spec: WorldModelSpec, env_specs: dict[str, EnvSpec]) -> None:
    """Levanta ``ValueError`` si el WorldModel no calza con algún ambiente.

    Cada ambiente debe tener el mismo ``action_dim`` (la política actúa igual en el
    ambiente y en el modelo) y todas las cámaras que el modelo predice (lo
    imaginado tiene que parecerse a lo real, para la política y el Reward Model).
    Sin ambientes, no hay nada que comparar.
    """
    for env_id, env_spec in env_specs.items():
        if env_spec.action_dim != wm_spec.action_dim:
            raise ValueError(
                f"el WorldModel declara action_dim={wm_spec.action_dim} y el ambiente "
                f"{env_id!r} {env_spec.action_dim}"
            )
        faltantes = [c for c in wm_spec.cameras if c not in env_spec.cameras]
        if faltantes:
            raise ValueError(
                f"el WorldModel predice cámaras {faltantes} que el ambiente {env_id!r} no tiene "
                f"(tiene {env_spec.cameras})"
            )


class WorldModelClient(WorldModel):
    """Habla el protocolo de un WorldModel por un ``RpcChannel`` (``DEALER``)."""

    def __init__(self, address: str, timeout_s: float = 10.0, retries: int = 1) -> None:
        self._channel = RpcChannel(address, timeout_s, retries)
        self._spec: WorldModelSpec | None = None
        self._closed = False

    @property
    def spec(self) -> WorldModelSpec:
        if self._spec is None:
            self._spec = spec_from_wire(self._channel.call({"call": "spec"})["spec"])
        return self._spec

    def encode(self, observation: Observation) -> LatentState:
        response = self._channel.call(
            {"call": "encode", "observation": wire.observation_to_wire(observation)}
        )
        return latent_from_wire(response["latent"])

    def rollout(
        self, latent: LatentState, action_sequences: list[list[ActionChunk]]
    ) -> list[list[StepResult]]:
        response = self._channel.call(
            {
                "call": "rollout",
                "latent": latent_to_wire(latent),
                "action_sequences": [
                    [wire.action_chunk_to_wire(c) for c in seq] for seq in action_sequences
                ],
            }
        )
        return [[wire.step_result_from_wire(r) for r in seq] for seq in response["sequences"]]

    def rollout_step(
        self, latents: list[LatentState], chunks: list[ActionChunk]
    ) -> list[tuple[StepResult, LatentState]]:
        response = self._channel.call(
            {
                "call": "rollout_step",
                "latents": [latent_to_wire(lat) for lat in latents],
                "chunks": [wire.action_chunk_to_wire(c) for c in chunks],
            }
        )
        return [
            (wire.step_result_from_wire(r), latent_from_wire(lat)) for r, lat in response["results"]
        ]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # El ``close`` es best-effort: si el proceso ya no responde, igual se
        # libera el socket local sin propagar el timeout (es teardown).
        try:
            self._channel.call({"call": "close"})
        except (DownstreamTimeout, RuntimeError):
            pass
        finally:
            self._channel.close()
