"""Reglas del contrato del WorldModel en ``vla_common`` (COM-WM-*).

Ver ``docs/world-model/World Model Implementation Plan.md`` (fase 1).
"""

from __future__ import annotations

import numpy as np
import pytest

from vla_common import serialization, wire
from vla_common.types import Action, ActionChunk, Observation, StepResult
from vla_common.world_model import (
    LatentState,
    WorldModel,
    WorldModelSpec,
    check_action_sequences,
    handle_world_model,
    latent_from_wire,
    latent_to_wire,
    spec_from_wire,
    spec_to_wire,
)

pytestmark = pytest.mark.fast

SPEC = WorldModelSpec(action_dim=3, cameras=["front"], max_steps=10, native_chunk=4, image_size=8)


def _chunk(n: int, dim: int = 3) -> ActionChunk:
    return [Action(values=np.zeros(dim, dtype=np.float32)) for _ in range(n)]


def _wire(payload: object) -> object:
    return serialization.decode(serialization.encode(payload))


def test_com_wm01_check_action_sequences() -> None:
    check_action_sequences([[_chunk(2)], [_chunk(1), _chunk(3)]], 3)
    with pytest.raises(ValueError, match="no hay secuencias"):
        check_action_sequences([], 3)
    with pytest.raises(ValueError, match="secuencia 1 está vacía"):
        check_action_sequences([[_chunk(1)], []], 3)
    with pytest.raises(ValueError, match="secuencia 1, chunk 1"):
        check_action_sequences([[_chunk(1)], [_chunk(1), _chunk(1, dim=2)]], 3)
    with pytest.raises(ValueError, match="vacío"):
        check_action_sequences([[[]]], 3)


def test_com_wm01_spec_valida_sus_campos() -> None:
    with pytest.raises(ValueError, match="action_dim"):
        WorldModelSpec(action_dim=0, cameras=["a"], max_steps=1, native_chunk=1, image_size=1)
    with pytest.raises(ValueError, match="vacío"):
        WorldModelSpec(action_dim=1, cameras=[], max_steps=1, native_chunk=1, image_size=1)
    with pytest.raises(ValueError, match="repetidos"):
        WorldModelSpec(action_dim=1, cameras=["a", "a"], max_steps=1, native_chunk=1, image_size=1)


def test_com_wm02_wire_del_spec_y_del_latente() -> None:
    assert spec_from_wire(_wire(spec_to_wire(SPEC))) == SPEC  # type: ignore[arg-type]

    latent = LatentState(
        values=np.arange(6, dtype=np.float32).reshape(2, 3),
        extras={"start_images.front": np.ones((3, 8, 8), dtype=np.float32)},
        info={"type": "x", "step": 3, "instruction": "abrir el cajón"},
    )
    vuelta = latent_from_wire(_wire(latent_to_wire(latent)))  # type: ignore[arg-type]
    np.testing.assert_array_equal(vuelta.values, latent.values)
    assert vuelta.values.dtype == np.float32
    np.testing.assert_array_equal(
        vuelta.extras["start_images.front"], latent.extras["start_images.front"]
    )
    assert vuelta.info == latent.info

    # Formato viejo (solo ``values``): se acepta, con extras e info vacíos.
    viejo = latent_from_wire({"values": np.zeros(4, dtype=np.float32)})
    assert viejo.extras == {} and viejo.info == {}


class _Eco(WorldModel):
    """WorldModel mínimo: repite la observación de partida, para el despacho."""

    def __init__(self) -> None:
        self.cerrado = 0
        self._obs: Observation | None = None

    @property
    def spec(self) -> WorldModelSpec:
        return SPEC

    def encode(self, observation: Observation) -> LatentState:
        self._obs = observation
        return LatentState(values=np.zeros(1, dtype=np.float32), info={"type": "eco"})

    def rollout(
        self, latent: LatentState, action_sequences: list[list[ActionChunk]]
    ) -> list[list[StepResult]]:
        assert self._obs is not None
        return [
            [StepResult(self._obs, None, False, False, {"success": False}) for _ in seq]
            for seq in action_sequences
        ]

    def close(self) -> None:
        self.cerrado += 1


def test_com_wm03_handle_world_model() -> None:
    modelo = _Eco()
    assert spec_from_wire(handle_world_model({"call": "spec"}, modelo)["spec"]) == SPEC

    obs = Observation(
        images={"front": np.zeros((3, 8, 8), dtype=np.float32)},
        proprio=np.zeros(2, dtype=np.float32),
        instruction="tarea",
    )
    latente = handle_world_model(
        {"call": "encode", "observation": wire.observation_to_wire(obs)}, modelo
    )["latent"]
    secuencias = [
        [wire.action_chunk_to_wire(_chunk(1))] * 2,
        [wire.action_chunk_to_wire(_chunk(1))],
    ]
    respuesta = handle_world_model(
        {"call": "rollout", "latent": latente, "action_sequences": secuencias}, modelo
    )
    assert [len(s) for s in respuesta["sequences"]] == [2, 1]

    assert handle_world_model({"call": "close"}, modelo) == {}
    assert modelo.cerrado == 1
    with pytest.raises(ValueError, match="desconocida"):
        handle_world_model({"call": "teleport"}, modelo)
