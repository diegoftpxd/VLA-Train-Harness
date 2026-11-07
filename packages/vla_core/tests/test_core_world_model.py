"""Core con WorldModel (CWM-*): validación, latente intacto y nada se guarda.

Ver ``docs/world-model/Test World Model.md``. CWM-02, 04 y 05 llegan con la fase 3
(WorldModel por config y por la red).
"""

from __future__ import annotations

import numpy as np
import pytest

from vla_common.types import Action, ActionChunk, Observation, StepResult, Transition
from vla_core.core import Core
from vla_core.episodes import EpisodeManager, InMemoryEpisodeStore
from vla_core.reward import RewardScorer
from vla_core.testing.fakes import (
    FakeDataset,
    FakeEnvironment,
    FakeEnvironmentRegistry,
    FakeRewardModel,
    FakeWorldModel,
    make_fake_core,
)
from vla_core.world_model import LatentState

pytestmark = pytest.mark.fast


class _EspiaWorldModel(FakeWorldModel):
    """``FakeWorldModel`` que registra qué latentes devuelve y recibe."""

    def __init__(self) -> None:
        super().__init__()
        self.encodes: list[LatentState] = []
        self.recibidos: list[LatentState] = []

    def encode(self, observation: Observation) -> LatentState:
        latent = super().encode(observation)
        latent.extras["marca"] = np.arange(3, dtype=np.float32)
        self.encodes.append(latent)
        return latent

    def rollout(
        self, latent: LatentState, action_sequences: list[list[ActionChunk]]
    ) -> list[list[StepResult]]:
        self.recibidos.append(latent)
        return super().rollout(latent, action_sequences)


class _EspiaStore(InMemoryEpisodeStore):
    def __init__(self) -> None:
        super().__init__()
        self.agregadas = 0

    def append(self, transition: Transition) -> None:
        self.agregadas += 1
        super().append(transition)


class _EspiaDataset(FakeDataset):
    def __init__(self) -> None:
        super().__init__()
        self.agregados = 0

    def add(self, pairs: list[tuple[Observation, ActionChunk]]) -> int:
        self.agregados += len(pairs)
        return super().add(pairs)


def _accion(dim: int = 2) -> ActionChunk:
    return [Action(values=np.zeros(dim, dtype=np.float32))]


def _inicio() -> Observation:
    return FakeEnvironment().reset(task=None, seed=0)


def test_cwm01_accion_invalida_no_llega_al_world_model() -> None:
    espia = _EspiaWorldModel()
    core = make_fake_core(world_model=espia)
    with pytest.raises(ValueError, match="secuencia 0, chunk 1"):
        core.simulate(_inicio(), [[_accion(), _accion(dim=3)]], with_reward=True)
    with pytest.raises(ValueError, match="vacía"):
        core.simulate(_inicio(), [[]], with_reward=False)
    assert espia.encodes == []
    assert espia.recibidos == []


def test_cwm03_core_no_modifica_el_latente() -> None:
    espia = _EspiaWorldModel()
    core = make_fake_core(world_model=espia)
    core.simulate(_inicio(), [[_accion()] * 2, [_accion()]], with_reward=True)
    (devuelto,) = espia.encodes
    (recibido,) = espia.recibidos
    np.testing.assert_array_equal(recibido.values, devuelto.values)
    np.testing.assert_array_equal(recibido.extras["marca"], devuelto.extras["marca"])
    assert recibido.info == devuelto.info


def test_cwm06_simulate_no_guarda_ni_reinyecta() -> None:
    store = _EspiaStore()
    dataset = _EspiaDataset()
    core = Core(
        environments=FakeEnvironmentRegistry(),
        episodes=EpisodeManager(),
        store=store,
        scorer=RewardScorer(FakeRewardModel()),
        # Cada paso imaginado termina con ``info["success"] = True``.
        world_model=FakeWorldModel(always_success=True),
        dataset=dataset,
    )
    pasos = core.simulate(_inicio(), [[_accion()] * 3], with_reward=True)
    assert pasos[0][0].info["success"] is True
    assert store.agregadas == 0
    assert dataset.agregados == 0
