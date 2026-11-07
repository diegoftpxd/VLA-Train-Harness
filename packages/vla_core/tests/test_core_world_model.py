"""Core con WorldModel (CWM-*): validación, latente intacto, nada se guarda, el
WorldModel por la red, su cierre y su timeout.

Ver ``docs/world-model/Test World Model.md``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from vla_common.types import Action, ActionChunk, Observation, StepResult, Transition
from vla_core.builder import build_core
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
    serve_world_model,
)
from vla_core.world_model import LatentState, WorldModelClient
from vla_learner.data.core_client import CoreClient
from vla_wm.testing import SlowWorldModel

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


def _accion_de(dx: float, dy: float) -> ActionChunk:
    return [Action(values=np.array([dx, dy], dtype=np.float32))]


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


# -- WorldModel por la red (fase 3) -------------------------------------------


def test_cwm02_por_la_red_da_lo_mismo_que_en_memoria() -> None:
    server = serve_world_model(FakeWorldModel())
    cliente = WorldModelClient(server.start(), timeout_s=5.0)
    try:
        secuencias = [[_accion_de(0.1, 0.0)] * 3, [_accion_de(0.0, -0.2)]]
        remoto = make_fake_core(world_model=cliente).simulate(_inicio(), secuencias, True)
        local = make_fake_core().simulate(_inicio(), secuencias, True)
        assert [len(s) for s in remoto] == [len(s) for s in local]
        for seq_r, seq_l in zip(remoto, local, strict=True):
            for r, loc in zip(seq_r, seq_l, strict=True):
                assert r.reward == loc.reward
                assert r.observation.proprio.tobytes() == loc.observation.proprio.tobytes()
                assert (r.terminated, r.truncated) == (loc.terminated, loc.truncated)
    finally:
        cliente.close()
        server.stop()


class _CuentaCierres(FakeWorldModel):
    def __init__(self) -> None:
        super().__init__()
        self.cierres = 0

    def close(self) -> None:
        self.cierres += 1


def test_cwm04_shutdown_cierra_el_world_model() -> None:
    modelo = _CuentaCierres()
    wm_server = serve_world_model(modelo)
    core = build_core(
        {
            "server": {"address": "tcp://127.0.0.1:0"},
            "backend": {"type": "fake"},
            "world_model": {"address": wm_server.start()},
        }
    )
    core.start()
    try:
        core.shutdown()
        assert modelo.cierres == 1
    finally:
        wm_server.stop()


def test_cwm05_timeout_del_world_model_y_core_sigue() -> None:
    wm_server = serve_world_model(SlowWorldModel(FakeWorldModel(), delay_s=2.0))
    core = build_core(
        {
            "server": {"address": "tcp://127.0.0.1:0"},
            "backend": {"type": "fake"},
            "world_model": {"address": wm_server.start()},
            "timeouts": {"world_model_s": 1.0, "retries": 0},
        }
    )
    core.start()
    cliente = CoreClient(core.address, timeout_s=10.0)
    try:
        ((episode_id, obs),) = cliente.reset(["e0"], seed=0)
        inicio = time.monotonic()
        with pytest.raises(RuntimeError, match="DownstreamTimeout"):
            cliente.simulate(obs, [[_accion()]], with_reward=True)
        # timeout × (reintentos + 1), con 1 s de margen.
        assert time.monotonic() - inicio <= 1.0 * (0 + 1) + 1.0
        # El resto de Core sigue respondiendo.
        (resultado,) = cliente.step(["e0"], [_accion_de(0.1, 0.0)], with_reward=True)
        assert resultado.reward is not None
        assert cliente.get_episode(episode_id)
    finally:
        cliente.close()
        core.stop()
        wm_server.stop()
