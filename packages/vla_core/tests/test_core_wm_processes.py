"""Suite WDIST: Core contra procesos ``vla-wm`` y ``vla-env`` reales (``distributed``).

Ver ``docs/world-model/Test World Model.md``. Cada componente es un proceso aparte
(``python -m vla_wm.cli`` / ``python -m vla_env.cli``) y Core los consume por la
red, armados desde los bloques ``world_model`` y ``environments`` de la config.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import ExitStack
from typing import Any

import numpy as np
import pytest
from conftest import lanzar_vla_env, lanzar_vla_wm

from vla_common.environment import EnvSpec
from vla_common.types import Action, ActionChunk
from vla_core.builder import build_core
from vla_core.testing.fakes import FakeEnvironment, serve_environment
from vla_learner.data.core_client import CoreClient

pytestmark = pytest.mark.distributed


def _chunk(dx: float, dy: float, n: int = 1) -> ActionChunk:
    return [Action(values=np.array([dx, dy], dtype=np.float32)) for _ in range(n)]


def _config(env_addresses: list[str], wm_address: str, **timeouts: Any) -> dict[str, Any]:
    return {
        "server": {"address": "tcp://127.0.0.1:0"},
        "backend": {"type": "fake"},
        "environments": [
            {"id": f"reach-{i}", "address": address} for i, address in enumerate(env_addresses)
        ],
        "world_model": {"address": wm_address},
        "timeouts": {"environment_s": 5, "world_model_s": 5, "retries": 1, **timeouts},
    }


@pytest.fixture
def core_y_procesos() -> Iterator[CoreClient]:
    with ExitStack() as pila:
        envs = pila.enter_context(lanzar_vla_env(2))
        wm_address, _ = pila.enter_context(lanzar_vla_wm())
        core = build_core(_config([a for a, _ in envs], wm_address))
        core.start()
        pila.callback(core.shutdown)
        cliente = CoreClient(core.address, timeout_s=15.0)
        pila.callback(cliente.close)
        yield cliente


def test_wdist01_simulate_desde_reset_y_desde_un_paso_guardado(
    core_y_procesos: CoreClient,
) -> None:
    cliente = core_y_procesos
    ((episode_id, obs), _) = cliente.reset(["reach-0", "reach-1"], seed=1)
    cliente.step(["reach-0", "reach-1"], [_chunk(0.05, 0.0), _chunk(0.0, 0.05)], True)

    desde_obs = cliente.simulate(obs, [[_chunk(0.05, 0.05)] * 3, [_chunk(0.0, 0.1)]], True)
    desde_paso = cliente.simulate((episode_id, 0), [[_chunk(0.05, 0.05)] * 3], True)
    assert [len(s) for s in desde_obs] == [3, 1]
    assert all(p.reward is not None for s in desde_obs for p in s)
    # El paso 0 guardado es la observación de partida: imagina lo mismo.
    for a, b in zip(desde_obs[0], desde_paso[0], strict=True):
        assert a.observation.proprio.tobytes() == b.observation.proprio.tobytes()
        assert a.reward == b.reward


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_wdist02_imaginar_es_actuar(core_y_procesos: CoreClient, chunk_size: int) -> None:
    cliente = core_y_procesos
    ((_, inicio),) = cliente.reset(["reach-0"], seed=7)
    meta = inicio.proprio[2:4] - inicio.proprio[:2]
    paso = meta / 10
    secuencia = [_chunk(float(paso[0]), float(paso[1]), chunk_size) for _ in range(30)]

    (imaginados,) = cliente.simulate(inicio, [secuencia], with_reward=False)
    for j, imaginado in enumerate(imaginados):
        (real,) = cliente.step(["reach-0"], [secuencia[j]], with_reward=False)
        assert imaginado.observation.proprio.tobytes() == real.observation.proprio.tobytes()
        assert (imaginado.terminated, imaginado.truncated) == (real.terminated, real.truncated)
        assert imaginado.info["success"] == real.info["success"]
    assert imaginados[-1].terminated  # va derecho a la meta: termina por éxito


def test_wdist03_caida_y_reconexion_del_world_model() -> None:
    with ExitStack() as pila:
        envs = pila.enter_context(lanzar_vla_env(1))
        wm = lanzar_vla_wm()
        wm_address, wm_proceso = wm.__enter__()
        core = build_core(_config([a for a, _ in envs], wm_address, world_model_s=1, retries=0))
        core.start()
        pila.callback(core.shutdown)
        cliente = CoreClient(core.address, timeout_s=15.0)
        pila.callback(cliente.close)

        ((_, obs),) = cliente.reset(["reach-0"], seed=0)
        assert len(cliente.simulate(obs, [[_chunk(0.0, 0.0)]], True)[0]) == 1

        wm.__exit__(None, None, None)  # mata el proceso vla-wm
        assert wm_proceso.poll() is not None
        with pytest.raises(RuntimeError, match="DownstreamTimeout"):
            cliente.simulate(obs, [[_chunk(0.0, 0.0)]], True)
        # Los ambientes siguen operando.
        (resultado,) = cliente.step(["reach-0"], [_chunk(0.01, 0.0)], True)
        assert resultado.reward is not None

        # Se relanza en la misma dirección y el siguiente simulate funciona.
        pila.enter_context(lanzar_vla_wm(address=wm_address))
        assert len(cliente.simulate(obs, [[_chunk(0.0, 0.0)]], True)[0]) == 1


class _TresDimensiones(FakeEnvironment):
    @property
    def spec(self) -> EnvSpec:
        return EnvSpec(action_dim=3, cameras=["front"], tasks=["reach the goal"])


def test_wdist04_spec_incompatible_es_error_claro() -> None:
    with ExitStack() as pila:
        env_server = serve_environment(_TresDimensiones())
        env_address = env_server.start()
        pila.callback(env_server.stop)
        wm_address, _ = pila.enter_context(lanzar_vla_wm())
        core = build_core(_config([env_address], wm_address))
        core.start()
        pila.callback(core.shutdown)
        cliente = CoreClient(core.address, timeout_s=15.0)
        pila.callback(cliente.close)

        inicio = time.monotonic()
        with pytest.raises(RuntimeError, match=r"action_dim=2 y el ambiente 'reach-0' 3"):
            cliente.simulate(_inicio_reach(), [[_chunk(0.0, 0.0)]], True)
        assert time.monotonic() - inicio < 5.0  # falla por config, no por timeout


def _inicio_reach():  # noqa: ANN202
    return FakeEnvironment().reset(task=None, seed=0)
