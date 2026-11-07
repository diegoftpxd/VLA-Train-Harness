"""Suite WCFG: Core arma su WorldModel desde la config (``world_model:``/``timeouts:``).

Ver ``docs/world-model/Test World Model.md``. El WorldModel y los ambientes se
sirven en el mismo proceso del test (``WorldModelServer`` de ``vla_wm`` y
``serve_environment``); el cruce con procesos reales está en
``test_core_wm_processes.py`` (``distributed``).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
import yaml

from vla_common.environment import EnvSpec
from vla_common.types import Action, ActionChunk
from vla_core.builder import build_core, build_world_model_client
from vla_core.core import Core
from vla_core.testing.fakes import (
    FakeEnvironment,
    FakeWorldModel,
    make_fake_core,
    serve_environment,
)
from vla_core.world_model import WorldModelClient, WorldModelSpec, validate_world_model_spec
from vla_learner.data.core_client import CoreClient
from vla_wm.reach import ReachWorldModel
from vla_wm.server import WorldModelServer

pytestmark = pytest.mark.fast

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "core"


def _chunk(dx: float = 0.0, dy: float = 0.0) -> ActionChunk:
    return [Action(values=np.array([dx, dy], dtype=np.float32))]


def _world_model_de(core: Core):  # noqa: ANN202
    return core._world_model  # noqa: SLF001 - se verifica qué armó la config


def test_wcfg01_sin_bloque_usa_el_fake() -> None:
    server = build_core({"backend": {"type": "fake"}})
    assert isinstance(server.backend, Core)
    assert isinstance(_world_model_de(server.backend), FakeWorldModel)


def test_wcfg02_bloque_arma_el_cliente_con_sus_timeouts() -> None:
    server = build_core(
        {
            "backend": {"type": "fake"},
            "world_model": {"address": "tcp://127.0.0.1:1"},
            "timeouts": {"world_model_s": 2.5, "retries": 3},
        }
    )
    assert isinstance(server.backend, Core)
    cliente = _world_model_de(server.backend)
    assert isinstance(cliente, WorldModelClient)
    canal = cliente._channel  # noqa: SLF001 - se verifica que la config llegó al canal
    assert canal._timeout_ms == 2500 and canal._retries == 3  # noqa: SLF001
    por_defecto = build_world_model_client({"address": "tcp://127.0.0.1:1"})
    assert por_defecto._channel._timeout_ms == 10_000  # noqa: SLF001


@pytest.mark.parametrize(
    "config, mensaje",
    [
        ({"backend": {"type": "fake"}, "world_model": {"adress": "x"}}, "adress"),
        ({"backend": {"type": "fake"}, "world_model": {}}, "address"),
        ({"backend": {"type": "fake"}, "timeouts": {"wm_s": 3}}, "wm_s"),
        ({"backend": {"type": "static"}, "world_model": {"address": "x"}}, "fake"),
    ],
)
def test_wcfg03_config_invalida(config: dict, mensaje: str) -> None:
    with pytest.raises(ValueError, match=mensaje):
        build_core(config)


def _wm_spec(action_dim: int = 2, cameras: list[str] | None = None) -> WorldModelSpec:
    return WorldModelSpec(
        action_dim=action_dim,
        cameras=cameras or ["front"],
        max_steps=20,
        native_chunk=1,
        image_size=8,
    )


def test_wcfg04_validate_world_model_spec() -> None:
    env = EnvSpec(action_dim=2, cameras=["front", "wrist"], tasks=["t"])
    validate_world_model_spec(_wm_spec(), {"a": env})
    validate_world_model_spec(_wm_spec(), {})  # sin ambientes, nada que comparar
    with pytest.raises(ValueError, match=r"action_dim=3 .*'a' 2"):
        validate_world_model_spec(_wm_spec(action_dim=3), {"a": env})
    con_top = EnvSpec(action_dim=2, cameras=["front", "top"], tasks=["t"])
    with pytest.raises(ValueError, match=r"\['top'\].*'b'"):
        validate_world_model_spec(_wm_spec(cameras=["front", "top"]), {"a": con_top, "b": env})


class _OtraCamara(FakeWorldModel):
    @property
    def spec(self) -> WorldModelSpec:
        return _wm_spec(cameras=["top"])


def test_wcfg04_core_valida_en_el_primer_simulate() -> None:
    core = make_fake_core(world_model=_OtraCamara())
    ((_, obs),) = core.reset(["e0"], seed=0)  # registra el ambiente fake
    for _ in range(2):  # el error se repite hasta corregir la config
        with pytest.raises(ValueError, match="'top'"):
            core.simulate(obs, [[_chunk()]], with_reward=True)

    bien = make_fake_core()
    ((_, obs),) = bien.reset(["e0"], seed=0)
    assert len(bien.simulate(obs, [[_chunk()]], with_reward=True)) == 1


@pytest.fixture
def core_de_ejemplo() -> Iterator[CoreClient]:
    """``configs/core/wm_reach.yaml`` con sus procesos reemplazados por servidores
    en memoria: dos ``FakeEnvironment`` y un ``ReachWorldModel``."""
    config = yaml.safe_load((CONFIGS / "wm_reach.yaml").read_text(encoding="utf-8"))
    with ExitStack() as pila:
        for entrada in config["environments"]:
            servidor = serve_environment(FakeEnvironment())
            entrada["address"] = servidor.start()
            pila.callback(servidor.stop)
        wm = pila.enter_context(WorldModelServer(ReachWorldModel()))
        config["world_model"]["address"] = wm.address
        config["server"] = {"address": "tcp://127.0.0.1:0"}
        core = build_core(config)
        core.start()
        pila.callback(core.shutdown)
        cliente = CoreClient(core.address, timeout_s=10.0)
        pila.callback(cliente.close)
        yield cliente


def test_wcfg05_config_de_ejemplo_se_construye_y_simula(core_de_ejemplo: CoreClient) -> None:
    ((episode_id, obs),) = core_de_ejemplo.reset(["reach-0"], seed=0)
    assert episode_id.startswith("reach-0")
    pasos = core_de_ejemplo.simulate(obs, [[_chunk(0.05, 0.0)] * 3], with_reward=True)
    assert len(pasos) == 1 and len(pasos[0]) == 3
    assert all(paso.reward is not None for paso in pasos[0])
