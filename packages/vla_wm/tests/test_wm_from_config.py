"""Suites WM y WSRV contra cualquier world model construible desde un YAML (``heavy``).

    VLA_WM_CONFIG=configs/wm/<nombre>.yaml uv run pytest -m heavy \\
        packages/vla_wm/tests/test_wm_from_config.py

Es LIBWM-05 para Wan (``slurm/wm_libero_check.sbatch``), y el análogo de
``test_env_from_config.py``: un world model nuevo se prueba con solo su YAML. El
inicio es ``smoke_start()`` del modelo y la acción de prueba, ``smoke_action``.

Cargar los pesos es caro, así que la fábrica de la suite arma los modelos con
la misma config: ``WanLiberoWorldModel`` guarda el pipeline en una caché por
checkpoint y no lo relee. ``max_steps`` y ``always_success`` se aplican sobre el
bloque (``always_success`` = detector nulo con ``threshold: 0``).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vla_common.testing.contracts import WorldModelContract
from vla_common.types import Action, ActionChunk, Observation
from vla_common.world_model import WorldModel
from vla_core.world_model import WorldModelClient
from vla_wm.cli import SmokeTestable, load_config
from vla_wm.factory import build_world_model
from vla_wm.server import WorldModelServer

pytestmark = pytest.mark.heavy

RUTA = os.environ.get("VLA_WM_CONFIG")
if RUTA is None:
    pytest.skip("definí VLA_WM_CONFIG con el YAML del world model", allow_module_level=True)
BLOQUE: dict[str, Any] = load_config(Path(RUTA))["world_model"]
# Un rollout real tarda segundos por chunk: el cliente de la suite por la red
# espera mucho más que el timeout por defecto de Core.
TIMEOUT_S = float(os.environ.get("VLA_WM_TIMEOUT_S", "900"))


def _bloque(max_steps: int | None, always_success: bool) -> dict[str, Any]:
    bloque = {k: v for k, v in BLOQUE.items() if k != "record"}
    if max_steps is not None:
        bloque["max_steps"] = max_steps
    if always_success:
        bloque["success"] = {"type": "null", "threshold": 0.0}
    return bloque


@pytest.fixture(scope="module")
def inicio() -> Observation:
    model = build_world_model(_bloque(None, False))
    try:
        assert isinstance(model, SmokeTestable)
        return model.smoke_start()
    finally:
        model.close()


def _chunk(spec_dim: int) -> ActionChunk:
    accion = BLOQUE.get("smoke_action")
    valores = np.zeros(spec_dim, np.float32) if accion is None else np.asarray(accion, np.float32)
    return [Action(values=valores) for _ in range(4)]


class TestWorldModelDesdeConfig(WorldModelContract):
    @pytest.fixture
    def make_world_model(self) -> Iterator:
        abiertos: list[WorldModel] = []

        def make(max_steps: int | None = None, always_success: bool = False) -> WorldModel:
            model = build_world_model(_bloque(max_steps, always_success))
            abiertos.append(model)
            return model

        yield make
        for model in abiertos:
            model.close()

    @pytest.fixture
    def sample_observation(self, inicio: Observation) -> Observation:
        return inicio

    @pytest.fixture
    def sample_chunk(self) -> ActionChunk:
        return _chunk(int(BLOQUE.get("action", {}).get("env_action_dim", 7)))


class TestWorldModelDesdeConfigPorLaRed(TestWorldModelDesdeConfig):
    """WSRV: el mismo modelo, servido por ``WorldModelServer`` y consumido por el
    ``WorldModelClient`` de Core."""

    @pytest.fixture
    def make_world_model(self) -> Iterator:
        abiertos: list[tuple[WorldModelServer, WorldModelClient]] = []

        def make(max_steps: int | None = None, always_success: bool = False) -> WorldModel:
            server = WorldModelServer(build_world_model(_bloque(max_steps, always_success)))
            client = WorldModelClient(server.start(), timeout_s=TIMEOUT_S)
            abiertos.append((server, client))
            return client

        yield make
        for server, client in abiertos:
            client.close()
            server.stop()
